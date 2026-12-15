# Spectra and Color

Physically based rendering requires an accurate model of light color. In the
real world, light is a continuous spectrum of wavelengths, and a real
material's or light's spectral response can do things no 3-value color space
can represent exactly — a spike in a fluorescent tube's emission, a metal's
reflectance sitting outside the sRGB gamut. Gonzales's integrators (path
tracer with ReSTIR, BDPT/VCM, SPPM) transport genuine spectral radiance —
`SpectralSample`, four hero-sampled wavelengths per path — converting to and
from RGB only at the two boundaries that need it: reading a material's
albedo from an image texture, and turning a finished pixel's radiance into a
displayable color. `RGB` survives as the type for those boundaries, for
denoiser AOVs (which are color-space quantities, not radiometric ones), and
as the plain, table-less fallback when no spectral data is loaded.

## The RGB Type

The workhorse boundary type is `RGB` in `geometry.mojo`:

```mojo
struct RGB(TrivialRegisterPassable):
    var r: Float32
    var g: Float32
    var b: Float32

    def luma(self) -> Float32:
        return Float32(0.2126) * self.r + Float32(0.7152) * self.g + Float32(0.0722) * self.b
```

`TrivialRegisterPassable` ensures values land in registers and in
GPU-friendly flat path buffers with no indirection — the same reason
`SpectralSample` (below) uses it too. Global sentinel values (`RGB(0,0,0)`
for black, `RGB(1,1,1)` for white) appear throughout the shading code.

## Spectral Transport: Hero-Wavelength Sampling

Tracing a full continuous spectrum per path is intractable — instead,
gonzales follows Wilkie et al. 2014's *hero-wavelength* scheme, stratified
sampling of just four wavelengths per path (`SampledWavelengths`,
`spectrum.mojo`). One random number `u` gives the "hero" wavelength λ₀; the
other three come from `u + 1/4`, `u + 1/2` and `u + 3/4`, wrapped. Each is
mapped through the inverse CDF of pbrt's visible-wavelength density over
360–830 nm (a sech² lobe centred on 538 nm, `visible_wavelength_pdf`), so each
lane has its own pdf. Drawing uniformly over the range, as gonzales did before
2026-09-26, is also unbiased, but its large single-sample excursions were cut
by the film's `maxcomponentvalue` clamp, which lost energy and saturation
against pbrt. `SpectralSample` then carries a value at each of
the four — radiance, reflectance, or transmittance, depending on context —
and ordinary path-tracing arithmetic (`throughput *= f`, `estimate += c`)
runs identically to the RGB code it replaced, just widened to four lanes.

**A subtlety only bidirectional methods expose:** a BDPT/VCM connection
multiplies a camera vertex's throughput by a light vertex's flux, and a
photon-mapping merge does the same across independently-generated light
paths. That's only physically meaningful if lane *i* means the same
wavelength on both sides — so every subpath in one progressive pass (one VCM
sample, one SPPM photon pass) must share the *identical* four hero
wavelengths, derived from nothing but the pass index (`pass_wavelengths`).
Deriving wavelengths from a per-kernel RNG seed instead — the natural thing
to reach for, since camera and light kernels are seeded differently for
other reasons — silently breaks that invariant: measured, it disagreed
between backends by 4% on a saturated test scene, entirely chromatically,
and pinning one shared wavelength set collapsed that to 0.3% residual
(ordinary atomic-accumulation ordering noise).

**A second subtlety: how the pass-to-wavelength schedule is generated
matters more than it looks.** Hero sampling is already a lattice: four
wavelengths at fixed 1/4 offsets in `u`, so a sample `u` and `u + 1/4` produce
the same set. A low-discrepancy sequence placed directly on `u` stacks a
second regular lattice on top of the first. A base-2 radical inverse, for
example, repeats each wavelength set for four passes. Measured chroma error
on a saturated scene: 0.0135 for a golden-ratio sequence on `u`, 0.0120 for
a Halton-style one, 0.0026 for a hash.

A hash has its own flaw. The schedule depends only on the pass index, so its
O(1/√N) error is the same for every `--seed` and scales the whole image. At
128 spp the white furnace read 0.963 in luminance and 0.917 in blue, with
the same error on every seed. The fix is to put the sequence where the
lattice can't alias: `frac(4u)` picks the set and gets a radical inverse of
the pass index, and the remaining quarter only rotates which lane is the
hero. The furnace then read within 0.1% per channel at every spp from 32
to 512 (2026-09-25, with the uniform wavelength density of that time). The schedule is still the same across seeds, which is fine: it no
longer carries an error that seeds would need to average out.

## RGB ↔ Spectrum Conversion

Where a genuine spectrum isn't available — a texture's albedo authored as
RGB, a light's color given as `"rgb L"` in a scene file — gonzales upsamples
it to a plausible spectrum using the real Jakob & Hanika 2019 method: a
prebaked table (`rgb2spec.mojo`) maps any RGB triple to sigmoid-spectrum
coefficients, evaluated at the four hero wavelengths on demand. This is not
an approximation layered on top of RGB transport; it's the boundary
conversion for spectral transport, chosen because it's smooth, invertible,
and reproduces the input RGB exactly when re-integrated against the CIE
curves.

**Two different upsampling curves, and mixing them up is a real bug
class.** A material's reflectance and a light's emission are physically
different kinds of quantity, and pbrt's convention — which gonzales
follows — upsamples them differently:

- **Reflectance** (`spec_refl`) is bounded to [0, 1] and clamped there,
  since the table's domain is a physical reflectance.
- **Illuminant/emission** (`spec_illum`) is *not* bounded — light intensity
  can be arbitrarily large — and instead tints the shape of the D65
  illuminant rather than standing alone as a bare reflectance curve.

Using the reflectance curve for an emitter, or vice versa, produces a
plausible-looking but physically wrong spectrum. A related, easy-to-miss
case: a Russian-roulette-compensated throughput or an `f/pdf` sampling
weight is reflectance-*shaped* (it multiplies onto a path's throughput the
same way an albedo does) but is legitimately allowed to exceed 1 — clamping
it the way ordinary reflectance is clamped silently destroys energy, and
does so per-channel, so it shifts color as well as brightness. gonzales
handles this (`spec_refl_unbounded`, pbrt's `RGBUnboundedSpectrum`) by
splitting off twice the largest RGB component as a scalar multiplier and
upsampling only the normalized remainder, which keeps the fit in the
well-conditioned middle of the table while preserving the exact magnitude.

**A coefficient is not a color.** A participating medium's per-channel
extinction σₜ is a plain multiplier, not a reflectance or an emission, and
feeding one through the *illuminant* upsampler is genuinely meaningless —
`spec_illum` tints the D65 shape by construction, so a coefficient acquires
a spurious daylight-shaped colour that compounds once per scattering event.
Measured on a validation harness, a grey homogeneous medium read 3.5× its
known-correct analytic answer, and a heterogeneous (NanoVDB) one 10.7×.
The first fix was `rgb_bands_to_spectral_sample`, which picks
whichever of R, G, or B "owns" each hero wavelength by the usual sRGB-primary
crossover (blue below 490 nm, green to 580 nm, red above).

**Correction (2026-09-10).** This passage previously justified band-picking
by asserting that `RGB(1,1,1)` "does not upsample to exactly 1 in every
wavelength lane (the table has no reason to be flat there)". **That is
false, and it was measured.** `Tests/unit/core/test_coefficient_upsampling.mojo`
checks the actual table across four hero-wavelength sets: `spec_refl(1,1,1)`
returns exactly 1.0 in all four lanes, and `spec_refl_unbounded(2,2,2)`
exactly 2.0. The grey invariant is preserved by the smooth Jakob-Hanika
upsampler, not only by band-picking. Note also that the recorded symptom —
a *D65-shaped* tint — is the fingerprint of `spec_illum`, not of
`spec_refl`; the original fix was very likely right for a different reason
than the one written down.

This matters because it removes the stated blocker on matching pbrt, whose
medium coefficients use `RGBUnboundedSpectrum` — a smooth sigmoid, the
direct analogue of `spec_refl_unbounded`. Band-picking remains a defensible
choice, but it is a **3-band step function**: it carries no more chromatic
information than the original RGB had, and it is not the same spectral model
pbrt uses. See "Where this still falls short" below.

Band-picking was then used consistently for every medium *coefficient*: the
free-flight weights, and the single-scattering albedo at each of the three
places that consume it. Three of those used to push the albedo through the
reflectance upsampler instead, so a grey medium acquired a D65-shaped tint
once per scattering event — the same defect this section describes, just in
a spot nobody had checked.

**Update (2026-11-05).** The single-scattering albedo now goes through the
smooth reflectance upsampler everywhere, as pbrt's `RGBUnboundedSpectrum`
media do: the path tracer, the subsurface walk and VCM's continuations already
did, while VCM's merge, connections and NEE at a medium vertex and SPPM's photon
walk still band-picked. A vertex whose strategies see two different albedos is
blended by MIS into a biased estimate. A grey RGB now upsamples to an exactly
flat spectrum (pbrt's constant sigmoid for r = g = b); before, the table's fit
drifted up to 0.7% at 360 nm for dark greys, which a subsurface walk compounds.

**Update (2026-11-10).** That albedo was still the wrong curve. pbrt's
`HomogeneousMedium` upsamples `sigma_a` and `sigma_s` *separately*
(`RGBUnboundedSpectrum` each) and sums them; gonzales upsampled the RGB sum
`sigma_a + sigma_s` and the RGB ratio `sigma_s / sigma_t` (bounded, near 1).
The sum of two fits is not the fit of the sum, so the implied absorption
`sigma_t (1 - albedo)` drifted off pbrt's `sigma_a(lambda)`: for
`sigma_a = (0.3, 0.8, 1.6)` under `sigma_s = 40` it read 8% low at 550 nm and
5% high at 400 nm, and a ball of that medium rendered +1.1/+3.2/+1.5% against
pbrt in both its medium and subsurface forms (grey: exact, since a grey fit is
flat). Now every consumer takes `medium_sigma_a/s_spectral` and forms the
albedo per lane from them (`medium_albedo_spectral`): PT, the walk, and VCM's
and SPPM's medium vertices (their lobe eval reads the medium through
`LobeTables.media`). It also keeps the albedo <= 1 on every lane by
construction, since both curves are non-negative.

The same session found the path tracer's volume NEE in a *homogeneous*
medium still off the per-lane model: non-area lights attenuated every lane
with red's `sigma_t` (an infinite-lit chromatic scatterer read blue 1.66x
pbrt) and area lights exponentiated the RGB `sigma_t` and upsampled the
product (blue +2.5% on `Scenes/media-chromatic-scatter.pbrt`). Both now take
`exp(-sigma_t(lambda) d)` per lane and match pbrt to 0.1%.

### Where this still fell short (2026-09-10)

**Status.** The measurements and causes in this section are history. The gap
against pbrt was closed on 2026-09-16: `spec_refl_unbounded` normalised by the
largest component (and not at all below 1) where pbrt normalises by twice the
largest. Measured then on the absorber scene below (8×8 centre, against
pbrt-v4), the ratios went from R 0.941, G 1.157, B 0.406 to R 1.000, G 0.974,
B 1.034. Function and file names below are those of the time.

It is tempting to grade chromatic media against the obvious closed form:
for a pure absorber of depth *d*, each channel should read `exp(-σ_c·d)`.
**That target is wrong, and real pbrt misses it too.** On
`Scenes/media-chromatic-absorb.pbrt` — σ_a = (0.25, 0.5, 1.0) across a
sphere of diameter 4, so τ = (1, 2, 4) against an L = 1 backdrop:

| centre 16×16 | R | G | B |
|---|---|---|---|
| naive `exp(-τ)` | 0.3679 | 0.1353 | 0.0183 |
| real pbrt-v4, 512 spp | 0.3321 | 0.1314 | 0.0093 |
| gonzales PT, 512 spp | 0.4332 | 0.1606 | 0.0068 |
| **pbrt / naive** | 0.90 | 0.97 | **0.51** |
| **gonzales / pbrt** | 1.30 | 1.22 | **0.73** |

`exp(-σ_c·d)` is an *RGB-renderer* expectation. Any genuinely spectral
renderer upsamples the authored RGB coefficient to a spectrum, exponentiates
per wavelength, and integrates against the CIE curves — and
`∫exp(-σ(λ)d)·x̄(λ)dλ` is not `exp(-σ_R·d)`. pbrt lands 2× off the naive
answer in blue for exactly this reason, and that is correct behaviour, not a
defect. The deviation is largest in blue because blue carries the largest τ,
where the exponential is most nonlinear and within-band variation of σ(λ)
matters most.

So the meaningful figure is the last row: **gonzales sits 1.30/1.22/0.73
against pbrt**, a chromatic spread of about 1.8×. Two candidate causes were
recorded, in order of likelihood: band-picking models σ(λ) as a 3-band step
function where pbrt uses a smooth sigmoid, and gonzales band-picked the
*transmittance* (already exponentiated) rather than upsampling σ and
exponentiating per lane — and for a smooth upsampler those two orderings
differ, since `upsample(exp(-σd))` ≠ `exp(-upsample(σ)·d)`. Band-picking is
the one case where they coincide, because selection commutes with `exp`.

**The ordering fix (2026-09-10): implemented, verified, and it does NOT
close the gap.** `spec_refl_unbounded` now upsamples σ_t to the four hero
lanes *first*, and every consumer exponentiates *per lane* — `sppm.mojo`'s
`spectral_free_flight_weight`/`medium_sigma_t_spectral` (shared by
`bdpt.mojo`'s camera- and light-path free-flight and by
`_visible_transmittance`'s shadow-ray segments) and `gpu.mojo`'s
`_sample_medium_core` homogeneous branch (the plain path tracer, CPU and
GPU) all now do this identically. This was necessary just to keep the
backends *consistent with each other*: fixing only the BDPT/SPPM side first
surfaced a genuine new VCM/PT disagreement (0.88×, up from ~1.4% before)
because PT's `gpu.mojo` path was still band-picking — extending the same
fix there closed that back to 0.94×.

But measured against real pbrt-v4 on the *same* absorber scene, before and
after, at matched high sample counts:

| ratio to pbrt | R | G | B | spread |
|---|---|---|---|---|
| PT, band-picking (before) | 1.261 | 1.137 | 0.466 | 2.70× |
| PT, smooth upsampling (after) | 0.928 | 1.163 | 0.415 | 2.80× |
| VCM, smooth upsampling (after) | 0.936 | 1.160 | 0.419 | 2.77× |

**The spread against pbrt is unchanged — if anything very slightly worse —
while PT and VCM now agree closely with each other** (both ≈2.7–2.8×,
individual channel ratios within noise of one another). That is decisive:
it rules out ordering as the dominant cause of the pbrt gap. Fixing the
ordering bug was still correct and worth keeping (it *is* a real
mathematical inconsistency, and grey media are provably unaffected — see
`Tests/unit/core/test_coefficient_upsampling.mojo`), but the ~1.8–2.8× spread
against pbrt lives somewhere else: most likely a difference between
gonzales's Jakob-Hanika reconstruction table/basis and pbrt's own
`RGBUnboundedSpectrum` fit for the *same* RGB triple, or something specific
to how a direct camera-ray emitter hit through a chromatic medium
integrates wavelengths versus pbrt's convention. Neither has been isolated
yet. On a pure absorber with `sigma_a = (0.25, 0.5, 1.0)`, where the
analytic answer is exactly `exp(-tau)` per channel and real pbrt itself
misses that by design (see above), every gonzales integrator reads blue
noticeably low relative to pbrt while a grey medium of the same optical
depth is correct to 3 decimal places — which still locates the error in
*representation*, just not in the order sigma was upsampled.

The `sigma_s.c/sigma_s.r` *scattering-fraction* ratio (a plain coefficient,
no exponential involved, so there is no ordering question for it at all)
stays band-picked everywhere, deliberately, matching the single-scattering
albedo elsewhere in this file.

A second piece, hero-wavelength free-flight *sampling* with MIS across
wavelengths (as opposed to always drawing the free-flight distance from the
red channel and reweighting), was added on 2026-09-16: a homogeneous medium
now draws the distance from the mixture of the four lanes' exponentials
(`free_flight_mixture_pdf`), and density fields track every lane since
2026-11-05. `Medium` still stores RGB, and SPPM's `SPPMPixel` carries a
deliberately RGB throughput and `tau` (`tau` accumulates across passes whose
hero wavelengths differ, so it *cannot* be spectral).

**Converting back:** a finished pixel's spectral radiance sample is turned
back into a displayable color by a direct Monte Carlo estimate of the CIE
XYZ integral — `sum_i radiance_i * cie_xyz(lambda_i) / pdf_i`, divided by the
lane count and the integral of the CIE Y curve, using the same tabulated CIE
curves the upsampling table was fit against — followed by the ordinary
XYZ→linear-sRGB matrix. For a scene that names a camera sensor (`nikon_d850`,
`canon_eos_100d`, `canon_eos_5d_mkiv`), `sensors.mojo` supplies that sensor's
response and matrix instead.

## Metal Optical Constants

Metals like silver, aluminium, copper, and gold have wavelength-dependent
refractive indices and extinction coefficients. Gonzales does not keep the
full curves: pbrt's named `metal-*` spectra and `.spd` files are evaluated at
630, 530 and 450 nm (`core/spd.mojo`) and stored as RGB `eta` and `k`. These
give the RGB normal-incidence reflectance, which is upsampled to the path's
wavelengths and used with Schlick's Fresnel approximation.

## Black-Body Radiation

Light sources like incandescent bulbs emit radiation whose color depends on
temperature, from candlelight (~1800 K, warm orange) through daylight
(~6500 K, neutral white) to overcast sky (~10000 K, bluish white). For a
`blackbody` light the parser integrates Planck's law against a fit of the CIE
curves and converts to linear sRGB with a luminance of 1 (`blackbody_rgb`).
Emissive volumes evaluate Planck's law directly at the four hero wavelengths
(`blackbody_spectral_sample`).

## Gamma Correction

sRGB textures are decoded to linear light when read. EXR output stays linear;
8-bit output (PNG, JPEG) is tone mapped (Reinhard) and sRGB encoded
(`src/oiio/oiio.cc`), and the interactive viewer encodes in its fragment
shader. Getting this wrong is one of the most common sources of washed-out or
overly dark renders — all rendering happens in linear light, displays expect
sRGB.
