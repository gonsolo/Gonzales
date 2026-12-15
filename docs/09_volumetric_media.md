# Volumetric Media

Fog, smoke, clouds, and translucent liquids are not surfaces — light
scatters and is absorbed continuously as it travels through a volume. This
chapter covers gonzales's participating-media system: how it represents a
medium's density, how it samples a free-flight distance through one, and a
family of real bugs the volumetric NEE and bidirectional-connection paths
went through before they matched a reference. The media code lives in
`scene/appearance/media.mojo` (free flight and transmittance) and
`nanovdb.mojo`; `transport/medium.mojo` wraps a medium as `MediumView` for
VCM and SPPM; the path tracer's volume step is `_sample_medium_core`
(`integrators/pt/volume_path.mojo`), shared by the CPU tile loop and the GPU
kernel.

## Three representations, plus one that compiles down to the second

| Medium | Density | Free flight (PT, VCM, SPPM) |
|---|---|---|
| `homogeneous` | constant | closed form |
| `uniformgrid` | dense `nx*ny*nz` float array | delta tracking |
| `nanovdb` | sparse `.nvdb` grid | delta tracking, point-sampled or trilinear |
| `cloud` | procedural Perlin noise, **baked to `uniformgrid`** | delta tracking |

All integrators draw their free flights through one entry point,
`sample_free_flight`. Until autumn 2026 BDPT/VCM and SPPM handled only
homogeneous media and rendered every density field as uniform fog. The phase
function is Henyey-Greenstein with the medium's `g` in all three.

### `cloud`: baked, not live

PBRT-v4's `MakeNamedMedium "cloud"` is procedural — a `Density(p)` function
built from Ken Perlin's improved noise (5 octaves, plus a 2-octave
"wispiness" domain warp, plus an altitude falloff), evaluated live at
whatever points the ray marcher happens to visit. `noise.mojo` ports that
`Density` function line-for-line from real pbrt source (permutation table
included, transcribed via script, not retyped), but gonzales does **not**
evaluate it live during rendering. `handle_named_medium`'s `is_cloud`
branch (`scene/description/pbrt_parser.mojo`) instead **bakes it once, at parse time**, into
an ordinary `uniformgrid` density array (`CLOUD_BAKE_RES`^3 = 320^3, approx.
32.8M samples, evaluated at voxel centers over the medium's `[p0,p1]` bounds)
and hands it to the exact same `elif is_grid:` code path that reads a
scene-authored `uniformgrid`. Every downstream consumer -- delta tracking,
local majorants, GPU upload, NEE ratio tracking -- needs zero changes,
because none of them know or care how a dense grid's values were produced.

The trade: a fixed bake resolution instead of infinite-resolution live
noise. `CLOUD_BAKE_RES` is sized against the finest octave's own spatial
frequency (`frequency * 1.99^4` cycles per world unit, approx. 156 cycles
across `clouds.pbrt`'s bounding sphere of diameter 2 at the default
`frequency=5`) so it oversamples the octaves that
carry most of the noise sum's energy; the very finest octave (1/16th the
first octave's amplitude) softens slightly rather than aliasing. Verified
by rendering `clouds.pbrt` against a real pbrt-v4 build: the resulting
cloud *shape* -- not just "some clouds instead of flat sky" -- matches
closely enough (matching dark rifts in matching positions) to corroborate
the noise port itself, not merely the baking mechanics.

## Free-flight sampling: delta and ratio tracking

A homogeneous medium's free-flight distance has a closed-form exponential
pdf, `sigma_t * exp(-sigma_t * t)`, sampled directly by inverse-CDF. A
heterogeneous medium has no such closed form — its extinction varies point
to point — so gonzales uses **delta tracking** (Woodcock tracking): sample
candidate distances at a constant *majorant* rate `sigma_maj` (an upper
bound on the medium's true extinction anywhere), and at each candidate,
accept it as a real collision with probability `sigma_t(x)/sigma_maj`,
otherwise continue (a "null collision"). This is unbiased for any
majorant that actually bounds the density, and it needs no closed form for
the true density's integral.

The transmittance a shadow ray needs (for NEE) uses the same trick in
reverse — **ratio tracking**: at each candidate, multiply an accumulated
weight by `1 - sigma_t(x)/sigma_maj` instead of stochastically
accepting/rejecting, giving a continuous, unbiased transmittance estimate
with no need to know whether the ray actually left the medium.

### Chromatic extinction: hero lanes

A medium's `sigma_a`/`sigma_s` are authored as RGB and upsampled to the 4
hero wavelengths a path carries. The free-flight distance is drawn from the
uniform mixture of the 4 lanes' exponentials, so every lane's weight is its
own `f / pdf` against that mixture, bounded by the lane count
(`sample_homogeneous_free_flight`, `spectral_free_flight_weight`). All
weights are exactly 1 for a grey medium — which is the invariant to reach for
when touching this code, since it means grey renders must not move at all.

Earlier versions drew the distance from red's exponential alone and weighted
the other channels by their ratio to it (still the fallback without a
spectral table):

- **pass-through** (`t >= t_surf`): `exp(-(sigma_c - sigma_r) * t_surf)`
- **collision** (`t < t_surf`): `exp(-(sigma_c - sigma_r) * t) * sigma_c/sigma_r`,
  the second factor because the albedo applied at the vertex is already
  per-channel `sigma_s_c/sigma_t_c`

Getting either wrong is expensive and quiet. Returning the raw
Beer-Lambert factor rather than the ratio double-counts the sampled
channel's transmittance, and made surfaces seen through a medium 6.1x too
dark in VCM and SPPM. Omitting the collision weight entirely — which those
two integrators did, while the path tracer applied it all along — biases any
medium whose channels differ, compounding once per scattering event: on a
chromatic scatterer VCM read blue at 0.36x the path tracer, and about 0.97x
once the weight was restored. Neither defect is visible in a grey fog, which
is why both survived so long.

### Chromatic density fields

A density field (`uniformgrid`, `nanovdb`) has no closed-form exponential,
so the hero-lane mixture of the homogeneous sampler is carried through
delta tracking instead, as in pbrt's `SampleT_maj`. One grey majorant
`mu = max_density * max_k sigma_t,k` bounds every lane, so the candidate
positions do not depend on the lane and each lane's null probability
`1 - sigma_t,k(x)/mu` lies in [0, 1]. A lane `j` is picked uniformly per
flight and plays the collision coin; every lane accumulates its own product
of null probabilities `P_k` along the same candidates. With
`s_k = density(x) * sigma_t,k` at the collision:

- collision: `pdf = mean_k s_k P_k`, lane weight `s_i P_i / pdf`
- survival: `pdf = mean_k P_k`, lane weight `P_i / pdf`

the single-sample balance heuristic over lanes, bounded by the lane count,
and exactly 1 for a grey medium. `FreeFlight.lane_weight` carries it, and
`spectral_free_flight_weight` returns it for a density field, so PT, VCM and
SPPM consume it unchanged. Shadow rays ratio-track all lanes on the same
kind of grey majorant (`medium_ratio_track`), which is unbiased per lane.

Before, the tracker accepted on red's extinction and weighted every lane 1,
so a chromatic grid rendered as if each lane had red's sigma_t. On
`media-chromatic-scatter` as a density-1 `uniformgrid`, PT, against pbrt:

| | R | G | B |
|---|---|---|---|
| homogeneous | 0.994 | 1.000 | 1.017 |
| grid, before | 1.038 | 1.517 | 2.943 |
| grid, after | 0.988 | 0.997 | 0.986 |
| 4^3 grid, densities 0.5..2, after | 0.982 | 0.996 | 0.994 |

The remaining grid/homogeneous difference in blue is the homogeneous NEE:
it attenuates the light's RGB by an RGB Beer-Lambert before upsampling,
where the grid's shadow ray is spectral. Made spectral, the homogeneous
medium reads 0.987/0.997/0.993, the grid's numbers, and since 2026-11-10 the
homogeneous volume NEE does attenuate per lane.

VCM and SPPM take the same weight through `spectral_free_flight_weight`
(VCM grid 0.988/0.995/1.000, 4^3 grid 0.984/0.997/1.038). A grey grid read
1.088x its homogeneous twin in VCM for an unrelated reason: on the CPU,
light subpath k and camera subpath k were seeded identically and replayed
one random stream. With its own sequence the grid reads 0.999. Leaving a
density field's tracked transmittance out of VCM's MIS densities, which
in principle differ per strategy, changed nothing measurable and was not
kept.

### One shared free-flight core

Until 2026-09-10 this "sample one channel, weight the rest" logic existed
as three independent implementations — `sample_homogeneous_free_flight`
(SPPM), `_visible_transmittance`'s Beer-Lambert evaluation (BDPT/VCM shadow
rays), and `_sample_medium_core`'s homogeneous branch (gpu.mojo, the plain
path tracer, CPU+GPU shared) — and every bug in this section (the 6.1x
double-count, the missing collision weight, the upsample-then-exponentiate
ordering) had to be found and fixed in some subset of the three
independently, because there was no single function to fix once.

The names and files in the rest of this section are those of 2026-09-10.
Since then `geometry.mojo`'s medium code has moved to
`scene/appearance/media.mojo`, `gpu.mojo`'s volume step to
`integrators/pt/volume_path.mojo`, the free flight has become the hero-lane
sampler above (also for density fields), the path tracer's absorption coin is
played on the lane-mean albedo rather than red's, and `_visible_transmittance`
(`paths/vcm/nee.mojo`) ratio-tracks grid media.

Consolidating them turned out to be a **partial**, not total, unification —
the honest outcome the three call sites' actual needs called for:

- **BDPT and SPPM already shared one function** by the time this pass
  started (`bdpt.mojo` imports `sample_homogeneous_free_flight` directly
  from `sppm.mojo`) — nothing to do there except relocate it.
- **`_visible_transmittance` is a genuinely different operation**: a
  deterministic, ray-marched product of Beer-Lambert factors across
  possibly several medium segments and dielectric interfaces along one
  shadow ray, not a stochastic free-flight *distance* sample. It was
  already sharing the one piece that matters — `medium_sigma_t_spectral`,
  "what is this medium's spectral extinction" — so it was left as its own
  function rather than forced through `HomogeneousFreeFlight`'s shape.
- **`gpu.mojo`'s homogeneous branch models absorption differently on
  purpose**: it plays a real Russian-roulette coin
  (`u < sigma_s.r/sigma_t.r`) that terminates the path outright on
  absorption, the standard volumetric-path-tracing variance-reduction
  trick — whereas SPPM/BDPT's `HomogeneousFreeFlight.weight`/`.albedo`
  fields instead let the walk continue *deterministically*, multiplying
  throughput by the exact albedo every time. Both are unbiased estimators
  of the same integral; forcing them through one return shape would have
  meant rewriting one of the two working, extensively-verified strategies
  for no correctness gain — exactly the "don't force an awkward
  abstraction" case.

What **did** move into one place (`geometry.mojo`, the one module low
enough in the dependency graph — below `sppm.mojo`, `bdpt.mojo` and
`gpu.mojo` alike — for all three to import without a cycle):

- `HomogeneousFreeFlight` / `sample_homogeneous_free_flight` — the
  free-flight distance sampler itself (relocated from `sppm.mojo`,
  unchanged).
- `medium_sigma_t_spectral` — upsample a medium's `sigma_t` to the 4 hero
  wavelengths (relocated, unchanged; already shared by
  `_visible_transmittance`).
- `spectral_free_flight_weight` — SPPM/BDPT's full chromatic weight,
  including the collision branch's extra `sigma_t(lambda)/sigma_t.r`
  factor (relocated, unchanged).
- **`medium_transmittance_ratio_spectral`** — new. The exact
  upsample-then-exponentiate ratio (`exp(-(sigma_t(lambda) - sigma_t.r) *
  t)`) factored out of `spectral_free_flight_weight`'s `d0..d3`, since this
  is precisely the piece `gpu.mojo`'s homogeneous branch needs and nothing
  more (it applies its own sigma_s-ratio/Russian-roulette handling
  separately). `_sample_medium_core` now calls this instead of
  re-deriving the same upsample-then-exponentiate arithmetic inline —
  closing the gap where the historical ordering bug lived, without
  touching the branch's own absorption model. It also now calls
  `sample_homogeneous_free_flight` for the free-flight distance itself
  (same single `pcg.next_float()` draw, same `-log(u)/sigma_t.r` formula,
  RNG-stream-identical), rather than sampling it inline a third time.

Verified behavior-preserving 2026-09-10 across `make smoketest`,
`make causticstest`, `make unittest`, and a before/after render (against
the pre-refactor binary) of every scene in the volumetric/SSS/caustic test
corpus, all backends (`cpu-pt`/`cpu-vcm`/`cpu-sppm`/`gpu-pt`/`gpu-vcm`/
`gpu-sppm`): every comparison came back byte-identical or within float32
ULP noise (worst case ~1e-5 relative, from FP reassociation across the new
function-call boundary — not a systematic shift).

### Local majorants: 6.7x

A single global majorant forces the delta-tracking step size to whatever
the *densest voxel anywhere in the grid* demands, even while the ray is
crossing empty space — on `disney-cloud`, a fixed step across a 596-unit
bounding sphere took ~2400 candidates per segment, almost all null
collisions in vacuum. NanoVDB already stores a max-density value per tree
node (leaf, lower, upper), so `_sample_medium_core` instead walks the ray
one *node* at a time and uses that node's own max as the local majorant —
an empty upper node (spanning 4096³ voxels) is skipped in a single step
instead of thousands. Unbiased by the memorylessness of the exponential
distribution: when a sampled distance overshoots the current node's
extent, tracking simply resumes from the node boundary under the next
node's majorant. `uniformgrid` keeps its prior single-segment,
whole-ray-majorant behavior unchanged (it has no per-node structure to
exploit). Trilinear-interpolation leaf caching (reusing one leaf lookup
for the 7 neighboring stencil taps) adds a further, smaller win. Measured
on `disney-cloud`, 160×90/32spp, GPU: 34.2s (global majorant) → 6.1s
(local majorants) → 5.14s (+ leaf caching) — 6.7x cumulative.

A too-small majorant biases delta tracking *silently* — the medium simply
looks thinner, with no crash or obvious visual artifact — so every change
to the majorant descent is checked with `make nvdb_diff`, which validates
that the claimed bound is `>=` the true max over the node it covers, not
just that density lookups themselves are correct.

## Volumetric NEE bugs

Direct lighting from a volume scatter vertex has to attenuate the shadow
ray through whatever's between the scatter point and the light — media,
vacuum, and any surfaces in between — and weight the result correctly
against BSDF/phase-function sampling. Three separate, real bugs surfaced
here, each with a distinct symptom:

**Attenuating vacuum, not just the medium.** The homogeneous branch of
volume NEE computed `T = exp(-sigma_t * dist)` over the *whole* distance
to the light, including any vacuum beyond the medium's boundary — while
`uniformgrid`'s ratio-tracking branch correctly stopped attenuating once
the shadow ray left the grid's bounding box. A far light read 0.117x pbrt
(predicted by `e^2`, since the true optical depth to the boundary is half
what was computed); a control with an environment light, unaffected by
this path, read 1.001x, confirming the medium sampling itself was fine.
Fixed by bounding the shadow-ray segment at the first interface surface
it crosses — occlusion is already ruled out by the time this attenuation
runs, so any hit found along the way must be a non-opaque medium boundary.

**MIS distance measured from the wrong vertex.** `shade_interface`
advances a path's ray *origin* forward at every null (interface) surface
it crosses, without bending the ray. A path that scattered inside a medium
and then crossed such an interface on its way to an emitter therefore had
its emitter-hit MIS weight computed from `inter.tHit` — measured from the
interface crossing, not from the volume scattering vertex where the
competing NEE sample was actually taken. With an emitter close to the
interface, the two distances imply wildly different light pdfs, and both
the NEE and the emitter-hit strategy ended up taking a weight near 1 —
summing instead of partitioning one unit of weight, and reading 1.80x
pbrt. The fix (`PathState.mis_null_dist`, `a9ba7df1`) accumulates
distance crossed through null interfaces since the last real scatter; the
emitter-hit weight adds it back onto `t_hit` before computing a pdf, and
it resets to zero at every real scattering event. This is not actually a
volumetric bug — any path crossing a null interface between its last real
scatter and an emitter hit was affected — media just make that geometry
common. After the fix: 0.90x, with the diagnostic technique worth keeping:
measuring each MIS strategy *in isolation* (NEE-only, emitter-hit-only)
showed each was individually plausible (0.861x, 0.975x) and their naive
sum was exactly the observed 1.80x error.

**Shadow-ray self-intersection for close lights.** A volume-scatter NEE
shadow ray had its *origin* offset forward by a small absolute epsilon,
but its `tmax` was still measured from the original, un-offset scatter
point — so the ray overshot and clipped the emitter itself whenever the
light was within about 0.4 units. Every unoccluded sample inside that
radius was reported occluded and contributed nothing (`f79999f4`). Fixed
by measuring `tmax` from the point the ray actually starts at, not the
point it was conceptually cast from — the same fix pattern applies
anywhere an origin is nudged by an epsilon: keep the distance measurement
consistent with the actual ray, not the ideal one.

## VCM/BDPT volume connections

Bidirectional connections through a medium hit a related but distinct
family of bugs, all rooted in one fact: **volume vertices have no
`dVCM`/`dVC`/`dVM` MIS weights** (Veach/Georgiev's derivation assumes a
surface pdf that a phase function doesn't have in the same form), so any
code path that implicitly relied on those weights to avoid double-counting
volume vertices needed its own explicit handling instead.

Status: this is the state before 2026-09-29. Volume vertices now carry the
same `dVCM`/`dVC`/`dVM` recursion with no cosine (`paths/vcm/mis.mojo`,
`Scenes/vcm_volume_mis_derivation.py`), and they are weighted in both
connections and merges (merging uses a ball kernel). The history below is
kept for the failure shapes.

- **Albedo double-counted.** A stored volume light-vertex-cache (LVC)
  entry baked its own albedo into `v.beta`, but the connection code's
  volume branch *also* multiplied by the vertex's albedo (isotropic phase
  = `albedo/4π`) at connect time — double-counting once per volume vertex
  touched. Isolated by a direct camera-to-light-source connection alone:
  0.785x with the double count, 0.983x without, exactly a factor of
  `1/albedo`.
- **An n-scatter photon connected (n+1) times.** For an area light, LVC
  index 0 *is* the light-source vertex; every later index is one more real
  scatter along the same photon. A camera volume vertex connecting to
  every stored index therefore summed the same physical path once per
  scatter along it. Fixed by restricting a volume connection to index 0
  only when that index is itself light-originated — gated on the light
  path's own origin flag, not on the light *type*, since distant/point/
  infinite lights store no light-source vertex at all and a naive "stop
  storing volume vertices at index 0" fix broke those paths entirely
  (an env-lit slab dropped from 1.35x to 0.44x during one wrong attempt).
- **Unweighted `(s,t)` splits summed without limit.** Connecting a camera
  vertex to light-cache vertex `s` and to `s+1` reaches paths of different
  total length — both legitimate on their own — but they are also two of
  several `(s,t)` splits that reach a path of any *given* length, and
  those splits are competing strategies that must share one unit of MIS
  weight. The `dVCM`/`dVC` machinery enforces that for the pairs it
  covers; it does not cover volume vertices, so those pairs came back at
  full weight and simply summed. The diagnostic signature: capping the
  light-vertex count at 1/2/3/all on an env-lit slab gave 1.027 / 1.388 /
  1.651 / 1.969x pbrt — each additional split adding a roughly *constant*
  amount that never decays with more samples. That non-decaying-increment
  shape is the general signature of an unweighted sum over competing
  strategies, worth recognizing in any similar sweep. Fixed
  (`edf77c3e`) by summing every MIS-weighted pair but taking at most one
  *unweighted* pair (lowest index) per camera vertex, restoring exactly
  one strategy per path length. Keyed on the *pair*, not on which side
  originates in a medium — a surface camera vertex connecting to several
  volume light vertices is the identical over-count from the other side,
  and an earlier, light-type-keyed version of the fix missed it.

Combined effect of the three fixes: a far-light control went from 2.68x to
0.98x pbrt, a close light from 3.50x to 0.92x, a three-light scene to
0.98x. Real MIS weights for volume vertices followed on 2026-09-29 (see
above); the "at most one unweighted pair" rule stays for vertex pairs that
still have no weight.

## Validating without a reference renderer

The most useful check for volumetric correctness needs no reference image
at all: a **conservative medium (single-scattering albedo exactly 1) in a
spatially uniform lighting environment must be exactly invisible** —
radiative equilibrium means the outgoing radiance equals the environment's
radiance everywhere, independent of the medium's density, thickness, or
phase function. Every pixel should read exactly 1.0× the environment,
whatever the scene. This analytic case caught several bugs whose
symptoms were suspiciously round numbers: a missing volume-NEE partner
left the conservative case reading exactly 0.500 (one MIS strategy
missing its complement), and a null-interface bug that clobbered MIS
state left it at exactly 1.498 (one strategy taking full weight on top of
an already-complete 1.0 estimate). An exact simple ratio against a known
analytic answer is a strong hint to look at *strategy weights*, not at the
sampler.

Two traps worth remembering when using this test: it is only meaningful
once the medium is confirmed to actually be entered (an inverted bounding
volume's winding can make "invisible because energy is conserved" and
"invisible because nothing was ever sampled" look identical — instrument
the in-medium event count first); and a 1×1×1 density grid interpolates
degenerately in both gonzales and pbrt, disagreeing with each other by
30%+ even though each independently matches the analytic answer — use a
grid several voxels across before trusting any cross-renderer ratio.
