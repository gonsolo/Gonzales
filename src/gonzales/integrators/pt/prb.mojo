# Material gradients by path replay backpropagation (Vicini et al. 2021). A replay pass re-traces each
# path knowing its primal radiance; at a differentiable vertex the radiance that came through each
# scattered direction weights d(f*cos)/d(params) of the real BSDF, with sampling pdfs and MIS weights
# held fixed. std.autodiff differentiates the BSDF evaluation, the spectral uplift and the film.

from std.autodiff import autodiff, detach
from std.memory import Pointer

from gonzales.core.geometry import RGB, Vec3f
from gonzales.transport.ad_record import AD_DIFFUSE, AD_GGX, AD_SCRATCH, ADRecorder, ADVertex, ad_add, ad_path
from gonzales.transport.bxdf import _eval_conductor_ggx_spectral
from gonzales.transport.render_state import PathState
from gonzales.core.spectrum import (
    SampledWavelengths, SpectralHandle, SpectralSample, rgb_to_spectral_sample, spectral_sample_to_rgb,
)

comptime F32x4 = SIMD[DType.float32, 4]


@fieldwise_init
struct ADIO(TrivialRegisterPassable):
    """Gradient render inputs: the pixel adjoint (W*H*3, film scale and 1/spp folded in) and the
    gradient of AD_NPARAM floats per material."""
    var resid: Pointer[Float32, MutUntrackedOrigin]
    var dparams: Pointer[Float32, MutUntrackedOrigin]
    var nparam: Int
    var width: Int
    var no_rr: Bool


def adio_none() -> ADIO:
    return ADIO(Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), 0, 0, False)


def _lane(s: SpectralSample, i: Int) -> Float32:
    return s.v0 if i == 0 else (s.v1 if i == 1 else (s.v2 if i == 2 else s.v3))


def _finite(v: Float32) -> Bool:
    return v == v and abs(v) < Float32(1e30)


def diffuse_term(theta: Pointer[Float32, MutUntrackedOrigin], w: Pointer[Float32, MutUntrackedOrigin],
                 coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int,
                 cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
                 cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
                 wl: SampledWavelengths) -> Float32:
    var rho = rgb_to_spectral_sample(coeffs, res, cie_x, cie_y, cie_z, d65,
                                     theta[unsafe_offset=0], theta[unsafe_offset=1], theta[unsafe_offset=2], wl)
    return (w[unsafe_offset=0] * rho.v0 + w[unsafe_offset=1] * rho.v1
            + w[unsafe_offset=2] * rho.v2 + w[unsafe_offset=3] * rho.v3)


def ggx_term(theta: Pointer[Float32, MutUntrackedOrigin], w: Pointer[Float32, MutUntrackedOrigin],
             n: Vec3f, wo: Vec3f, wi: Vec3f,
             coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int,
             cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
             cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
             wl: SampledWavelengths) -> Float32:
    var f = _eval_conductor_ggx_spectral(n, wo, wi, theta[unsafe_offset=3],
                                         RGB(theta[unsafe_offset=0], theta[unsafe_offset=1], theta[unsafe_offset=2]),
                                         coeffs, res, cie_x, cie_y, cie_z, d65, wl)
    return (w[unsafe_offset=0] * f.v0 + w[unsafe_offset=1] * f.v1
            + w[unsafe_offset=2] * f.v2 + w[unsafe_offset=3] * f.v3)


def film_term(est: Pointer[Float32, MutUntrackedOrigin], adj: Pointer[Float32, MutUntrackedOrigin],
              coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int,
              cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
              cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
              wl: SampledWavelengths) -> Float32:
    var s = SpectralSample(est[unsafe_offset=0], est[unsafe_offset=1], est[unsafe_offset=2], est[unsafe_offset=3])
    var rgb = spectral_sample_to_rgb(coeffs, res, cie_x, cie_y, cie_z, d65, s, wl)
    return adj[unsafe_offset=0] * rgb[0] + adj[unsafe_offset=1] * rgb[1] + adj[unsafe_offset=2] * rgb[2]


def _vertex_f(kind: Int32, theta: F32x4, n: Vec3f, wo: Vec3f, wi: Vec3f, sp: SpectralHandle,
              wl: SampledWavelengths) -> SpectralSample:
    if kind == AD_GGX:
        return _eval_conductor_ggx_spectral(n, wo, wi, theta[3], RGB(theta[0], theta[1], theta[2]),
                                            sp.coeffs, sp.res, sp.cie_x, sp.cie_y, sp.cie_z, sp.d65, wl)
    return rgb_to_spectral_sample(sp.coeffs, sp.res, sp.cie_x, sp.cie_y, sp.cie_z, sp.d65,
                                  theta[0], theta[1], theta[2], wl)


def ad_vertex_grad(kind: Int32, theta: F32x4, n: Vec3f, wo: Vec3f, wi: Vec3f, sp: SpectralHandle,
                   wl: SampledWavelengths, c: SpectralSample, dest: SpectralSample,
                   scratch: Pointer[Float32, MutUntrackedOrigin]) -> F32x4:
    """d/d(theta) of sum_i dest_i * c_i * f_i(theta) / f_i, the share of radiance c that came through
    (wo, wi), which f*cos (diffuse: the uplifted albedo) scaled."""
    var f = _vertex_f(kind, theta, n, wo, wi, sp, wl)
    var th = scratch
    var dth = scratch + 4
    var w = scratch + 8
    for i in range(4):
        th[unsafe_offset=i] = theta[i]
        dth[unsafe_offset=i] = 0.0
        var fi = _lane(f, i)
        var wi_ = _lane(dest, i) * _lane(c, i) / fi if fi > Float32(1e-12) else Float32(0.0)
        w[unsafe_offset=i] = wi_ if _finite(wi_) else Float32(0.0)
    if kind == AD_GGX:
        autodiff[ggx_term](th, dth, detach(w), detach(n), detach(wo), detach(wi), detach(sp.coeffs), sp.res,
                           detach(sp.cie_x), detach(sp.cie_y), detach(sp.cie_z), detach(sp.d65), detach(wl))
    else:
        autodiff[diffuse_term](th, dth, detach(w), detach(sp.coeffs), sp.res, detach(sp.cie_x),
                               detach(sp.cie_y), detach(sp.cie_z), detach(sp.d65), detach(wl))
    var g = F32x4(dth[unsafe_offset=0], dth[unsafe_offset=1], dth[unsafe_offset=2], dth[unsafe_offset=3])
    for i in range(4):
        if not _finite(g[i]):
            return F32x4(0)   # the uplift's derivative is unbounded where a channel reaches 0 or 1
    return g


def ad_path_begin(rec: ADRecorder, p: Int, final: SpectralSample, wl: SampledWavelengths, adj: RGB,
                  sp: SpectralHandle):
    """Replay start: nothing pending, and d(loss)/d(path radiance) from the pixel adjoint."""
    var est = rec.scratch + AD_SCRATCH * p
    var dest = est + 4
    var a = est + 8
    est[unsafe_offset=0] = final.v0
    est[unsafe_offset=1] = final.v1
    est[unsafe_offset=2] = final.v2
    est[unsafe_offset=3] = final.v3
    for i in range(4):
        dest[unsafe_offset=i] = 0.0
    a[unsafe_offset=0] = adj.r
    a[unsafe_offset=1] = adj.g
    a[unsafe_offset=2] = adj.b
    autodiff[film_term](est, dest, detach(a), detach(sp.coeffs), sp.res, detach(sp.cie_x),
                        detach(sp.cie_y), detach(sp.cie_z), detach(sp.d65), detach(wl))
    var d = SpectralSample(dest[unsafe_offset=0], dest[unsafe_offset=1], dest[unsafe_offset=2], dest[unsafe_offset=3])
    var ok = _finite(final.v0) and _finite(final.v1) and _finite(final.v2) and _finite(final.v3)
    var z = Vec3f(Float32(0))
    # A NaN sample is black on the film, so it has no gradient.
    rec.verts[unsafe_offset=p] = ADVertex(Int32(-1), AD_DIFFUSE, F32x4(0), z, z, z, SpectralSample(Float32(0)),
                                          d if ok else SpectralSample(Float32(0)), F32x4(0), Int32(-1))


def ad_flush(rec: ADRecorder, p: Int, est: SpectralSample, final: SpectralSample, wl: SampledWavelengths,
             sp: SpectralHandle):
    """The path's pending vertex, once everything it scattered is known: the radiance gathered since.
    A diffuse vertex's NEE scales the same way, so it counts here; a glossy one's went with its shadow rays."""
    var v = rec.verts[unsafe_offset=p]
    if v.mat < Int32(0):
        return
    rec.verts[unsafe_offset=p].mat = Int32(-1)
    if v.kind == AD_GGX and v.wi.x == Float32(0) and v.wi.y == Float32(0) and v.wi.z == Float32(0):
        return
    var c = final - (v.before if v.kind == AD_DIFFUSE else est)
    ad_add(rec.dparams, v.mat, ad_vertex_grad(v.kind, v.theta, v.n, v.wo, v.wi, sp, wl, c, v.dest,
                                              rec.scratch + AD_SCRATCH * p))


def ad_nee_stash(rec: ADRecorder, path_ptr: Pointer[PathState, MutUntrackedOrigin], wl_dir: Vec3f,
                 contrib: SpectralSample, sp: SpectralHandle):
    """A glossy vertex's NEE candidate: its gradient waits for the shadow ray."""
    if not rec.replay:
        return
    var p = ad_path(rec, path_ptr)
    var v = rec.verts[unsafe_offset=p]
    if v.mat < Int32(0) or v.kind != AD_GGX:
        return
    rec.verts[unsafe_offset=p].stash = ad_vertex_grad(AD_GGX, v.theta, v.n, v.wo, wl_dir, sp, path_ptr[].wavelengths,
                                                      contrib, v.dest, rec.scratch + AD_SCRATCH * p)
    rec.verts[unsafe_offset=p].stash_mat = v.mat
