# Material gradients for the path tracer (path replay backpropagation, Vicini et al. 2021).
# A diffuse albedo enters a sample linearly, through the BSDF weight and the NEE term at its vertex,
# so d(sample)/d(rho_k(lambda)) = (radiance gathered from vertex k on) / rho_k(lambda). The forward
# render records, per diffuse vertex, the radiance gathered before it; std.autodiff differentiates
# the spectral uplift and the film conversion.

from std.autodiff import autodiff, detach
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.atomic import Atomic
from std.sys.info import is_gpu

from gonzales.core.geometry import RGB
from gonzales.transport.ad_record import ADRecord
from gonzales.core.spectrum import (
    SampledWavelengths, SpectralHandle, SpectralSample, rgb_to_spectral_sample, spectral_sample_to_rgb,
)


@fieldwise_init
struct ADIO(TrivialRegisterPassable):
    """Gradient render inputs: the pixel adjoint (W*H*3, film scale and 1/spp folded in) and the
    gradient of 3 floats per material."""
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


def uplift_term(alb: Pointer[Float32, MutUntrackedOrigin], weight: Pointer[Float32, MutUntrackedOrigin],
                coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int,
                cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
                cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
                wl: SampledWavelengths) -> Float32:
    var rho = rgb_to_spectral_sample(coeffs, res, cie_x, cie_y, cie_z, d65,
                                     alb[unsafe_offset=0], alb[unsafe_offset=1], alb[unsafe_offset=2], wl)
    return (weight[unsafe_offset=0] * rho.v0 + weight[unsafe_offset=1] * rho.v1
            + weight[unsafe_offset=2] * rho.v2 + weight[unsafe_offset=3] * rho.v3)


def film_term(est: Pointer[Float32, MutUntrackedOrigin], adj: Pointer[Float32, MutUntrackedOrigin],
              coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int,
              cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
              cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
              wl: SampledWavelengths) -> Float32:
    var s = SpectralSample(est[unsafe_offset=0], est[unsafe_offset=1], est[unsafe_offset=2], est[unsafe_offset=3])
    var rgb = spectral_sample_to_rgb(coeffs, res, cie_x, cie_y, cie_z, d65, s, wl)
    return adj[unsafe_offset=0] * rgb[0] + adj[unsafe_offset=1] * rgb[1] + adj[unsafe_offset=2] * rgb[2]


def ad_vertex_gradient(sp: SpectralHandle, rec: ADRecord, final: SpectralSample, wl: SampledWavelengths,
                       pixel_adj: RGB, dparams: Pointer[Float32, MutUntrackedOrigin], scratch: Pointer[Float32, MutUntrackedOrigin]):
    """Adds one recorded vertex's share to dparams. `scratch` holds 21 floats."""
    for i in range(4):
        var v = _lane(final, i)
        if not (v == v and abs(v) < Float32(1e30)):
            return   # a NaN sample is black on the film, so it has no gradient
    var est = scratch
    var dest = scratch + 4
    var adj = scratch + 8
    var alb = scratch + 11
    var dalb = scratch + 14
    var weight = scratch + 17   # 4 floats, up to 21
    est[unsafe_offset=0] = final.v0
    est[unsafe_offset=1] = final.v1
    est[unsafe_offset=2] = final.v2
    est[unsafe_offset=3] = final.v3
    for i in range(4):
        dest[unsafe_offset=i] = 0.0
    adj[unsafe_offset=0] = pixel_adj.r
    adj[unsafe_offset=1] = pixel_adj.g
    adj[unsafe_offset=2] = pixel_adj.b
    # d(loss)/d(sample radiance at each hero wavelength).
    autodiff[film_term](est, dest, detach(adj), detach(sp.coeffs), sp.res, detach(sp.cie_x),
                        detach(sp.cie_y), detach(sp.cie_z), detach(sp.d65), detach(wl))
    alb[unsafe_offset=0] = rec.alb.r
    alb[unsafe_offset=1] = rec.alb.g
    alb[unsafe_offset=2] = rec.alb.b
    var rho = rgb_to_spectral_sample(sp.coeffs, sp.res, sp.cie_x, sp.cie_y, sp.cie_z, sp.d65,
                                     rec.alb.r, rec.alb.g, rec.alb.b, wl)
    for i in range(4):
        var r = _lane(rho, i)
        var after = _lane(final, i) - _lane(rec.before, i)
        weight[unsafe_offset=i] = dest[unsafe_offset=i] * after / r if r > Float32(1e-12) else Float32(0.0)
    for c in range(3):
        dalb[unsafe_offset=c] = 0.0
    autodiff[uplift_term](alb, dalb, detach(weight), detach(sp.coeffs), sp.res, detach(sp.cie_x),
                          detach(sp.cie_y), detach(sp.cie_z), detach(sp.d65), detach(wl))
    var base = 3 * Int(rec.mat)
    for c in range(3):
        var d = dalb[unsafe_offset=c]
        if not (d == d and abs(d) < Float32(1e30)):
            return   # the uplift's derivative is unbounded where a channel reaches 0 or 1
    for c in range(3):
        comptime if is_gpu():
            _ = Atomic.fetch_add(dparams.unsafe_offset(base + c), dalb[unsafe_offset=c])
        else:
            dparams[unsafe_offset=base + c] += dalb[unsafe_offset=c]
