# GPU gradient renders: the kernels around a batch's replay pass (integrators/pt/prb.mojo).

from std.memory import Pointer
from max.gpu import block_dim, block_idx, thread_idx

from gonzales.core.geometry import RGB
from gonzales.core.spectrum import SpectralHandle, SpectralSample
from gonzales.integrators.pt.prb import ad_flush, ad_path_begin
from gonzales.transport.ad_record import ADNee, ADRecorder, ADVertex
from gonzales.transport.render_state import PathState, SHADOW_SLOTS


def ad_replay_begin_gpu(
    paths: Pointer[PathState, MutUntrackedOrigin],
    verts: Pointer[ADVertex, MutUntrackedOrigin],
    finals: Pointer[SpectralSample, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    resid: Pointer[Float32, MutUntrackedOrigin],
    n_paths: Int64, n_pixels: Int64,
    coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int64,
    cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
    cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
):
    """After the primal pass: each path's radiance, and d(loss)/d(radiance) from its pixel."""
    var p = Int(block_idx.x * block_dim.x + thread_idx.x)
    if p >= Int(n_paths):
        return
    var sp = SpectralHandle(coeffs, Int(res), cie_x, cie_y, cie_z, d65)
    var px = p % Int(n_pixels)
    var final = paths[unsafe_offset=p].estimate
    finals[unsafe_offset=p] = final
    var rec = ADRecorder(verts, Pointer[ADNee, MutUntrackedOrigin].unsafe_dangling(), scratch,
                         Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), Int(paths), True, False)
    ad_path_begin(rec, p, final, paths[unsafe_offset=p].wavelengths,
                  RGB(resid[unsafe_offset=3 * px], resid[unsafe_offset=3 * px + 1], resid[unsafe_offset=3 * px + 2]), sp)


def ad_flush_gpu(
    paths: Pointer[PathState, MutUntrackedOrigin],
    verts: Pointer[ADVertex, MutUntrackedOrigin],
    nee: Pointer[ADNee, MutUntrackedOrigin],
    finals: Pointer[SpectralSample, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    dparams: Pointer[Float32, MutUntrackedOrigin],
    n_paths: Int64,
    coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int64,
    cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
    cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
):
    """Between bounces of the replay: pending vertices out, last bounce's shadow gradients cleared."""
    var p = Int(block_idx.x * block_dim.x + thread_idx.x)
    if p >= Int(n_paths):
        return
    var sp = SpectralHandle(coeffs, Int(res), cie_x, cie_y, cie_z, d65)
    var rec = ADRecorder(verts, nee, scratch, dparams, Int(paths), True, False)
    ad_flush(rec, p, paths[unsafe_offset=p].estimate, finals[unsafe_offset=p], paths[unsafe_offset=p].wavelengths, sp)
    comptime for s in range(SHADOW_SLOTS):
        nee[unsafe_offset=p * SHADOW_SLOTS + s].mat = Int32(-1)
