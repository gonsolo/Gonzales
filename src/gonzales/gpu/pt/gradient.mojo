# GPU gradient renders: after a batch's bounces, one thread per path turns its recorded diffuse
# vertices into material gradients (integrators/pt/prb.mojo).

from std.memory import Pointer
from max.gpu import block_dim, block_idx, thread_idx

from gonzales.core.geometry import RGB
from gonzales.core.spectrum import SpectralHandle
from gonzales.integrators.pt.prb import ad_vertex_gradient
from gonzales.transport.ad_record import ADRecord
from gonzales.transport.render_state import PathState


def prb_gradient_gpu(
    paths: Pointer[PathState, MutUntrackedOrigin],
    records: Pointer[ADRecord, MutUntrackedOrigin],
    counts: Pointer[Int32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    resid: Pointer[Float32, MutUntrackedOrigin],
    dparams: Pointer[Float32, MutUntrackedOrigin],
    capacity: Int64, n_paths: Int64, n_pixels: Int64,
    coeffs: Pointer[Float32, MutUntrackedOrigin], res: Int64,
    cie_x: Pointer[Float32, MutUntrackedOrigin], cie_y: Pointer[Float32, MutUntrackedOrigin],
    cie_z: Pointer[Float32, MutUntrackedOrigin], d65: Pointer[Float32, MutUntrackedOrigin],
):
    var p = Int(block_idx.x * block_dim.x + thread_idx.x)
    if p >= Int(n_paths):
        return
    var sp = SpectralHandle(coeffs, Int(res), cie_x, cie_y, cie_z, d65)
    var px = p % Int(n_pixels)
    var adj = RGB(resid[unsafe_offset=3 * px], resid[unsafe_offset=3 * px + 1], resid[unsafe_offset=3 * px + 2])
    var cap = Int(capacity)
    for k in range(Int(counts[unsafe_offset=p])):
        ad_vertex_gradient(sp, records[unsafe_offset=p * cap + k], paths[unsafe_offset=p].estimate,
                           paths[unsafe_offset=p].wavelengths, adj, dparams, scratch + 21 * p)


def zero_counts_gpu(counts: Pointer[Int32, MutUntrackedOrigin], n: Int64):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < Int(n):
        counts[unsafe_offset=i] = Int32(0)
