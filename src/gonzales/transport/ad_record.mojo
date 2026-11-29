# Per-vertex records for material gradients (integrators/pt/prb.mojo): which material a diffuse
# vertex hit, its albedo, and the radiance its path had gathered before it.

from std.memory import Pointer

from gonzales.core.geometry import RGB
from gonzales.core.spectrum import SpectralSample


@fieldwise_init
struct ADRecord(TrivialRegisterPassable):
    var path: Int32
    var mat: Int32
    var before: SpectralSample
    var alb: RGB


@fieldwise_init
struct ADRecorder(TrivialRegisterPassable):
    """Record k of path p is records[p * capacity + k]; counts[p] says how many there are."""
    var records: Pointer[ADRecord, MutUntrackedOrigin]
    var counts: Pointer[Int32, MutUntrackedOrigin]
    var capacity: Int     # per path
    var paths_base: Int   # address of the PathState array
    var no_rr: Bool       # gradient checks: no Russian roulette, so finite differences are smooth


def ad_recorder_none() -> ADRecorder:
    return ADRecorder(Pointer[ADRecord, MutUntrackedOrigin].unsafe_dangling(),
                      Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), 0, 0, False)


@always_inline
def ad_record(rec: ADRecorder, path: Int, mat: Int, before: SpectralSample, alb: RGB):
    if rec.capacity == 0:
        return
    var k = Int(rec.counts[unsafe_offset=path])
    if k < rec.capacity:
        rec.records[unsafe_offset=path * rec.capacity + k] = ADRecord(Int32(path), Int32(mat), before, alb)
        rec.counts[unsafe_offset=path] = Int32(k + 1)


@fieldwise_init
struct ADDevice(TrivialRegisterPassable):
    """GPU gradient renders: device buffers for the recorder, the pixel adjoint and the gradient."""
    var records: Pointer[ADRecord, MutUntrackedOrigin]
    var counts: Pointer[Int32, MutUntrackedOrigin]
    var scratch: Pointer[Float32, MutUntrackedOrigin]   # 21 floats per path
    var resid: Pointer[Float32, MutUntrackedOrigin]
    var dparams: Pointer[Float32, MutUntrackedOrigin]
    var capacity: Int
    var nparam: Int
    var no_rr: Bool


def ad_device_none() -> ADDevice:
    return ADDevice(Pointer[ADRecord, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), 0, 0, False)
