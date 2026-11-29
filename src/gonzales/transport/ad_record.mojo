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
    var records: Pointer[ADRecord, MutUntrackedOrigin]
    var count: Pointer[Int32, MutUntrackedOrigin]
    var capacity: Int
    var paths_base: Int   # address of the tile's PathState array
    var no_rr: Bool       # gradient checks: no Russian roulette, so finite differences are smooth


def ad_recorder_none() -> ADRecorder:
    return ADRecorder(Pointer[ADRecord, MutUntrackedOrigin].unsafe_dangling(),
                      Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), 0, 0, False)


@always_inline
def ad_record(rec: ADRecorder, path: Int, mat: Int, before: SpectralSample, alb: RGB):
    if rec.capacity == 0:
        return
    var k = Int(rec.count[])
    if k < rec.capacity:
        rec.records[unsafe_offset=k] = ADRecord(Int32(path), Int32(mat), before, alb)
        rec.count[] = Int32(k + 1)
