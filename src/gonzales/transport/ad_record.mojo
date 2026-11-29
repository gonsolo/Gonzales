# Path replay state for material gradients (integrators/pt/prb.mojo). The replay pass re-traces each
# path: a path keeps one pending vertex, flushed at its next bounce, and each NEE candidate of a
# vertex carries its gradient to the shadow ray that decides whether it counts.

from std.atomic import Atomic
from std.memory import Pointer
from std.sys import size_of
from std.sys.info import is_gpu

from gonzales.core.geometry import Vec3f
from gonzales.core.spectrum import SpectralSample
from gonzales.transport.render_state import PathState

comptime AD_DIFFUSE: Int32 = 0
comptime AD_GGX: Int32 = 1
comptime AD_NPARAM = 4   # per material: albedo (conductor: reflectance) rgb, GGX alpha
comptime AD_SCRATCH = 16   # floats per path


@fieldwise_init
struct ADVertex(TrivialRegisterPassable):
    var mat: Int32   # -1: nothing pending
    var kind: Int32
    var theta: SIMD[DType.float32, 4]
    var n: Vec3f
    var wo: Vec3f
    var wi: Vec3f   # zero until sampled
    var before: SpectralSample   # path radiance before the vertex
    var dest: SpectralSample     # d(loss)/d(path radiance), fixed per path
    var stash: SIMD[DType.float32, 4]   # gradient of the NEE candidate on its way to a shadow ray
    var stash_mat: Int32


@fieldwise_init
struct ADNee(TrivialRegisterPassable):
    """What a deferred shadow ray adds to the gradient when unblocked."""
    var mat: Int32
    var g: SIMD[DType.float32, 4]


@fieldwise_init
struct ADRecorder(TrivialRegisterPassable):
    var verts: Pointer[ADVertex, MutUntrackedOrigin]   # per path
    var nee: Pointer[ADNee, MutUntrackedOrigin]        # per shadow task
    var scratch: Pointer[Float32, MutUntrackedOrigin]  # AD_SCRATCH per path
    var dparams: Pointer[Float32, MutUntrackedOrigin]
    var paths_base: Int   # address of the PathState array
    var replay: Bool
    var no_rr: Bool       # gradient checks: no Russian roulette, so finite differences are smooth


def ad_recorder_none() -> ADRecorder:
    return ADRecorder(Pointer[ADVertex, MutUntrackedOrigin].unsafe_dangling(),
                      Pointer[ADNee, MutUntrackedOrigin].unsafe_dangling(),
                      Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                      Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), 0, False, False)


@always_inline
def ad_path(rec: ADRecorder, path_ptr: Pointer[PathState, MutUntrackedOrigin]) -> Int:
    return (Int(path_ptr) - rec.paths_base) // size_of[PathState]()


@always_inline
def ad_add(dparams: Pointer[Float32, MutUntrackedOrigin], mat: Int32, g: SIMD[DType.float32, 4]):
    var base = AD_NPARAM * Int(mat)
    for c in range(AD_NPARAM):
        comptime if is_gpu():
            _ = Atomic.fetch_add(dparams.unsafe_offset(base + c), g[c])
        else:
            dparams[unsafe_offset=base + c] += g[c]


@always_inline
def ad_begin_vertex(rec: ADRecorder, path_ptr: Pointer[PathState, MutUntrackedOrigin], mat: Int, kind: Int32,
                    theta: SIMD[DType.float32, 4], n: Vec3f, wo: Vec3f):
    if not rec.replay:
        return
    var p = ad_path(rec, path_ptr)
    var v = rec.verts[unsafe_offset=p]
    v.mat = Int32(mat)
    v.kind = kind
    v.theta = theta
    v.n = n
    v.wo = wo
    v.wi = Vec3f(Float32(0))
    v.before = path_ptr[].estimate
    v.stash_mat = Int32(-1)
    rec.verts[unsafe_offset=p] = v


@always_inline
def ad_set_wi(rec: ADRecorder, path_ptr: Pointer[PathState, MutUntrackedOrigin], wi: Vec3f):
    if rec.replay:
        rec.verts[unsafe_offset=ad_path(rec, path_ptr)].wi = wi


@always_inline
def ad_nee_enqueued(rec: ADRecorder, p: Int, task: Int):
    """A shadow task takes the path's stashed NEE gradient, or none."""
    if not rec.replay:
        return
    rec.nee[unsafe_offset=task] = ADNee(rec.verts[unsafe_offset=p].stash_mat, rec.verts[unsafe_offset=p].stash)
    rec.verts[unsafe_offset=p].stash_mat = Int32(-1)


@always_inline
def ad_nee_inline(rec: ADRecorder, p: Int, visible: Bool):
    """A candidate traced on the spot: its stashed gradient counts when visible."""
    if not rec.replay:
        return
    var m = rec.verts[unsafe_offset=p].stash_mat
    if m >= Int32(0) and visible:
        ad_add(rec.dparams, m, rec.verts[unsafe_offset=p].stash)
    rec.verts[unsafe_offset=p].stash_mat = Int32(-1)


@always_inline
def ad_nee_resolved(rec: ADRecorder, task: Int):
    """An unblocked deferred shadow ray."""
    if rec.replay and rec.nee[unsafe_offset=task].mat >= Int32(0):
        ad_add(rec.dparams, rec.nee[unsafe_offset=task].mat, rec.nee[unsafe_offset=task].g)


@fieldwise_init
struct ADDevice(TrivialRegisterPassable):
    """GPU gradient renders: device buffers for the replay state, the pixel adjoint and the gradient."""
    var verts: Pointer[ADVertex, MutUntrackedOrigin]
    var nee: Pointer[ADNee, MutUntrackedOrigin]
    var finals: Pointer[SpectralSample, MutUntrackedOrigin]
    var scratch: Pointer[Float32, MutUntrackedOrigin]
    var resid: Pointer[Float32, MutUntrackedOrigin]
    var dparams: Pointer[Float32, MutUntrackedOrigin]
    var nparam: Int
    var replay: Bool
    var no_rr: Bool


def ad_device_none() -> ADDevice:
    return ADDevice(Pointer[ADVertex, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[ADNee, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[SpectralSample, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), 0, False, False)
