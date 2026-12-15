from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.math import sqrt
from gonzales.core.camera import Camera
from gonzales.core.geometry import Point3f, Vec3f, Resolution

# Mirror of C struct CameraState from viewer.h (40 bytes, pointer-passed).
# Layout: Point3f position (12) + Vec3f direction (12) + Vec3f up (12) + Int32 cameraChanged (4) = 40 B
@fieldwise_init
struct CameraState(TrivialRegisterPassable):
    var position: Point3f
    var direction: Vec3f
    var up: Vec3f
    var cameraChanged: Int32

# Opaque C pointer to the Viewer object.  Treat as UInt8* to stay away from
# the !kgen.pointer<none> representation that Mojo 1.0 rejects.
comptime ViewerHandle = Pointer[UInt8, MutUntrackedOrigin]

def viewer_create[Ot: Origin[mut=True]](res: Resolution,
                 title: Pointer[UInt8, Ot],
                 fullscreen: Int32) -> ViewerHandle:
    return external_call["viewer_create", ViewerHandle,
        Int32, Int32, Pointer[UInt8, MutUntrackedOrigin], Int32](Int32(res.width), Int32(res.height), title.unsafe_origin_cast[MutUntrackedOrigin](), fullscreen)

def viewer_update_framebuffer[Opx: Origin[mut=True]](v: ViewerHandle,
                              pixels: Pointer[Float32, Opx],
                              res: Resolution):
    external_call["viewer_update_framebuffer", NoneType,
        ViewerHandle, Pointer[Float32, MutUntrackedOrigin], Int32, Int32](
        v, pixels.unsafe_origin_cast[MutUntrackedOrigin](), Int32(res.width), Int32(res.height))

def viewer_should_close(v: ViewerHandle) -> Int32:
    return external_call["viewer_should_close", Int32, ViewerHandle](v)

def viewer_poll_events(v: ViewerHandle):
    external_call["viewer_poll_events", NoneType, ViewerHandle](v)

# CameraState is 40 bytes — too large for register return on x86-64.
# The C API uses output pointers; we wrap them here for ergonomics.
def viewer_get_camera_state[Or: Origin[mut=True]](v: ViewerHandle, result: Pointer[CameraState, Or]):
    external_call["viewer_get_camera_state", NoneType, ViewerHandle, Pointer[CameraState, MutUntrackedOrigin]](v, result.unsafe_origin_cast[MutUntrackedOrigin]())

def viewer_set_camera_state[Os: Origin[mut=True]](v: ViewerHandle, state: Pointer[CameraState, Os]):
    external_call["viewer_set_camera_state", NoneType, ViewerHandle, Pointer[CameraState, MutUntrackedOrigin]](v, state.unsafe_origin_cast[MutUntrackedOrigin]())

def viewer_take_key(v: ViewerHandle) -> Int32:
    """The last key the viewer does not use itself (a GLFW key code), 0 if none since the last call."""
    return external_call["viewer_take_key", Int32, ViewerHandle](v)

def viewer_destroy(v: ViewerHandle):
    external_call["viewer_destroy", NoneType, ViewerHandle](v)

# Set the camera pose from position/direction/up.
def build_camera_to_world[Ocs: Origin[mut=True]](cs: Pointer[CameraState, Ocs], camera: Camera):
    var dx = cs[unsafe_offset=0].direction.x; var dy = cs[unsafe_offset=0].direction.y; var dz = cs[unsafe_offset=0].direction.z
    var ux = cs[unsafe_offset=0].up.x;        var uy = cs[unsafe_offset=0].up.y;        var uz = cs[unsafe_offset=0].up.z

    # right = normalize(cross(dir, up))
    var rx = dy * uz - dz * uy
    var ry = dz * ux - dx * uz
    var rz = dx * uy - dy * ux
    var rlen = sqrt(rx * rx + ry * ry + rz * rz)
    if rlen < Float32(1e-6): rlen = Float32(1)
    rx /= rlen; ry /= rlen; rz /= rlen

    # true_up = cross(right, dir)  — reorthogonalize
    var tux = ry * dz - rz * dy
    var tuy = rz * dx - rx * dz
    var tuz = rx * dy - ry * dx

    camera.set_pose(Vec3f(rx, ry, rz), Vec3f(tux, tuy, tuz), Vec3f(dx, dy, dz), cs[unsafe_offset=0].position)


def viewer_denoise_enabled(v: ViewerHandle) -> Int32:
    return external_call["viewer_denoise_enabled", Int32, ViewerHandle](v)


def viewer_monitor_size() -> Tuple[Int32, Int32]:
    var dims = unsafe_alloc[Int32](2)
    dims[unsafe_offset=0] = Int32(0); dims[unsafe_offset=1] = Int32(0)
    external_call["viewer_monitor_size", NoneType, Pointer[Int32, MutUntrackedOrigin], Pointer[Int32, MutUntrackedOrigin]](dims, dims.unsafe_offset(1))
    var w = dims[unsafe_offset=0]
    var h = dims[unsafe_offset=1]
    dims.unsafe_free()
    return (w, h)
