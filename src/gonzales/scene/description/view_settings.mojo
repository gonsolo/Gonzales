"""The camera and film settings of a parsed scene. The scene cache stores them as raw memory: the field order is fixed."""
from std.math import tan
from std.memory.alloc import unsafe_alloc
from gonzales.core.camera import Camera
from gonzales.core.geometry import Resolution, Point2f, Bounds2f, PI
from gonzales.core.sampling import ThinLens, FilmFilter, film_filter_of
from gonzales.core.transform import matrix_multiply, matrix_invert


def make_perspective_matrix(fov_deg: Float32, near: Float32,
                         dst: Pointer[Float32, MutUntrackedOrigin]):
    var half_rad = fov_deg * PI / Float32(360)
    var inv_tan = Float32(1) / tan(half_rad)
    var far = fov_deg
    var t22 = far / (far - near)
    var t23 = -(far * near) / (far - near)
    for i in range(16):
        dst[unsafe_offset=i] = Float32(0)
    dst[unsafe_offset=0]  = inv_tan
    dst[unsafe_offset=5]  = inv_tan
    dst[unsafe_offset=10] = t22
    dst[unsafe_offset=11] = Float32(1)
    dst[unsafe_offset=14] = t23

def make_screen_to_raster(fw: Int32, fh: Int32,
                               smin_x: Float32, smax_x: Float32,
                               smin_y: Float32, smax_y: Float32,
                               dst: Pointer[Float32, MutUntrackedOrigin]):
    var sx = Float32(fw) / (smax_x - smin_x)
    var sy = Float32(fh) / (smin_y - smax_y)
    var tx = -smin_x * sx
    var ty = -smax_y * sy
    for i in range(16):
        dst[unsafe_offset=i] = Float32(0)
    dst[unsafe_offset=0]  = sx
    dst[unsafe_offset=5]  = sy
    dst[unsafe_offset=10] = Float32(1)
    dst[unsafe_offset=15] = Float32(1)
    dst[unsafe_offset=12] = tx
    dst[unsafe_offset=13] = ty


@fieldwise_init
struct CameraMatrices(TrivialRegisterPassable):
    """Owns rasterToCamera and cameraToWorld, 16 floats each, column-major; free() releases them."""
    var _raster_to_camera: Pointer[Float32, MutUntrackedOrigin]
    var _camera_to_world:  Pointer[Float32, MutUntrackedOrigin]

    def view(self) -> Camera:
        """A pinhole view of the matrices."""
        return Camera(self._raster_to_camera, self._camera_to_world)

    def copy_pose(self, other: CameraMatrices):
        for i in range(16):
            self._camera_to_world[unsafe_offset=i] = other._camera_to_world[unsafe_offset=i]

    def set_world_to_camera(self, world_to_camera: Pointer[Float32, MutUntrackedOrigin]):
        _ = matrix_invert(world_to_camera, self._camera_to_world)

    def project(self, fov_degrees: Float32, res: Resolution):
        """Recompute rasterToCamera; the fov spans the shorter image axis."""
        var w = Int32(res.width)
        var h = Int32(res.height)
        var cts = unsafe_alloc[Float32](16)
        make_perspective_matrix(fov_degrees, Float32(0.01), cts)
        var frame = Float32(w) / Float32(h)
        var smin_x: Float32; var smax_x: Float32
        var smin_y: Float32; var smax_y: Float32
        if frame >= Float32(1):
            smin_x = -frame; smax_x = frame; smin_y = Float32(-1); smax_y = Float32(1)
        else:
            smin_x = Float32(-1); smax_x = Float32(1)
            smin_y = -Float32(1)/frame; smax_y = Float32(1)/frame
        var str_mat = unsafe_alloc[Float32](16)
        make_screen_to_raster(w, h, smin_x, smax_x, smin_y, smax_y, str_mat)
        var rts = unsafe_alloc[Float32](16)
        _ = matrix_invert(str_mat, rts)
        var cts_inv = unsafe_alloc[Float32](16)
        _ = matrix_invert(cts, cts_inv)
        matrix_multiply(cts_inv, rts, self._raster_to_camera)
        cts.unsafe_free(); str_mat.unsafe_free(); rts.unsafe_free(); cts_inv.unsafe_free()

    def free(self):
        if Int(self._raster_to_camera) > 4:
            self._raster_to_camera.unsafe_free()
        if Int(self._camera_to_world) > 4:
            self._camera_to_world.unsafe_free()


@fieldwise_init
struct CameraOptics(TrivialRegisterPassable):
    var fov_degrees:    Float32
    var lens_radius:    Float32
    var focal_distance: Float32
    var medium:         Int32

    def thin_lens(self, shutter: SIMD[DType.float32, 2], timed: Bool) -> ThinLens:
        return ThinLens(self.lens_radius, self.focal_distance, shutter, timed, self.medium)

    def set_lens(mut self, radius: Float32, focal_distance: Float32) -> Bool:
        """False if nothing changed."""
        if radius == self.lens_radius and focal_distance == self.focal_distance:
            return False
        self.lens_radius = radius
        self.focal_distance = focal_distance
        return True

    def copy_projection(mut self, other: CameraOptics):
        """Fov and lens of another camera; the medium stays."""
        self.fov_degrees = other.fov_degrees
        self.lens_radius = other.lens_radius
        self.focal_distance = other.focal_distance


@fieldwise_init
struct FilmFrame(TrivialRegisterPassable):
    """The film's size and the fraction of it to write (pbrt's cropwindow)."""
    var _width:   Int32
    var _height:  Int32
    var _crop_x0: Float32
    var _crop_x1: Float32
    var _crop_y0: Float32
    var _crop_y1: Float32

    def resolution(self) -> Resolution:
        return Resolution(self._width, self._height)

    def crop(self) -> Bounds2f:
        return Bounds2f(Point2f(self._crop_x0, self._crop_y0), Point2f(self._crop_x1, self._crop_y1))

    def set_resolution(mut self, res: Resolution):
        self._width = Int32(res.width)
        self._height = Int32(res.height)

    def resolution_for(self, width: Int32, height: Int32) -> Resolution:
        """A requested size, where a side <= 0 follows from the other and the film's aspect."""
        var w = width
        var h = height
        if w <= 0:
            w = Int32(Int(h) * Int(self._width) / max(Int(self._height), 1))
        if h <= 0:
            h = Int32(Int(w) * Int(self._height) / max(Int(self._width), 1))
        return Resolution(w, h)


@fieldwise_init
struct PixelFilter(TrivialRegisterPassable):
    var sigma:     Float32
    var support_x: Float32
    var support_y: Float32
    var norm_x:    Float32
    var norm_y:    Float32
    var weight:    Float32
    var type:      Int32   # 0=gaussian 1=triangle 2=box

    def film_filter(self) -> FilmFilter:
        return film_filter_of(self.type, self.sigma, self.support_x, self.support_y)


struct FilmSensor(TrivialRegisterPassable):
    """pbrt's PixelSensor settings and the output file name (a null-terminated string this struct owns)."""
    var _iso:           Float32
    var _exposure_time: Float32
    var _white_balance: SIMD[DType.float32, 16]   # 3x3 row-major in lanes 0..8
    var _max_component: Float32
    var _filename:      Pointer[UInt8, MutUntrackedOrigin]

    def __init__(out self, iso: Float32, exposure_time: Float32, white_balance: SIMD[DType.float32, 16],
                 max_component: Float32, filename: Pointer[UInt8, MutUntrackedOrigin]):
        self._iso = iso
        self._exposure_time = exposure_time
        self._white_balance = white_balance
        self._max_component = max_component
        self._filename = filename

    def iso(self) -> Float32:
        return self._iso

    def iso_scale(self) -> Float32:
        return self._iso / Float32(100)

    def exposure_time(self) -> Float32:
        return self._exposure_time

    def white_balance(self) -> SIMD[DType.float32, 16]:
        return self._white_balance

    def max_component(self) -> Float32:
        return self._max_component

    def sample_clamp(self) -> Float32:
        """pbrt's per-sample `maxcomponentvalue` in pre-iso radiance (the kernels apply iso later); 0 = off."""
        var scale = self.iso_scale()
        if self._max_component <= Float32(0) or scale <= Float32(0):
            return Float32(0)
        return self._max_component / scale

    def filename(self) -> Pointer[UInt8, MutUntrackedOrigin]:
        return self._filename

    def set_filename(mut self, filename: Pointer[UInt8, MutUntrackedOrigin]):
        self._filename = filename

    def free(mut self):
        if Int(self._filename) > 1:
            self._filename.unsafe_free()
