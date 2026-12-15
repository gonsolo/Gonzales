# Unit test for `Camera.project` -- the world->film
# projection the t=1 light-tracing strategy needs.
#
# Why this deserves its own test: it is the exact inverse of the camera
# transform in camera.mojo's `Camera.ray`, and nothing else in
# the renderer inverts that transform, so a sign or transpose error here
# would be invisible until it showed up as misplaced light-traced splats --
# a failure mode that looks like noise rather than like a bug. Round-tripping
# through the forward transform pins it exactly.
from std.math import sqrt, abs, max
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, TestSuite
from gonzales.core.geometry import Vec3f, Point2f, Resolution
from gonzales.core.camera import Camera, camera_pixel_scale
from gonzales.core.sampling import ThinLens

comptime FW: Int32 = 64
comptime FH: Int32 = 48

def _make_camera(distorted: Bool = False) -> Camera:
    """A simple pinhole with its inverses: film spans [-1,1] x [-0.75,0.75] at
    z=1, camera at the origin looking down +z, so cameraToWorld is the identity."""
    var r2c = unsafe_alloc[Float32](16)
    for k in range(16): r2c[unsafe_offset=k] = Float32(0)
    # column-major, matching Camera.raster_to_camera's indexing:
    # cx = r2c[0]*fx + r2c[4]*fy + r2c[12]
    r2c[unsafe_offset=0]  = Float32(2.0) / Float32(FW)        # fx -> x
    r2c[unsafe_offset=12] = Float32(-1.0)
    r2c[unsafe_offset=5]  = Float32(-1.5) / Float32(FH)       # fy -> y (film y is flipped)
    r2c[unsafe_offset=13] = Float32(0.75)
    r2c[unsafe_offset=14] = Float32(1.0)                      # z = 1 plane
    r2c[unsafe_offset=15] = Float32(1.0)

    var c2w = unsafe_alloc[Float32](16)
    for k in range(16): c2w[unsafe_offset=k] = Float32(0)
    c2w[unsafe_offset=0] = Float32(1); c2w[unsafe_offset=5] = Float32(1); c2w[unsafe_offset=10] = Float32(1); c2w[unsafe_offset=15] = Float32(1)
    if distorted:   # scale, shear and an offset: not a rigid transform
        c2w[unsafe_offset=0] = Float32(2); c2w[unsafe_offset=4] = Float32(0.5); c2w[unsafe_offset=10] = Float32(1.5)
        c2w[unsafe_offset=12] = Float32(1); c2w[unsafe_offset=13] = Float32(2); c2w[unsafe_offset=14] = Float32(3)
    var w2c = unsafe_alloc[Float32](16)
    var c2r = unsafe_alloc[Float32](9)
    var camera = Camera(r2c, c2w)
    camera.write_inverses(w2c, c2r)
    return camera.with_inverses(w2c, c2r)

def test_world_to_raster_round_trips_the_camera_transform() raises:
    var camera = _make_camera()
    var res = Resolution(FW, FH)
    var worst = Float32(0)
    for ty in range(0, Int(FH), 5):
        for tx in range(0, Int(FW), 5):
            var fx0 = Float32(tx) + Float32(0.5)
            var fy0 = Float32(ty) + Float32(0.5)
            var c = camera.raster_to_camera(fx0, fy0)
            # a world point partway along that ray (c2w is the identity here)
            var t = Float32(7.0) / sqrt(c.x*c.x + c.y*c.y + c.z*c.z)
            var pr = camera.project(Vec3f(c.x*t, c.y*t, c.z*t), res)
            assert_true(pr[0])
            var e = max(abs(pr[1] - fx0), abs(pr[2] - fy0))
            if e > worst: worst = e
    assert_true(worst < Float32(1e-3))

def test_thin_lens_rays_project_back_to_their_film_position() raises:
    var lens = ThinLens(Float32(0.3), Float32(5))
    var camera = _make_camera().with_lens(lens)
    var res = Resolution(FW, FH)
    var worst = Float32(0)
    for ty in range(0, Int(FH), 7):
        for tx in range(0, Int(FW), 7):
            var fx0 = Float32(tx) + Float32(0.5)
            var fy0 = Float32(ty) + Float32(0.5)
            for k in range(4):
                var ray = camera.ray(Point2f(fx0, fy0), Point2f(Float32(0.1 + 0.25 * Float64(k)), Float32(0.9 - 0.2 * Float64(k))))
                var o = ray.origin; var d = ray.direction
                var t = Float32(2 + 3 * k)
                var p = Vec3f(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t)
                var pr = camera.project(p, res, o.x, o.y)
                assert_true(pr[0])
                worst = max(worst, max(abs(pr[1] - fx0), abs(pr[2] - fy0)))
    assert_true(worst < Float32(1e-3))

def test_reproject_inverts_a_scaled_and_sheared_camera() raises:
    var camera = _make_camera(distorted=True)
    var c2w = camera._c2w
    var worst = Float32(0)
    for ty in range(0, Int(FH), 5):
        for tx in range(0, Int(FW), 5):
            var c = camera.raster_to_camera(Float32(tx) + Float32(0.5), Float32(ty) + Float32(0.5))
            var w = Vec3f(c2w[unsafe_offset=0]*c.x + c2w[unsafe_offset=4]*c.y + c2w[unsafe_offset=8]*c.z + c2w[unsafe_offset=12],
                          c2w[unsafe_offset=1]*c.x + c2w[unsafe_offset=5]*c.y + c2w[unsafe_offset=9]*c.z + c2w[unsafe_offset=13],
                          c2w[unsafe_offset=2]*c.x + c2w[unsafe_offset=6]*c.y + c2w[unsafe_offset=10]*c.z + c2w[unsafe_offset=14])
            var r = camera.reproject(w)
            assert_true(r[0])
            worst = max(worst, max(abs(r[1] - Float32(tx)), abs(r[2] - Float32(ty))))
    assert_true(worst < Float32(1e-2))

def test_world_to_raster_rejects_points_behind_the_camera() raises:
    var camera = _make_camera()
    var res = Resolution(FW, FH)
    var behind = camera.project(Vec3f(Float32(0), Float32(0), Float32(-5)), res)
    assert_true(not behind[0])
    var off = camera.project(Vec3f(Float32(50), Float32(0), Float32(1)), res)
    assert_true(not off[0])

def test_pixel_scale_spans_the_shorter_axis() raises:
    var landscape = camera_pixel_scale(Float32(40), Resolution(256, 128))
    var portrait = camera_pixel_scale(Float32(40), Resolution(128, 256))
    assert_true(landscape == portrait)

def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
