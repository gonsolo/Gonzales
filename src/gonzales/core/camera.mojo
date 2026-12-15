from std.math import sqrt, abs, tan
from gonzales.core.geometry import Vec3f, Point3f, Ray, Point2f, Vec2f, Point2i, Resolution, dot, cross
from gonzales.core.rng import mix_bits_u64
from gonzales.core.spectrum import SampledWavelengths, sample_wavelengths
from gonzales.core.transform import matrix_invert
from gonzales.core.sampling import ThinLens, sample_disk_concentric, encode_morton2, sobol_index_sample_part, sobol_get_sample_index, sobol_sample_n, sobol_dim_seed, derive_pcg_seeds, filter_sample_2d


@always_inline
def camera_pixel_scale(fov_degrees: Float32, res: Resolution) -> Float32:
    """A pixel's width on the image plane at distance 1; the fov spans the shorter axis."""
    return Float32(2.0) * tan(fov_degrees * Float32(3.14159265 / 360.0)) / Float32(min(res.width, res.height))


@always_inline
def camera_image_to_solid_angle(pixel_scale: Float32, cos_at_camera: Float32) -> Float32:
    var image_plane_dist = Float32(1) / max(pixel_scale, Float32(1e-12))
    var ipcd = image_plane_dist / cos_at_camera
    return (ipcd * ipcd) / cos_at_camera


struct Camera(TrivialRegisterPassable):
    """Non-owning view of the camera: its matrices (16 Float32, column-major) and lens."""
    var _r2c: Pointer[Float32, MutUntrackedOrigin]   # rasterToCamera, projective
    var _c2w: Pointer[Float32, MutUntrackedOrigin]   # cameraToWorld
    var _w2c: Pointer[Float32, MutUntrackedOrigin]   # its inverse, projection only
    var _c2r: Pointer[Float32, MutUntrackedOrigin]   # 3x3 row-major inverse of raster->camera, projection only
    var _lens: ThinLens

    @always_inline
    def __init__(out self, r2c: Pointer[Float32, MutUntrackedOrigin], c2w: Pointer[Float32, MutUntrackedOrigin],
                 lens: ThinLens = ThinLens.pinhole()):
        self._r2c = r2c
        self._c2w = c2w
        self._w2c = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
        self._c2r = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
        self._lens = lens

    @staticmethod
    @always_inline
    def for_projection(c2w: Pointer[Float32, MutUntrackedOrigin], w2c: Pointer[Float32, MutUntrackedOrigin],
                       c2r: Pointer[Float32, MutUntrackedOrigin]) -> Camera:
        """A camera that only projects world points onto the film: it casts no rays."""
        return Camera(Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), c2w).with_inverses(w2c, c2r)

    @always_inline
    def with_inverses(self, w2c: Pointer[Float32, MutUntrackedOrigin], c2r: Pointer[Float32, MutUntrackedOrigin]) -> Camera:
        var out = self
        out._w2c = w2c
        out._c2r = c2r
        return out

    @always_inline
    def with_lens(self, lens: ThinLens) -> Camera:
        var out = self
        out._lens = lens
        return out

    @always_inline
    def lens(self) -> ThinLens:
        return self._lens

    def raster_data(self) -> Pointer[Float32, MutUntrackedOrigin]:
        """For uploads only."""
        return self._r2c

    def pose_data(self) -> Pointer[Float32, MutUntrackedOrigin]:
        """For uploads only."""
        return self._c2w

    def write_inverses(self, w2c: Pointer[Float32, MutUntrackedOrigin], c2r: Pointer[Float32, MutUntrackedOrigin]):
        """The 16 and 9 floats that with_inverses views."""
        _ = matrix_invert(self._c2w, w2c)
        var r2c = self._r2c
        var a0 = r2c[unsafe_offset=0]; var a1 = r2c[unsafe_offset=4]; var a2 = r2c[unsafe_offset=12]
        var b0 = r2c[unsafe_offset=1]; var b1 = r2c[unsafe_offset=5]; var b2 = r2c[unsafe_offset=13]
        var g0 = r2c[unsafe_offset=2]; var g1 = r2c[unsafe_offset=6]; var g2 = r2c[unsafe_offset=14]
        var d0 = b1*g2 - b2*g1
        var d1 = b0*g2 - b2*g0
        var d2 = b0*g1 - b1*g0
        var det = a0*d0 - a1*d1 + a2*d2
        var idet = Float32(1) / det if abs(det) > Float32(1e-20) else Float32(0)
        c2r[unsafe_offset=0] =  d0*idet; c2r[unsafe_offset=1] = -(a1*g2 - a2*g1)*idet; c2r[unsafe_offset=2] =  (a1*b2 - a2*b1)*idet
        c2r[unsafe_offset=3] = -d1*idet; c2r[unsafe_offset=4] =  (a0*g2 - a2*g0)*idet; c2r[unsafe_offset=5] = -(a0*b2 - a2*b0)*idet
        c2r[unsafe_offset=6] =  d2*idet; c2r[unsafe_offset=7] = -(a0*g1 - a1*g0)*idet; c2r[unsafe_offset=8] =  (a0*b1 - a1*b0)*idet

    # ── Pose ────────────────────────────────────────────────────────────────

    @always_inline
    def position(self) -> Point3f:
        return Point3f(self._c2w[unsafe_offset=12], self._c2w[unsafe_offset=13], self._c2w[unsafe_offset=14])

    @always_inline
    def right(self) -> Vec3f:
        return Vec3f(self._c2w[unsafe_offset=0], self._c2w[unsafe_offset=1], self._c2w[unsafe_offset=2])

    @always_inline
    def up(self) -> Vec3f:
        return Vec3f(self._c2w[unsafe_offset=4], self._c2w[unsafe_offset=5], self._c2w[unsafe_offset=6])

    @always_inline
    def forward(self) -> Vec3f:
        return Vec3f(self._c2w[unsafe_offset=8], self._c2w[unsafe_offset=9], self._c2w[unsafe_offset=10])

    def set_pose(self, right: Vec3f, up: Vec3f, forward: Vec3f, position: Point3f):
        var c2w = self._c2w
        c2w[unsafe_offset=0] = right.x;     c2w[unsafe_offset=1] = right.y;     c2w[unsafe_offset=2] = right.z;     c2w[unsafe_offset=3] = Float32(0)
        c2w[unsafe_offset=4] = up.x;        c2w[unsafe_offset=5] = up.y;        c2w[unsafe_offset=6] = up.z;        c2w[unsafe_offset=7] = Float32(0)
        c2w[unsafe_offset=8] = forward.x;   c2w[unsafe_offset=9] = forward.y;   c2w[unsafe_offset=10] = forward.z;  c2w[unsafe_offset=11] = Float32(0)
        c2w[unsafe_offset=12] = position.x; c2w[unsafe_offset=13] = position.y; c2w[unsafe_offset=14] = position.z; c2w[unsafe_offset=15] = Float32(1)

    def move_right(self, step: Float32):
        var c2w = self._c2w
        for k in range(3):
            c2w[unsafe_offset=12 + k] = c2w[unsafe_offset=12 + k] + c2w[unsafe_offset=k] * step

    # ── Film to world ───────────────────────────────────────────────────────

    @always_inline
    def raster_to_camera(self, x: Float32, y: Float32) -> Vec3f:
        """The camera-space point of a film position, not normalized."""
        var r2c = self._r2c
        var cx = r2c[unsafe_offset=0]*x + r2c[unsafe_offset=4]*y + r2c[unsafe_offset=12]
        var cy = r2c[unsafe_offset=1]*x + r2c[unsafe_offset=5]*y + r2c[unsafe_offset=13]
        var cz = r2c[unsafe_offset=2]*x + r2c[unsafe_offset=6]*y + r2c[unsafe_offset=14]
        var cw = r2c[unsafe_offset=3]*x + r2c[unsafe_offset=7]*y + r2c[unsafe_offset=15]
        if cw != Float32(0.0) and cw != Float32(1.0):
            cx /= cw; cy /= cw; cz /= cw
        return Vec3f(cx, cy, cz)

    @always_inline
    def lens_sample(self, u: Point2f) -> Vec2f:
        """A camera-space point on the aperture."""
        var d = sample_disk_concentric(u)
        return Vec2f(self._lens.radius * d.x, self._lens.radius * d.y)

    @always_inline
    def lens_point(self, lx: Float32, ly: Float32) -> Point3f:
        var c2w = self._c2w
        return Point3f(c2w[unsafe_offset=0]*lx + c2w[unsafe_offset=4]*ly + c2w[unsafe_offset=12],
                       c2w[unsafe_offset=1]*lx + c2w[unsafe_offset=5]*ly + c2w[unsafe_offset=13],
                       c2w[unsafe_offset=2]*lx + c2w[unsafe_offset=6]*ly + c2w[unsafe_offset=14])

    @always_inline
    def _rotate(self, cx: Float32, cy: Float32, cz: Float32) -> Vec3f:
        var c2w = self._c2w
        return Vec3f(c2w[unsafe_offset=0]*cx + c2w[unsafe_offset=4]*cy + c2w[unsafe_offset=8]*cz,
                     c2w[unsafe_offset=1]*cx + c2w[unsafe_offset=5]*cy + c2w[unsafe_offset=9]*cz,
                     c2w[unsafe_offset=2]*cx + c2w[unsafe_offset=6]*cy + c2w[unsafe_offset=10]*cz)

    @always_inline
    def ray(self, film: Point2f, u_lens: Point2f = Point2f(0.5)) -> Ray:
        """The world ray of the start camera through a film position and a lens sample."""
        var p = self.raster_to_camera(film.x, film.y)
        var cx = p.x; var cy = p.y; var cz = p.z
        var camLen = sqrt(cx*cx + cy*cy + cz*cz)
        if camLen > Float32(0.0):
            cx /= camLen; cy /= camLen; cz /= camLen
        var lx = Float32(0); var ly = Float32(0)
        if self._lens.radius > Float32(0) and cz > Float32(0):
            var d = self.lens_sample(u_lens)
            lx = d.x; ly = d.y
            var ft = self._lens.focal_distance / cz
            cx = cx * ft - lx; cy = cy * ft - ly; cz = cz * ft
            var fl = sqrt(cx*cx + cy*cy + cz*cz)
            cx /= fl; cy /= fl; cz /= fl

        var dir = self._rotate(cx, cy, cz)
        var dx = dir.x; var dy = dir.y; var dz = dir.z
        var dirLen = sqrt(dx*dx + dy*dy + dz*dz)
        if dirLen > Float32(0.0):
            dx /= dirLen; dy /= dirLen; dz /= dirLen
        return Ray(self.lens_point(lx, ly), Vec3f(dx, dy, dz))

    @always_inline
    def center_ray(self, film: Point2f) -> Ray:
        """The pinhole ray of the G-buffer passes: like ray() but from the position itself, normalized by Vec3f."""
        var p = self.raster_to_camera(film.x, film.y)
        var cx = p.x; var cy = p.y; var cz = p.z
        var cl = sqrt(cx*cx + cy*cy + cz*cz)
        if cl > Float32(0): cx /= cl; cy /= cl; cz /= cl
        var dir = self._rotate(cx, cy, cz)
        var dl = dir.length()
        if dl > Float32(0): dir = dir / dl
        return Ray(self.position(), dir)

    # ── World to film ───────────────────────────────────────────────────────

    @always_inline
    def pdf_w(self, dir: Vec3f, pixel_scale: Float32) -> Float32:
        """Solid-angle density of a camera ray's direction, per pixel."""
        var c = abs(
            dir.x * self._c2w[unsafe_offset=8] + dir.y * self._c2w[unsafe_offset=9] + dir.z * self._c2w[unsafe_offset=10])
        return Float32(1) / max(pixel_scale * pixel_scale * c * c * c, Float32(1e-12))

    @always_inline
    def project(
        self, p_world: Vec3f, res: Resolution,
        lx: Float32 = Float32(0), ly: Float32 = Float32(0),   # a point on a thin lens (camera space)
    ) -> Tuple[Bool, Float32, Float32, Float32]:
        """Project a world point onto the film: (ok, filmX, filmY, cosine to the forward axis). Needs the inverses."""
        var w2c = self._w2c
        var c2r = self._c2r
        var focal_distance = self._lens.focal_distance if self._lens.radius > Float32(0) else Float32(0)
        # world -> camera
        var px = p_world[0]; var py = p_world[1]; var pz = p_world[2]
        var cx = w2c[unsafe_offset=0]*px + w2c[unsafe_offset=4]*py + w2c[unsafe_offset=8]*pz  + w2c[unsafe_offset=12]
        var cy = w2c[unsafe_offset=1]*px + w2c[unsafe_offset=5]*py + w2c[unsafe_offset=9]*pz  + w2c[unsafe_offset=13]
        var cz = w2c[unsafe_offset=2]*px + w2c[unsafe_offset=6]*py + w2c[unsafe_offset=10]*pz + w2c[unsafe_offset=14]
        cx -= lx; cy -= ly
        if cz <= Float32(1e-6):
            return (False, Float32(0), Float32(0), Float32(0))   # behind the lens
        var clen = sqrt(cx*cx + cy*cy + cz*cz)
        if clen <= Float32(1e-12):
            return (False, Float32(0), Float32(0), Float32(0))
        var cos_theta = cz / clen                                # forward axis is +z
        if focal_distance > Float32(0):
            # Through the lens point to the focus plane; the pinhole projects that point to the same film position.
            var ft = focal_distance / cz
            cx = lx + cx * ft; cy = ly + cy * ft; cz = focal_distance
        # camera-space direction -> (filmX, filmY): q = C2R . c, then divide
        var q0 = c2r[unsafe_offset=0]*cx + c2r[unsafe_offset=1]*cy + c2r[unsafe_offset=2]*cz
        var q1 = c2r[unsafe_offset=3]*cx + c2r[unsafe_offset=4]*cy + c2r[unsafe_offset=5]*cz
        var q2 = c2r[unsafe_offset=6]*cx + c2r[unsafe_offset=7]*cy + c2r[unsafe_offset=8]*cz
        if abs(q2) <= Float32(1e-12):
            return (False, Float32(0), Float32(0), Float32(0))
        var fx = q0 / q2
        var fy = q1 / q2
        if fx < Float32(0) or fy < Float32(0) or fx >= Float32(res.width) or fy >= Float32(res.height):
            return (False, Float32(0), Float32(0), Float32(0))
        return (True, fx, fy, cos_theta)

    @always_inline
    def reproject(self, world: Vec3f) -> Tuple[Bool, Float32, Float32, Float32]:
        """The temporal filter's projection, without stored inverses (inverts the 3x3 of c2w): (ok, pixel x, pixel y, distance);
        pixel centres are at integers."""
        var c2w = self._c2w
        var r2c = self._r2c
        var wx = world.x - c2w[unsafe_offset=12]
        var wy = world.y - c2w[unsafe_offset=13]
        var wz = world.z - c2w[unsafe_offset=14]
        var dist = sqrt(wx*wx + wy*wy + wz*wz)
        var w = Vec3f(wx, wy, wz)
        var a = Vec3f(c2w[unsafe_offset=0], c2w[unsafe_offset=1], c2w[unsafe_offset=2])
        var b = Vec3f(c2w[unsafe_offset=4], c2w[unsafe_offset=5], c2w[unsafe_offset=6])
        var c = Vec3f(c2w[unsafe_offset=8], c2w[unsafe_offset=9], c2w[unsafe_offset=10])
        var idet = Float32(1) / dot(a, cross(b, c))   # inverse of the 3x3 part, also with scale or shear
        var P = Vec3f(dot(cross(b, c), w) * idet, dot(cross(c, a), w) * idet, dot(cross(a, b), w) * idet)
        if P.z <= Float32(0):
            return (False, Float32(0), Float32(0), dist)
        # Raster -> camera is linear in (x, y, 1) up to a positive scale; invert it for P.
        var c0 = Vec3f(r2c[unsafe_offset=0], r2c[unsafe_offset=1], r2c[unsafe_offset=2])
        var c1 = Vec3f(r2c[unsafe_offset=4], r2c[unsafe_offset=5], r2c[unsafe_offset=6])
        var c2 = Vec3f(r2c[unsafe_offset=12], r2c[unsafe_offset=13], r2c[unsafe_offset=14])
        var det = dot(c0, cross(c1, c2))
        var u2 = dot(c0, cross(c1, P)) / det
        if abs(u2) < Float32(1e-20):
            return (False, Float32(0), Float32(0), dist)
        var rx = dot(P, cross(c1, c2)) / det / u2 - Float32(0.5)
        var ry = dot(c0, cross(P, c2)) / det / u2 - Float32(0.5)
        return (True, rx, ry, dist)


# ── Primary rays of the path tracer ─────────────────────────────────────────
# Shared by the CPU tile renderer and the two GPU gen_primary_rays kernels.
def gen_primary_ray_state(
    pixel: Point2i, si: Int32,
    log2spp: Int, n_base4: Int,
    rng_seed: UInt64,   # the one render seed: PCG and the Sobol scramble both come from it
    sobol_matrices: Pointer[UInt32, MutUntrackedOrigin],
    camera: Camera,
    filter_norm_x: Float32, filter_sigma: Float32, filter_support_x: Float32,
    filter_norm_y: Float32, filter_support_y: Float32,
    filter_type: Int32 = Int32(0),
    filter_lut: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    sobol_pixel_part: Int64 = Int64(-1),   # sobol_index_pixel_part for this pixel, when the caller loops samples; -1 = compute
) -> Tuple[Ray, UInt64, UInt64, UInt64, SampledWavelengths, UInt32]:
    """Shared Sobol + filter + camera-transform primary ray generator.
    Returns (ray, pcg_state, pcg_inc, sobol_idx, wavelengths, sobol_seed).
    """
    var morton_base = encode_morton2(UInt32(pixel.x), UInt32(pixel.y)) << UInt64(log2spp)
    var morton_idx  = morton_base | UInt64(si)
    var sobol_idx: UInt64
    if sobol_pixel_part >= 0 and Int(si) < (1 << log2spp):
        sobol_idx = UInt64(sobol_pixel_part) | sobol_index_sample_part(morton_idx, 0, log2spp, n_base4)
    else:
        sobol_idx = sobol_get_sample_index(morton_idx, 0, log2spp, n_base4)
    var (pcg_state, pcg_inc) = derive_pcg_seeds(pixel, si, rng_seed)
    # Dimensions 0 and 1 place the sample on the film, dimension 2 picks the hero wavelength (scrambled like the
    # per-bounce dimensions, sobol_dim_seed); dimension 3 is only there to make the width a power of two.
    var seed_dim0 = mix_bits_u64(rng_seed * 2)
    var seed_dim1 = mix_bits_u64(rng_seed * 2 + 1)
    var sobol_seed = mix_bits_u64((UInt64(seed_dim0) << 32) | UInt64(seed_dim1))
    var u3 = sobol_sample_n[4](Int(sobol_idx), 0, SIMD[DType.uint32, 4](seed_dim0, seed_dim1, sobol_dim_seed(sobol_seed, 2), UInt32(0)), sobol_matrices)
    # filter_norm_x/_y are no longer read: they normalised the old truncated
    # Gaussian, and filter_sample_2d computes pbrt's kernel from sigma and the
    # radii directly. Left in the signature so the GPU kernels that forward
    # them keep their argument layout.
    var delta = filter_sample_2d(Point2f(u3[0], u3[1]), filter_type, filter_sigma,
                                            filter_support_x, filter_support_y, filter_lut)
    var center = pixel.center()
    var filmX = center.x + delta.x
    var filmY = center.y + delta.y

    var ul = SIMD[DType.float32, 2](Float32(0.5))
    if camera.lens().radius > Float32(0):
        ul = sobol_sample_n[2](Int(sobol_idx), 3, SIMD[DType.uint32, 2](sobol_dim_seed(sobol_seed, 3), sobol_dim_seed(sobol_seed, 4)), sobol_matrices)
    var ray = camera.ray(Point2f(filmX, filmY), Point2f(ul[0], ul[1]))

    # Hero-wavelength sample — its own Sobol dimension (2), reserved once per
    # path at primary-ray generation (never resampled per bounce, so hero-
    # wavelength coherence holds across the whole path).
    var u_wave = u3[2]
    var wavelengths = sample_wavelengths(u_wave)

    return (ray, pcg_state, pcg_inc, sobol_idx, wavelengths, sobol_seed)
