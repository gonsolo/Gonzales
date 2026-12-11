"""Lights, split out of geometry.mojo (the per-cluster module split; see
project_geometry_module_split memory). AreaLight, DistantLight/
PointLight/InfiniteLight and LightSampler were three physically
separate ranges in geometry.mojo (the last two sitting inside what had grown
into the media section, not their own) -- each depends only on the core
(Point3f/Vec3f/RGB/_is_real_ptr), confirmed by scanning each block with
comments and docstrings stripped before moving it."""
from std.memory.alloc import unsafe_alloc
from std.math import max, min, sqrt
from gonzales.scene.shapes.motion import MotionTable
from gonzales.core.geometry import Point3f, Vec3f, RGB, _is_real_ptr
from gonzales.scene.appearance.portal_light import portal_passes
from gonzales.scene.appearance.light_tree import (light_tree_present, light_tree_sample, light_tree_pmf, light_tree_emitter,
                                                   light_tree_light)

# ── Lights ────────────────────────────────────────────────────────────────────
# See: docs/06_lights_and_materials.md

struct AreaLight(TrivialRegisterPassable):
    """A sampleable area light. kind==0: a triangle mesh (meshIdx indexes
    TriangleMesh, n_tris triangles, total_area = mesh surface area).
    kind==1: a native curve (meshIdx reused as the curve's index into the
    scene's Curve array; n_tris unused; total_area = the curve's tube
    lateral surface area, see curve_light_tube_area). A mesh light's triangle
    is picked area-weighted (area_light_pick_triangle); a curve light's piece
    is still picked uniformly -- see sample_area_light_uniform (sppm.mojo)."""
    var meshIdx: Int32
    var n_tris: Int32       # number of triangles in this light mesh (kind==0 only)
    var emission: RGB
    var total_area: Float32 # total surface area of this light mesh or curve tube
    var kind: Int8          # 0 = mesh triangle light, 1 = curve light
    var _pad0: Int8
    var _pad1: Int8
    var _pad2: Int8
    # Cumulative triangle areas / total_area, n_tris entries ending at 1:
    # area_light_pick_triangle draws a triangle in PROPORTION TO ITS AREA, so
    # a uniform point on it has density exactly 1 / total_area -- the density
    # every consumer (PT NEE, VCM light paths and MIS, SPPM photons) divides
    # by. Dangling (curves, hand-built fixtures) falls back to a uniform pick,
    # which is only right when the triangles are equal.
    var tri_cdf: Pointer[Float32, MutUntrackedOrigin]

    def __init__(out self, meshIdx: Int32, n_tris: Int32, emission: RGB, total_area: Float32,
                 kind: Int8, _pad0: Int8, _pad1: Int8, _pad2: Int8,
                 tri_cdf: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()):
        self.meshIdx = meshIdx
        self.n_tris = n_tris
        self.emission = emission
        self.total_area = total_area
        self.kind = kind
        self._pad0 = _pad0
        self._pad1 = _pad1
        self._pad2 = _pad2
        self.tri_cdf = tri_cdf


@always_inline
def area_light_pick_triangle(al: AreaLight, u: Float32) -> Int:
    """Triangle index of mesh light `al` for a uniform u in [0,1), picked in
    proportion to triangle area (binary search of al.tri_cdf).

    Picking uniformly BY INDEX instead -- as every call site did until
    2026-09-24 -- gives a point on triangle t the density 1/(n_tris * A_t),
    while every weight and flux assumed 1/total_area: small triangles
    over-emitted per unit area. On barcelona-pavilion-night's candle flame
    (1984 triangles, areas spread 9x) the light-side VCM strategies then
    disagreed with the camera side in expectation, which is what made MIS
    weight changes move the mean at the lanterns."""
    var n = Int(max(Int(al.n_tris), 1))
    if not _is_real_ptr(al.tri_cdf):
        return min(Int(u * Float32(n)), n - 1)
    var lo = 0
    var hi = n - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if al.tri_cdf[unsafe_offset=mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


@fieldwise_init
struct DistantLight(TrivialRegisterPassable):
    """A directional (infinite-distance) light.
    `direction` points FROM the light TOWARD the scene (world space).
    """
    var direction: Vec3f
    var _pad: Float32
    var emission: RGB
    var _pad2: Float32

@fieldwise_init
struct PointLight(TrivialRegisterPassable):
    """A point light at a world-space position; a spot light when cos_end > -1.5 (pbrt SpotLight)."""
    var position: Point3f
    var cos_start: Float32   # cosine where the falloff begins
    var intensity: RGB
    var cos_end: Float32     # cosine of the cone angle; -2 = isotropic
    var axis: Vec3f
    var _pad: Float32

    @always_inline
    def falloff(self, w: Vec3f) -> Float32:
        """Fraction of the intensity emitted towards unit direction w."""
        if self.cos_end < Float32(-1.5):
            return Float32(1)
        var c = w.x * self.axis.x + w.y * self.axis.y + w.z * self.axis.z
        if c >= self.cos_start:
            return Float32(1)
        if c <= self.cos_end:
            return Float32(0)
        var t = (c - self.cos_end) / (self.cos_start - self.cos_end)
        return t * t * (Float32(3) - Float32(2) * t)

    @always_inline
    def solid_angle(self) -> Float32:
        """Integral of the falloff over all directions."""
        if self.cos_end < Float32(-1.5):
            return Float32(12.566370614359172)
        return Float32(6.283185307179586) * ((Float32(1) - self.cos_start) + Float32(0.5) * (self.cos_start - self.cos_end))

@fieldwise_init
struct InfiniteLight(TrivialRegisterPassable):
    """An environment map (lat-long HDRI), importance-sampled via 2D CDF.
    See: docs/06_lights_and_materials.md — Infinite Area Lights.
    """
    var scale: RGB
    var tex_idx: Int32   # -1 = solid colour, >= 0 = texture
    var cdf_w: Int32     # env-map pixel width (also CDF width; 0 = no texture)
    var cdf_h: Int32     # env-map pixel height
    var cdf_ptr: Pointer[Float32, MutUntrackedOrigin]   # flat 2D CDF (marginal + conditional)
    var pixels_ptr: Pointer[Float32, MutUntrackedOrigin] # raw HDR pixels, 3 floats/pixel (CPU only)
    var world_to_light: Pointer[Float32, MutUntrackedOrigin]  # 16-float col-major inverse of light CTM
    # pbrt-v4 portal (`LightSource "infinite" "point3 portal" [...]`): restricts
    # this light to the solid angle actually visible through a world-space
    # quadrilateral (p0,p1,p2,p3, wound in order) instead of the whole sphere --
    # see portal_light.mojo. has_portal==0 (the common case) is the ordinary,
    # unrestricted environment light this struct always was.
    var has_portal: Int32
    var portal_p0: Point3f
    var portal_p1: Point3f
    var portal_p2: Point3f
    var portal_p3: Point3f
    # 1: pixels_ptr holds Float16 triples (the GPU copy of a big map); the host keeps Float32.
    var pixels_half: Int32

    @always_inline
    def portal_admits(self, origin: Point3f, dir: Vec3f) -> Bool:
        """pbrt's portal Le: seen only by rays through the portal quad along pbrt's portalFrame.z = p03 x p01."""
        if self.has_portal == Int32(0):
            return True
        return portal_passes(origin, dir, self.portal_p0, self.portal_p1, self.portal_p3, True)

    @always_inline
    def portal_emits(self, origin: Point3f, emit_dir: Vec3f) -> Bool:
        """portal_admits for light leaving the light: a ray from outside, along emit_dir, into the scene."""
        if self.has_portal == Int32(0):
            return True
        return portal_passes(origin, emit_dir, self.portal_p0, self.portal_p1, self.portal_p3, False)

# Flat 2D sampling table of an equal-area environment map: (ih+1) marginal entries, then ih rows of (iw+1) conditional entries.
def env_build_cdf(pixels: Pointer[Float32, MutUntrackedOrigin], iw: Int, ih: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    var cdf_size = (ih + 1) + ih * (iw + 1)
    var cdf_buf = unsafe_alloc[Float32](cdf_size)
    var row_sums = unsafe_alloc[Float32](ih)
    for ry in range(ih):
        var row_sum = Float32(0.0)
        for rx in range(iw):
            var r2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 0]
            var g2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 1]
            var b2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 2]
            var lum = Float32(0.2126) * r2 + Float32(0.7152) * g2 + Float32(0.0722) * b2
            row_sum += lum
        row_sums[unsafe_offset=ry] = row_sum
    cdf_buf[unsafe_offset=0] = Float32(0.0)
    for ry in range(ih):
        cdf_buf[unsafe_offset=ry + 1] = cdf_buf[unsafe_offset=ry] + row_sums[unsafe_offset=ry]
    var total = cdf_buf[unsafe_offset=ih]
    if total > Float32(0.0):
        var inv_total = Float32(1.0) / total
        for ry in range(ih + 1):
            cdf_buf[unsafe_offset=ry] *= inv_total
    for ry in range(ih):
        var base = (ih + 1) + ry * (iw + 1)
        cdf_buf[unsafe_offset=base] = Float32(0.0)
        for rx in range(iw):
            var r2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 0]
            var g2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 1]
            var b2 = pixels[unsafe_offset=(ry * iw + rx) * 3 + 2]
            var lum = Float32(0.2126) * r2 + Float32(0.7152) * g2 + Float32(0.0722) * b2
            cdf_buf[unsafe_offset=base + rx + 1] = cdf_buf[unsafe_offset=base + rx] + lum
        var row_total = cdf_buf[unsafe_offset=base + iw]
        if row_total > Float32(0.0):
            var inv_rt = Float32(1.0) / row_total
            for rx in range(iw + 1):
                cdf_buf[unsafe_offset=base + rx] *= inv_rt
    row_sums.unsafe_free()
    return cdf_buf


# 2x2 box average of an RGB map (odd edges dropped).
def env_downsample(pixels: Pointer[Float32, MutUntrackedOrigin], iw: Int, ih: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    var ow = iw // 2
    var oh = ih // 2
    var out = unsafe_alloc[Float32](ow * oh * 3)
    for y in range(oh):
        for x in range(ow):
            for c in range(3):
                var t = pixels[unsafe_offset=((2 * y) * iw + 2 * x) * 3 + c] + pixels[unsafe_offset=((2 * y) * iw + 2 * x + 1) * 3 + c]
                t += pixels[unsafe_offset=((2 * y + 1) * iw + 2 * x) * 3 + c] + pixels[unsafe_offset=((2 * y + 1) * iw + 2 * x + 1) * 3 + c]
                out[unsafe_offset=(y * ow + x) * 3 + c] = t * Float32(0.25)
    return out


@always_inline
def il_rgb(il: InfiniteLight, texel: Int) -> RGB:
    if il.pixels_half != Int32(0):
        var h = il.pixels_ptr.unsafe_bitcast[Float16]()
        return RGB(Float32(h[unsafe_offset=texel * 3]), Float32(h[unsafe_offset=texel * 3 + 1]), Float32(h[unsafe_offset=texel * 3 + 2]))
    return RGB(il.pixels_ptr[unsafe_offset=texel * 3], il.pixels_ptr[unsafe_offset=texel * 3 + 1], il.pixels_ptr[unsafe_offset=texel * 3 + 2])


@fieldwise_init
struct LightSampler(TrivialRegisterPassable):
    """Area-light picker: the power CDF (cdf[0]=0, cdf[n]=1, pdf[i] = cdf[i+1] - cdf[i], mixed with uniform) and pbrt's
    light tree over every emissive triangle and curve light (light_tree.mojo), header only when off. Built at parse
    time; on GPU both pointers are patched to device memory."""
    var cdf: Pointer[Float32, MutUntrackedOrigin]
    var n: Int32
    var tree: Pointer[UInt32, MutUntrackedOrigin]


@fieldwise_init
struct LightPick(TrivialRegisterPassable):
    """An area light, its triangle (-1: the point sampler picks one by area) and the probability of that pick."""
    var light: Int
    var tri: Int
    var pmf: Float32


def light_pick(ls: LightSampler, p: Vec3f, n: Vec3f, u: Float32) -> LightPick:
    """pbrt's light tree at (p, n), the power pick without one; light -1 when nothing can light p."""
    if light_tree_present(ls.tree):
        var (e, pmf) = light_tree_sample(ls.tree, p, n, u)
        if e < 0:
            return LightPick(-1, -1, Float32(0))
        var (l, tri) = light_tree_light(ls.tree, e)
        return LightPick(l, tri, pmf)
    var (l, pdf) = light_sampler_sample(ls, u)
    return LightPick(l, -1, pdf)


def light_pdf_area(ls: LightSampler, al: AreaLight, light: Int, tri: Int, tri_area: Float32, p: Vec3f, n: Vec3f) -> Float32:
    """The area density light_pick at (p, n) and the point sampler give a point on triangle tri of this light."""
    if light_tree_present(ls.tree):
        var pmf = light_tree_pmf(ls.tree, light_tree_emitter(ls.tree, light, tri if al.kind == Int8(0) else 0), p, n)
        return pmf / max(tri_area if al.kind == Int8(0) else al.total_area, Float32(1e-30))
    return light_sampler_pdf(ls, Int32(light)) / max(al.total_area, Float32(1e-30))


@always_inline
def light_sampler_sample(ls: LightSampler, u: Float32) -> Tuple[Int, Float32]:
    """Binary-search the CDF. Returns (light_index, selection_pdf)."""
    var lo = 0
    var hi = Int(ls.n) - 1
    while lo < hi:
        var mid = (lo + hi) >> 1
        if ls.cdf[unsafe_offset=mid + 1] <= u:
            lo = mid + 1
        else:
            hi = mid
    var pdf = ls.cdf[unsafe_offset=lo + 1] - ls.cdf[unsafe_offset=lo]
    return (lo, max(pdf, Float32(1e-6)))

@always_inline
def light_sampler_pdf(ls: LightSampler, light_idx: Int32) -> Float32:
    """Selection pdf for a KNOWN light index -- the inverse of
    light_sampler_sample's (index, pdf) draw, needed to re-evaluate a
    specific light's pdf without redrawing it (e.g. ReSTIR DI's MIS weight
    for an already-chosen reservoir winner, restir_di.mojo)."""
    var i = Int(light_idx)
    return max(ls.cdf[unsafe_offset=i + 1] - ls.cdf[unsafe_offset=i], Float32(1e-6))


@always_inline
def area_light_side_pdf(al: AreaLight) -> Float32:
    """Probability of the emission side a TWO-SIDED mesh light (pbrt
    "twosided") picks: 1/2, since both faces emit; 1 for one-sided."""
    return Float32(0.5) if (al.kind == Int8(0) and al._pad0 != Int8(0)) else Float32(1.0)


@always_inline
def point_light_at(motion: MotionTable, lights: Pointer[PointLight, MutUntrackedOrigin], k: Int) -> PointLight:
    """Point light k placed at the motion table's time."""
    var l = lights[unsafe_offset=k]
    var (moving, m) = motion.placement(motion.point_index, k)
    if moving:
        var p = l.position
        l.position = Point3f(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
                             m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14])
        var a = l.axis
        var ma = Vec3f(m[0] * a.x + m[4] * a.y + m[8] * a.z, m[1] * a.x + m[5] * a.y + m[9] * a.z, m[2] * a.x + m[6] * a.y + m[10] * a.z)
        var len2 = ma.x * ma.x + ma.y * ma.y + ma.z * ma.z
        if len2 > Float32(0):
            l.axis = ma * (Float32(1) / sqrt(len2))
    return l


@always_inline
def distant_light_at(motion: MotionTable, lights: Pointer[DistantLight, MutUntrackedOrigin], k: Int) -> DistantLight:
    """Distant light k turned to the motion table's time."""
    var l = lights[unsafe_offset=k]
    var (moving, m) = motion.placement(motion.distant_index, k)
    if moving:
        var d = l.direction
        var md = Vec3f(m[0] * d.x + m[4] * d.y + m[8] * d.z, m[1] * d.x + m[5] * d.y + m[9] * d.z, m[2] * d.x + m[6] * d.y + m[10] * d.z)
        l.direction = md * (Float32(1) / sqrt(md.x * md.x + md.y * md.y + md.z * md.z))
    return l
