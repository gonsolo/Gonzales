from std.collections import Array
from std.ffi import external_call
from gonzales.core.camera import Camera
from gonzales.core.env import env_str, env_int, env_on, DebugSwitches
from std.time import perf_counter_ns
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy
from std.math import tan, atan, sqrt, min, max, abs
from std.atomic import Atomic
from std.sys.info import num_performance_cores
from max.algorithm import parallelize
from std.subprocess import run
from std.os.path import exists
from gonzales.scene.appearance.footprint import camera_footprint
from gonzales.core.sensors import named_sensor_is_supported, named_sensor_srgb_matrix
from gonzales.core.diagnostics import warn_unsupported, warn_unsupported_in
from gonzales.scene.description.lexer import PbrtScanner, scanner_open, scanner_free, scanner_is_at_end, scanner_scan_token, scanner_parse_quoted_string, scanner_scan_char, scanner_scan_float, _psc_streq, _psc_collect_params, ParameterDictionary, _psc_skip_params, _psc_skip_line
from gonzales.scene.shapes.motion import InstanceMotion, MotionTable
from gonzales.scene.description.parse_types import (SceneParseState, MeshAccum, NamedMaterial, scene_path,
                           ctm_push, ctm_pop, ctm_moving, PSC_NAME_MAX, PSC_FILE_MAX)
from gonzales.core.geometry import RGB, Point3f, Vec3f, dot, cross, PI, _is_real_ptr, Resolution
from gonzales.scene.appearance.materials import Material, MatKind, MeasuredBRDF
from gonzales.scene.appearance.materials import GpuTexture, NormalSlopeMap, normal_slope_map_none
from gonzales.scene.appearance.image_sample import _srgb_to_linear
from gonzales.scene.appearance.host_textures import HostTextures, TexPrefetch, decode_host_textures, host_texture_table
from gonzales.scene.shapes.primitives import Sphere, TriangleMesh, PrimId, Instance, encode_normal, mesh_points_floats
from gonzales.scene.accel.quad_pack import quantise_quads
from gonzales.scene.appearance.media import Medium, MediumInterface, Grid, NvdbGrid
from gonzales.scene.appearance.lights import AreaLight, DistantLight, PointLight, InfiniteLight, LightSampler, env_build_cdf
from gonzales.scene.shapes.curves import Curve, CURVE_N_PIECES, curve_piece_bounds, curve_bspline_point, curve_light_tube_area, curve_piece_endpoints
from gonzales.scene.appearance.light_tree import LightBounds, build_light_tree, LT_HEADER
from gonzales.scene.appearance.nanovdb import nvdb_load, nvdb_load_named, nvdb_data, nvdb_size, nvdb_free, nvdb_index_bbox, nvdb_value_range, nvdb_map_invmatf, nvdb_map_vecf
from gonzales.core.noise import _perlin_perm_table, cloud_density
from gonzales.core.transform import matrix_multiply, matrix_invert, transform_points, transform_normals
from gonzales.scene.accel.bvh import BVH2Node, BVH4, SceneView, build_bvh2, build_bvh2_split, build_bvh4, free_bvh4, collapse_bvh_wide
from gonzales.core.spectrum import SpectralHandle
from gonzales.core.sampling import gaussian_norm, ThinLens
from gonzales.scene.shapes.ply import load_ply
from gonzales.scene.shapes.ply_prefetch import PlyPrefetch, scan_plys, load_all_plys
from gonzales.scene.description.displacement_builder import apply_shape_displacement, apply_subdiv_displacement, subdiv_host_surface, load_subdiv_meshes
from gonzales.scene.shapes.displacement import DisplacedMesh, DisplacedTri
from gonzales.scene.shapes.patches import BezierPatch
from gonzales.scene.shapes.displaced_patches import SubdivSurface
from gonzales.scene.description.material_builder import _psc_handle_make_named_material, _psc_handle_named_material, _imagemap_affine
from gonzales.scene.appearance.measured_bsdf import load_measured_brdf_full
from gonzales.scene.description.light_builder import _psc_handle_area_light_source, handle_light_source
from gonzales.scene.description.scene_builder import store_mesh
from gonzales.scene.shapes.primitives import PrimKind

# ── Output struct ─────────────────────────────────────────────────────────────

struct ParsedScene_Mojo:
    var raster_to_camera: Pointer[Float32, MutUntrackedOrigin]   # 16 floats, column-major
    var camera_to_world:  Pointer[Float32, MutUntrackedOrigin]   # 16 floats, column-major
    var materials:        Pointer[Material, MutUntrackedOrigin]
    var material_count:   Int32
    var area_lights:      Pointer[AreaLight, MutUntrackedOrigin]
    var area_light_count: Int32
    var meshes:           Pointer[TriangleMesh, MutUntrackedOrigin]
    var mesh_pts:         Pointer[Pointer[Float32, MutUntrackedOrigin], MutUntrackedOrigin]
    var mesh_vis:         Pointer[Pointer[Int32, MutUntrackedOrigin], MutUntrackedOrigin]
    var mesh_fis:         Pointer[Pointer[Int32, MutUntrackedOrigin], MutUntrackedOrigin]
    var mesh_n_verts:     Pointer[Int32, MutUntrackedOrigin]
    var mesh_n_tris:      Pointer[Int32, MutUntrackedOrigin]
    var mesh_uv_n_verts:  Pointer[Int32, MutUntrackedOrigin]  # per-mesh UV vertex count; 0 = no UVs
    var mesh_nrm_n_verts: Pointer[Int32, MutUntrackedOrigin]  # per-mesh normal vertex count; 0 = no shading normals
    var mesh_count:       Int32
    var bvh_nodes:        Pointer[BVH2Node, MutUntrackedOrigin]   # GPU-safe TLAS: tris+curves only, no instance leaves
    var prim_ids:         Pointer[PrimId, MutUntrackedOrigin]
    var bvh_node_count:   Int32
    var prim_count:       Int32
    # CPU-inclusive TLAS: tris+curves+instances. Used only by
    # mojo_parsed_scene_descriptor (SceneView, the CPU render path).
    # GPU's device-side upload always reads bvh_nodes/prim_ids above instead —
    # its traversal kernels have no BLAS/instance buffers to resolve a
    # PrimId.type==6 leaf, so one must never appear in its uploaded arrays
    # (confirmed via testing: it does not degrade gracefully, it crashes).
    var bvh_nodes_cpu:      Pointer[BVH2Node, MutUntrackedOrigin]
    var prim_ids_cpu:       Pointer[PrimId, MutUntrackedOrigin]
    var bvh_node_count_cpu: Int32
    var curve_root:         Int32   # root of the curve-only subtree of bvh_nodes_cpu (software curve test next to the RT cores); -1: none
    var curve_first:        Int32   # curves apart: their PrimIds [curve_first, prim_count) are in no BVH, for curve_bvh's clusters; -1: not
    # CPU-only BVH4 collapse of bvh_nodes_cpu (bvh.mojo build_bvh4); owned. Built by mojo_parsed_scene_descriptor
    # for CPU renders (host_textures=True), BVH4.none() otherwise.
    var bvh4:               BVH4
    var prim_count_cpu:     Int32
    var film_w:           Int32
    var film_h:           Int32
    # Film "float cropwindow" [x0 x1 y0 y1] — normalized fractional bounds
    # of film_w/film_h to actually render/output. Defaults to (0,1,0,1),
    # the full frame, when the scene doesn't specify one.
    var crop_x0: Float32
    var crop_x1: Float32
    var crop_y0: Float32
    var crop_y1: Float32
    var camera_fov:       Float32
    var camera_lens_radius:    Float32
    var camera_focal_distance: Float32
    var camera_medium:         Int32
    var film_iso:         Float32
    var film_exposuretime: Float32
    var film_wb:          SIMD[DType.float32, 16]  # 3x3 row-major in lanes 0..8; sensor white balance
    var film_max_comp:    Float32
    var film_filename:    Pointer[UInt8, MutUntrackedOrigin]      # null-terminated
    var filter_sigma:     Float32
    var filter_support_x: Float32
    var filter_support_y: Float32
    var filter_norm_x:    Float32
    var filter_norm_y:    Float32
    var filter_weight:    Float32
    var filter_type:      Int32
    var samples_per_pixel: Int32
    var log2_spp:         Int32
    var n_base4_digits:   Int32
    var max_depth:        Int32
    var rng_seed:         UInt64
    var sppm_radius:            Float32  # -1 = not specified by scene; caller falls back to CLI/default
    var sppm_photons_per_iter:  Int32    # -1 = not specified by scene; pbrt itself defaults to film_w*film_h
    var tex_filenames:    Pointer[Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin]
    var tex_count:        Int32
    var tex_map:          Pointer[Float32, MutUntrackedOrigin]   # 16 per texture: GpuTexture.map
    # Parallel to `tex_filenames`: the slope-space form of every texture some
    # material uses as a NORMAL map, for the SMS/MNEE manifold walk (see
    # geometry.mojo's NormalSlopeMap). Entries for other textures have
    # res == 0.
    var nmaps:            Pointer[NormalSlopeMap, MutUntrackedOrigin]
    # CPU renders only: the in-memory texture table shading.mojo samples,
    # built on demand by mojo_parsed_scene_descriptor (dangling until then).
    var host_textures:    Pointer[GpuTexture, MutUntrackedOrigin]
    var tex_prefetch:     Pointer[TexPrefetch, MutUntrackedOrigin]   # textures decoded ahead of the upload, see TexPrefetch
    var host_tex_pixels:  HostTextures
    var distant_lights:   Pointer[DistantLight, MutUntrackedOrigin]
    var distant_count:    Int32
    var point_lights:     Pointer[PointLight, MutUntrackedOrigin]
    var point_count:      Int32
    var infinite_lights:  Pointer[InfiniteLight, MutUntrackedOrigin]
    var infinite_count:   Int32
    var spheres:          Pointer[Sphere, MutUntrackedOrigin]
    var sphere_count:     Int32
    var sphere_motion:    Pointer[Int32, MutUntrackedOrigin]   # per sphere: index into motions, -1 static
    var point_motion:     Pointer[Int32, MutUntrackedOrigin]   # per point light: index into motions, -1 static
    var distant_motion:   Pointer[Int32, MutUntrackedOrigin]   # per distant light: index into motions, -1 static
    var curves:           Pointer[Curve, MutUntrackedOrigin]
    var curve_count:      Int32
    var mediums:          Pointer[Medium, MutUntrackedOrigin]
    var medium_count:     Int32
    var medium_ifaces:    Pointer[MediumInterface, MutUntrackedOrigin]
    var medium_iface_count: Int32
    var grids:            Pointer[Grid, MutUntrackedOrigin]
    var grid_count:       Int32
    var nvdb_grids:       Pointer[NvdbGrid, MutUntrackedOrigin]
    var nvdb_grid_count:  Int32
    var light_sampler:    LightSampler
    # VCM's power pick over every light (_light_pick_cdf): n+1 entries (>= 2)
    # in the order area, emitting sphere, distant, infinite, point.
    var light_pick_cdf:   Pointer[Float32, MutUntrackedOrigin]
    var light_pick_n:     Int32
    # Object instancing: one BLAS (private BVH2, over `meshes` above) per
    # ObjectBegin/ObjectEnd template, referenced by Instance.blasIdx.
    var blas_nodes_arr:   Pointer[Pointer[BVH2Node, MutUntrackedOrigin], MutUntrackedOrigin]
    var blas_primids_arr: Pointer[Pointer[PrimId, MutUntrackedOrigin], MutUntrackedOrigin]
    var blas_node_counts:   Pointer[Int32, MutUntrackedOrigin]  # per-BLAS array length, needed for GPU upload
    var blas_primid_counts: Pointer[Int32, MutUntrackedOrigin]
    var blas_count:       Int32
    var blas_total:       Int32   # entries in the blas_* arrays: templates, the instances' BVH, the curve BVHs
    var instances:        Pointer[Instance, MutUntrackedOrigin]
    var instance_count:   Int32
    var instance_prefix:  Int32   # pruned: the instances of templates with curves come first; the software structures reach only these
    var instance_motion:  Pointer[Int32, MutUntrackedOrigin]            # per instance: index into motions, -1 static
    var motions:          Pointer[InstanceMotion, MutUntrackedOrigin]
    var moving_instances: Pointer[Int32, MutUntrackedOrigin]            # the instances with a motion record
    var moving_count:     Int32
    var motion_count:     Int32
    var camera_motion:    Int32   # the camera's record in motions, -1 static
    var transform_times:  SIMD[DType.float32, 2]   # pbrt's TransformTimes
    var shutter:          SIMD[DType.float32, 2]   # the camera's shutteropen, shutterclose
    # Mesh-index range [start, end) each template's BLAS spans, into the SAME
    # `meshes` array above (a template can bundle several Shape calls, e.g.
    # barcelona-pavilion's tree templates each have 5-9 plymesh shapes).
    # Only consumer today: the Vulkan RT interop scene builder (pipeline.mojo),
    # which needs to know which mesh indices are template-only (excluded from
    # its ordinary one-BLAS-per-mesh loop) and which meshes feed which
    # per-template multi-geometry BLAS -- see [[project_vulkan_rt_backend]].
    var template_mesh_start: Pointer[Int32, MutUntrackedOrigin]
    var template_mesh_end:   Pointer[Int32, MutUntrackedOrigin]
    # "measured" materials: one MeasuredBRDF per distinct .bsdf file
    # (deduped by path), referenced by Material.measured_idx. Populated at
    # final-scene-build time from named_materials[i].measured_bsdf_path -- see
    # the dedup+load loop near the materials array build below.
    var measured_brdfs:  Pointer[MeasuredBRDF, MutUntrackedOrigin]
    var measured_count:  Int32

    def camera(self) -> Camera:
        """A pinhole view of the matrices."""
        return Camera(self.raster_to_camera, self.camera_to_world)

    def camera_lens(self) -> ThinLens:
        return ThinLens(self.camera_lens_radius, self.camera_focal_distance, self.shutter, self.motion_count > Int32(0), self.camera_medium)

    def motion_table(self) -> MotionTable:
        if self.motion_count == Int32(0):
            return MotionTable.none()
        return MotionTable(self.instance_motion, self.sphere_motion, self.point_motion, self.distant_motion, self.motions,
                           self.moving_instances, self.moving_count, self.motion_count, self.camera_motion,
                           self.transform_times[0], self.transform_times[1], Float32(0))

    def sample_clamp(self) -> Float32:
        """pbrt's per-sample `maxcomponentvalue` in pre-iso radiance (the kernels apply iso later); 0 = off."""
        var scale = self.film_iso / Float32(100)
        if self.film_max_comp <= Float32(0) or scale <= Float32(0):
            return Float32(0)
        return self.film_max_comp / scale

    def resolution(self) -> Resolution:
        return Resolution(self.film_w, self.film_h)

# ── Matrix utilities ──────────────────────────────────────────────────────────

def _psc_identity(m: Pointer[Float32, MutUntrackedOrigin]):
    for i in range(16):
        m[unsafe_offset=i] = Float32(0)
    m[unsafe_offset=0] = Float32(1)
    m[unsafe_offset=5] = Float32(1)
    m[unsafe_offset=10] = Float32(1)
    m[unsafe_offset=15] = Float32(1)

def _psc_ctm_concat(s: Pointer[SceneParseState, MutUntrackedOrigin],
                   t: Pointer[Float32, MutUntrackedOrigin]):
    """Compute s.ctm = s.ctm × t and store back (and the same for ctm_end, as ActiveTransform says)."""
    var result = unsafe_alloc[Float32](16)
    var active = s[unsafe_offset=0].cur_attr.active_xf
    if (active & Int32(1)) != Int32(0):
        matrix_multiply(s[unsafe_offset=0].ctm.unsafe_ptr(), t, result)
        for i in range(16):
            s[unsafe_offset=0].ctm[i] = result[unsafe_offset=i]
    if (active & Int32(2)) != Int32(0):
        matrix_multiply(s[unsafe_offset=0].ctm_end.unsafe_ptr(), t, result)
        for i in range(16):
            s[unsafe_offset=0].ctm_end[i] = result[unsafe_offset=i]
    result.unsafe_free()

# ── Transform keyword handlers ────────────────────────────────────────────────

def _psc_handle_translate(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                         s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """Translate tx ty tz  →  CTM = CTM × T(tx,ty,tz)"""
    var v = unsafe_alloc[Float32](3)
    v[unsafe_offset=0] = Float32(0); v[unsafe_offset=1] = Float32(0); v[unsafe_offset=2] = Float32(0)
    _ = scanner_scan_float(handle, v.unsafe_offset(0))
    _ = scanner_scan_float(handle, v.unsafe_offset(1))
    _ = scanner_scan_float(handle, v.unsafe_offset(2))
    var t = unsafe_alloc[Float32](16)
    _psc_identity(t)
    t[unsafe_offset=12] = v[unsafe_offset=0]; t[unsafe_offset=13] = v[unsafe_offset=1]; t[unsafe_offset=14] = v[unsafe_offset=2]   # col-major: col3 = (tx,ty,tz,1)
    _psc_ctm_concat(s, t)
    v.unsafe_free(); t.unsafe_free()

def _psc_handle_scale_kw(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                        s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """Scale sx sy sz  →  CTM = CTM × S(sx,sy,sz)"""
    var v = unsafe_alloc[Float32](3)
    v[unsafe_offset=0] = Float32(1); v[unsafe_offset=1] = Float32(1); v[unsafe_offset=2] = Float32(1)
    _ = scanner_scan_float(handle, v.unsafe_offset(0))
    _ = scanner_scan_float(handle, v.unsafe_offset(1))
    _ = scanner_scan_float(handle, v.unsafe_offset(2))
    var t = unsafe_alloc[Float32](16)
    _psc_identity(t)
    t[unsafe_offset=0] = v[unsafe_offset=0]; t[unsafe_offset=5] = v[unsafe_offset=1]; t[unsafe_offset=10] = v[unsafe_offset=2]     # col-major: diagonal
    _psc_ctm_concat(s, t)
    v.unsafe_free(); t.unsafe_free()

def _psc_handle_rotate(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                      s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """Rotate angle ax ay az  →  CTM = CTM × R(angle, axis)"""
    from std.math import sin as _sin, cos as _cos, sqrt as _sqrt
    var rv = unsafe_alloc[Float32](4)  # angle, ax, ay, az
    rv[unsafe_offset=0] = Float32(0); rv[unsafe_offset=1] = Float32(0); rv[unsafe_offset=2] = Float32(0); rv[unsafe_offset=3] = Float32(1)
    _ = scanner_scan_float(handle, rv.unsafe_offset(0))
    _ = scanner_scan_float(handle, rv.unsafe_offset(1))
    _ = scanner_scan_float(handle, rv.unsafe_offset(2))
    _ = scanner_scan_float(handle, rv.unsafe_offset(3))
    var angle = rv[unsafe_offset=0] * PI / Float32(180)
    var ax = rv[unsafe_offset=1]; var ay = rv[unsafe_offset=2]; var az = rv[unsafe_offset=3]
    var ln = _sqrt(ax*ax + ay*ay + az*az)
    if ln > Float32(1e-12): ax /= ln; ay /= ln; az /= ln
    var c = _cos(angle); var sv = _sin(angle); var mc = Float32(1) - c
    var t = unsafe_alloc[Float32](16)
    # Column-major rotation matrix (standard Rodrigues)
    t[unsafe_offset=0]  = c + ax*ax*mc;       t[unsafe_offset=1]  = ay*ax*mc + az*sv;   t[unsafe_offset=2]  = az*ax*mc - ay*sv;   t[unsafe_offset=3]  = Float32(0)
    t[unsafe_offset=4]  = ax*ay*mc - az*sv;   t[unsafe_offset=5]  = c + ay*ay*mc;       t[unsafe_offset=6]  = az*ay*mc + ax*sv;   t[unsafe_offset=7]  = Float32(0)
    t[unsafe_offset=8]  = ax*az*mc + ay*sv;   t[unsafe_offset=9]  = ay*az*mc - ax*sv;   t[unsafe_offset=10] = c + az*az*mc;        t[unsafe_offset=11] = Float32(0)
    t[unsafe_offset=12] = Float32(0);         t[unsafe_offset=13] = Float32(0);          t[unsafe_offset=14] = Float32(0);          t[unsafe_offset=15] = Float32(1)
    _psc_ctm_concat(s, t)
    rv.unsafe_free(); t.unsafe_free()

def _psc_handle_lookat(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                      s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """LookAt ex ey ez  lx ly lz  ux uy uz"""
    from std.math import sqrt as _sqrt
    var v = unsafe_alloc[Float32](9)
    for i in range(9): _ = scanner_scan_float(handle, v.unsafe_offset(i))
    var ex = v[unsafe_offset=0]; var ey = v[unsafe_offset=1]; var ez = v[unsafe_offset=2]
    var lx = v[unsafe_offset=3]; var ly = v[unsafe_offset=4]; var lz = v[unsafe_offset=5]
    var ux = v[unsafe_offset=6]; var uy = v[unsafe_offset=7]; var uz = v[unsafe_offset=8]
    v.unsafe_free()

    var dx = lx - ex; var dy = ly - ey; var dz = lz - ez
    var dl = _sqrt(dx*dx + dy*dy + dz*dz)
    if dl > Float32(1e-12): dx /= dl; dy /= dl; dz /= dl

    var ul = _sqrt(ux*ux + uy*uy + uz*uz)
    if ul > Float32(1e-12): ux /= ul; uy /= ul; uz /= ul
    var rx = uy*dz - uz*dy
    var ry = uz*dx - ux*dz
    var rz = ux*dy - uy*dx
    var rl = _sqrt(rx*rx + ry*ry + rz*rz)
    if rl > Float32(1e-12): rx /= rl; ry /= rl; rz /= rl

    var nx = dy*rz - dz*ry
    var ny = dz*rx - dx*rz
    var nz = dx*ry - dy*rx

    var t = unsafe_alloc[Float32](16)
    t[unsafe_offset=0]  = rx;  t[unsafe_offset=1]  = nx;  t[unsafe_offset=2]  = dx;  t[unsafe_offset=3]  = Float32(0)
    t[unsafe_offset=4]  = ry;  t[unsafe_offset=5]  = ny;  t[unsafe_offset=6]  = dy;  t[unsafe_offset=7]  = Float32(0)
    t[unsafe_offset=8]  = rz;  t[unsafe_offset=9]  = nz;  t[unsafe_offset=10] = dz;  t[unsafe_offset=11] = Float32(0)
    t[unsafe_offset=12] = -(rx*ex + ry*ey + rz*ez)
    t[unsafe_offset=13] = -(nx*ex + ny*ey + nz*ez)
    t[unsafe_offset=14] = -(dx*ex + dy*ey + dz*ez)
    t[unsafe_offset=15] = Float32(1)
    _psc_ctm_concat(s, t)
    t.unsafe_free()

# ── Directive handlers ────────────────────────────────────────────────────────

def _psc_handle_integrator(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                          s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    sbuf.unsafe_free()
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].max_depth = params.get_int("maxdepth", s[unsafe_offset=0].max_depth)
    s[unsafe_offset=0].sppm_radius = params.get_float("radius", s[unsafe_offset=0].sppm_radius)
    s[unsafe_offset=0].sppm_photons_per_iter = params.get_int("photonsperiteration", s[unsafe_offset=0].sppm_photons_per_iter)

def _psc_handle_sampler(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                       s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    sbuf.unsafe_free()
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].samples_per_pixel = params.get_int("pixelsamples", s[unsafe_offset=0].samples_per_pixel)
    s[unsafe_offset=0].samples_per_pixel = params.get_int("samples", s[unsafe_offset=0].samples_per_pixel)

def _psc_handle_filter(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                      s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    # Default radius PER TYPE, as pbrt-v4 has it (filters.cpp): box 0.5,
    # triangle 2, gaussian 1.5. Every type used to inherit the Gaussian's 1.5,
    # so a bare `PixelFilter "box"` blurred over 3 pixels instead of 1.
    var default_radius = Float32(1.5)
    if _psc_streq(sbuf, "triangle") or _psc_streq(sbuf, "tent"):
        s[unsafe_offset=0].filter_type = Int32(1)
        default_radius = Float32(2.0)
    elif _psc_streq(sbuf, "box"):
        s[unsafe_offset=0].filter_type = Int32(2)
        default_radius = Float32(0.5)
    else:
        # Anything else renders as a Gaussian. Say so, rather than let a
        # scene asking for mitchell/lanczos/sinc believe it got one -- nothing
        # in the corpus does today, which is exactly when a silent fallback
        # goes unnoticed.
        if not _psc_streq(sbuf, "gaussian"):
            print("Warning: PixelFilter type not implemented -- rendering with"
                  + " a Gaussian filter instead. Supported: gaussian, box,"
                  + " triangle.")
        s[unsafe_offset=0].filter_type = Int32(0)
    sbuf.unsafe_free()
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].filter_support_x = params.get_float("xradius", default_radius)
    s[unsafe_offset=0].filter_support_y = params.get_float("yradius", default_radius)
    s[unsafe_offset=0].filter_sigma = params.get_float("sigma", s[unsafe_offset=0].filter_sigma)

def _psc_handle_film(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                    s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    # The film TYPE is otherwise unused: every type renders as "rgb". That is
    # right for "rgb"/"spectral", but pbrt's "gbuffer" film also writes
    # auxiliary AOV channels (albedo/normal/depth/variance) into the same EXR,
    # which gonzales does not. Say so rather than let a scene author believe
    # those channels were produced -- watercolor and kroken both ask for it.
    var is_gbuf = _psc_streq(sbuf, "gbuffer")
    sbuf.unsafe_free()
    if is_gbuf:
        print("Warning: Film \"gbuffer\" — rendering as \"rgb\"; the auxiliary"
              + " G-buffer channels (albedo/normal/depth/variance) are NOT"
              + " written into the output EXR.")
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].film_w = params.get_int("xresolution", s[unsafe_offset=0].film_w)
    s[unsafe_offset=0].film_h = params.get_int("yresolution", s[unsafe_offset=0].film_h)
    s[unsafe_offset=0].film_filename = params.get_string("filename", s[unsafe_offset=0].film_filename)
    s[unsafe_offset=0].film_iso = params.get_float("iso", s[unsafe_offset=0].film_iso)
    s[unsafe_offset=0].film_exposuretime = params.get_float("exposuretime", s[unsafe_offset=0].film_exposuretime)
    s[unsafe_offset=0].film_whitebalance = params.get_float("whitebalance", s[unsafe_offset=0].film_whitebalance)
    var sensor_str = params.get_string("sensor", "cie1931")
    if sensor_str != "cie1931" and sensor_str != "" and not named_sensor_is_supported(sensor_str):
        # pbrt models a named sensor with its MEASURED per-wavelength r/g/b
        # response curves, fitted to XYZ through 24 Macbeth swatch spectra
        # (see sensors.mojo for the ones that ARE ported). Unsupported names
        # fall back to pbrt's own default sensor ("cie1931", i.e. the XYZ
        # matching functions). Exposure and white balance below are still
        # applied exactly, so this differs from pbrt only by the sensor's
        # colour-response shape.
        print("Warning: film sensor '" + sensor_str + "' not modelled — using cie1931 response (exposure and whitebalance still applied).")
    s[unsafe_offset=0].film_sensor = sensor_str
    s[unsafe_offset=0].film_max_comp = params.get_float("maxcomponentvalue", s[unsafe_offset=0].film_max_comp)
    var cw = params.get_floats("cropwindow")
    if len(cw) >= 4:
        s[unsafe_offset=0].crop_x0 = cw[0]; s[unsafe_offset=0].crop_x1 = cw[1]
        s[unsafe_offset=0].crop_y0 = cw[2]; s[unsafe_offset=0].crop_y1 = cw[3]

def _psc_handle_camera(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                      s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    if not _psc_streq(sbuf, "perspective"):
        warn_unsupported("camera type", String(unsafe_from_utf8_ptr=sbuf.as_imm()),
                         "renders through a perspective camera, so the framing and projection are wrong", "perspective")
    sbuf.unsafe_free()
    # Copy current CTM into cam2w_raw
    for i in range(16): s[unsafe_offset=0].cam2w_raw[i] = s[unsafe_offset=0].ctm[i]
    if ctm_moving(s[unsafe_offset=0]):
        _psc_push_camera_motion(s)
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].shutter = SIMD[DType.float32, 2](params.get_float("shutteropen", Float32(0)),
                                                        params.get_float("shutterclose", Float32(1)))
    s[unsafe_offset=0].camera_fov = params.get_float("fov", s[unsafe_offset=0].camera_fov)
    s[unsafe_offset=0].lens_radius = params.get_float("lensradius", Float32(0))
    s[unsafe_offset=0].focal_distance = params.get_float("focaldistance", Float32(1e6))
    s[unsafe_offset=0].camera_medium = s[unsafe_offset=0].cur_attr.outside_medium
    # An explicit screenwindow (pbrt: the fov spans [-1,1] of it) is folded into the shorter-axis fov, assuming it matches the film aspect.
    var sw = params.get_floats("screenwindow")
    if len(sw) == 4 and sw[1] > sw[0] and sw[3] > sw[2]:
        var half_min = min(sw[1] - sw[0], sw[3] - sw[2]) * Float32(0.5)
        s[unsafe_offset=0].camera_fov = Float32(2) * atan(tan(s[unsafe_offset=0].camera_fov * Float32(3.14159265 / 360.0)) * half_min) * Float32(360.0 / 3.14159265 / 2.0)

def _psc_handle_transform(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                         s: Pointer[SceneParseState, MutUntrackedOrigin]):
    _ = scanner_scan_char(handle, UInt8(91))  # '['
    var tmp = unsafe_alloc[Float32](1)
    var active = s[unsafe_offset=0].cur_attr.active_xf
    for i in range(16):
        _ = scanner_scan_float(handle, tmp)
        if (active & Int32(1)) != Int32(0):
            s[unsafe_offset=0].ctm[i] = tmp[unsafe_offset=0]
        if (active & Int32(2)) != Int32(0):
            s[unsafe_offset=0].ctm_end[i] = tmp[unsafe_offset=0]
    tmp.unsafe_free()
    _ = scanner_scan_char(handle, UInt8(93))  # ']'

def _psc_handle_world_begin(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    for i in range(16): s[unsafe_offset=0].ctm[i] = Float32(0)
    s[unsafe_offset=0].ctm[0] = Float32(1); s[unsafe_offset=0].ctm[5] = Float32(1)
    s[unsafe_offset=0].ctm[10] = Float32(1); s[unsafe_offset=0].ctm[15] = Float32(1)
    s[unsafe_offset=0].ctm_stack.clear()
    s[unsafe_offset=0].ctm_end = s[unsafe_offset=0].ctm.copy()
    s[unsafe_offset=0].ctm_end_stack.clear()
    s[unsafe_offset=0].cur_attr.active_xf = Int32(3)

def _psc_handle_attribute_begin(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    ctm_push(s[unsafe_offset=0])
    s[unsafe_offset=0].attr_stack.append(s[unsafe_offset=0].cur_attr)

def _psc_handle_attribute_end(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    ctm_pop(s[unsafe_offset=0])
    if len(s[unsafe_offset=0].attr_stack) > 0:
        s[unsafe_offset=0].cur_attr = s[unsafe_offset=0].attr_stack[len(s[unsafe_offset=0].attr_stack) - 1]
        _ = s[unsafe_offset=0].attr_stack.pop()

# ── Loop subdivision surface tessellation (task #159) ─────────────────────────
# `Shape "loopsubdiv"` (unlike trianglemesh/plymesh) gives a COARSE control
# mesh ("point3 P" + "integer indices") plus an "integer levels" subdivision
# count -- pbrt refines it via Loop's (1987) triangle subdivision scheme
# before rendering. Previously this shape type fell through handle_shape's
# catch-all `_psc_skip_params` (any type that isn't trianglemesh/plymesh/
# curve/sphere is silently dropped, no warning) -- found while investigating
# contemporary-bathroom's missing bathtub shell (its "bathtube" material's
# shape is a loopsubdiv control mesh with no plymesh fallback).

def _loopsubdiv_edge_index(
    mut edge_key_to_idx: Dict[Int64, Int32],
    mut edge_v0: List[Int32], mut edge_v1: List[Int32],
    mut edge_opp0: List[Int32], mut edge_opp1: List[Int32],
    mut edge_tri_count: List[Int32],
    va: Int32, vb: Int32, vopp: Int32,
) -> Int32:
    """Look up (or create) the undirected-edge record for (va,vb), and
    record `vopp` (the triangle's third vertex) as that edge's 1st or 2nd
    incident-triangle opposite vertex -- the two "opposite" vertices are
    what the interior odd-vertex mask (3/8, 3/8, 1/8, 1/8) needs. A 3rd+
    incident triangle (non-manifold edge) just overwrites edge_opp1,
    keeping only the first two -- a defensive fallback, not expected for a
    well-formed subdivision control mesh."""
    var lo = va if va < vb else vb
    var hi = vb if va < vb else va
    var key = Int64(lo) * Int64(1_000_000) + Int64(hi)
    var existing = edge_key_to_idx.get(key, Int32(-1))
    if existing >= Int32(0):
        edge_opp1[Int(existing)] = vopp
        edge_tri_count[Int(existing)] = Int32(2)
        return existing
    var idx = Int32(len(edge_v0))
    edge_key_to_idx[key] = idx
    edge_v0.append(lo); edge_v1.append(hi)
    edge_opp0.append(vopp); edge_opp1.append(Int32(-1))
    edge_tri_count.append(Int32(1))
    return idx

def _loopsubdiv_one_level(
    p_in: List[Float32], i_in: List[Int32],
) -> Tuple[List[Float32], List[Int32]]:
    """One level of Loop (1987) triangle subdivision: p_in is n_verts*3 flat
    object-space positions, i_in is n_tris*3 flat vertex indices. Returns a
    refined mesh with (n_verts + n_edges) vertices and n_tris*4 triangles.
    Interior edge midpoints (odd vertices) use the classic 3/8-3/8-1/8-1/8
    mask against the edge's two endpoints + the two triangles' opposite
    vertices; boundary edges (only one incident triangle) use a plain
    midpoint. Existing (even) vertices are repositioned: interior vertices
    via beta=3/(8n) (3/16 for valence n=3 -- pbrt's own LoopSubdiv::beta
    special-cases this the same way) against all neighbors; boundary
    vertices via the 3/4-1/8-1/8 mask against ONLY their two boundary-edge
    neighbors."""
    var n_verts = len(p_in) // 3
    var n_tris = len(i_in) // 3

    var edge_key_to_idx = Dict[Int64, Int32]()
    var edge_v0 = List[Int32]()
    var edge_v1 = List[Int32]()
    var edge_opp0 = List[Int32]()
    var edge_opp1 = List[Int32]()
    var edge_tri_count = List[Int32]()
    var tri_edge0 = List[Int32]()
    var tri_edge1 = List[Int32]()
    var tri_edge2 = List[Int32]()

    for t in range(n_tris):
        var v0 = i_in[t*3+0]
        var v1 = i_in[t*3+1]
        var v2 = i_in[t*3+2]
        var e0 = _loopsubdiv_edge_index(edge_key_to_idx, edge_v0, edge_v1, edge_opp0, edge_opp1, edge_tri_count, v0, v1, v2)
        var e1 = _loopsubdiv_edge_index(edge_key_to_idx, edge_v0, edge_v1, edge_opp0, edge_opp1, edge_tri_count, v1, v2, v0)
        var e2 = _loopsubdiv_edge_index(edge_key_to_idx, edge_v0, edge_v1, edge_opp0, edge_opp1, edge_tri_count, v2, v0, v1)
        tri_edge0.append(e0); tri_edge1.append(e1); tri_edge2.append(e2)

    var n_edges = len(edge_v0)

    # Vertex adjacency (all neighbors, for interior smoothing) + the two
    # boundary-edge neighbors specifically (for boundary smoothing).
    var vert_neighbors = List[List[Int32]]()
    var vert_boundary_a = List[Int32]()
    var vert_boundary_b = List[Int32]()
    for _ in range(n_verts):
        vert_neighbors.append(List[Int32]())
        vert_boundary_a.append(Int32(-1))
        vert_boundary_b.append(Int32(-1))
    for e in range(n_edges):
        var a = edge_v0[e]
        var b = edge_v1[e]
        vert_neighbors[Int(a)].append(b)
        vert_neighbors[Int(b)].append(a)
        if edge_tri_count[e] == Int32(1):
            if vert_boundary_a[Int(a)] < Int32(0):
                vert_boundary_a[Int(a)] = b
            else:
                vert_boundary_b[Int(a)] = b
            if vert_boundary_a[Int(b)] < Int32(0):
                vert_boundary_a[Int(b)] = a
            else:
                vert_boundary_b[Int(b)] = a

    var out_p = List[Float32]()
    out_p.reserve((n_verts + n_edges) * 3)

    # Even (repositioned original) vertices, same index order as input.
    for v in range(n_verts):
        var px = p_in[v*3+0]; var py = p_in[v*3+1]; var pz = p_in[v*3+2]
        if vert_boundary_a[v] >= Int32(0) and vert_boundary_b[v] >= Int32(0):
            var ba = Int(vert_boundary_a[v]); var bb = Int(vert_boundary_b[v])
            out_p.append(Float32(0.75)*px + Float32(0.125)*(p_in[ba*3+0] + p_in[bb*3+0]))
            out_p.append(Float32(0.75)*py + Float32(0.125)*(p_in[ba*3+1] + p_in[bb*3+1]))
            out_p.append(Float32(0.75)*pz + Float32(0.125)*(p_in[ba*3+2] + p_in[bb*3+2]))
        else:
            var n = len(vert_neighbors[v])
            if n == 0:
                out_p.append(px); out_p.append(py); out_p.append(pz)
            else:
                var beta: Float32
                if n == 3:
                    beta = Float32(3.0) / Float32(16.0)
                else:
                    beta = Float32(3.0) / (Float32(8.0) * Float32(n))
                var sx = Float32(0); var sy = Float32(0); var sz = Float32(0)
                for k in range(n):
                    var nb = Int(vert_neighbors[v][k])
                    sx += p_in[nb*3+0]; sy += p_in[nb*3+1]; sz += p_in[nb*3+2]
                var w = Float32(1) - Float32(n)*beta
                out_p.append(w*px + beta*sx)
                out_p.append(w*py + beta*sy)
                out_p.append(w*pz + beta*sz)

    # Odd (new edge-midpoint) vertices, index n_verts + e.
    for e in range(n_edges):
        var a = Int(edge_v0[e]); var b = Int(edge_v1[e])
        if edge_tri_count[e] == Int32(2):
            var o0 = Int(edge_opp0[e]); var o1 = Int(edge_opp1[e])
            out_p.append(Float32(0.375)*(p_in[a*3+0]+p_in[b*3+0]) + Float32(0.125)*(p_in[o0*3+0]+p_in[o1*3+0]))
            out_p.append(Float32(0.375)*(p_in[a*3+1]+p_in[b*3+1]) + Float32(0.125)*(p_in[o0*3+1]+p_in[o1*3+1]))
            out_p.append(Float32(0.375)*(p_in[a*3+2]+p_in[b*3+2]) + Float32(0.125)*(p_in[o0*3+2]+p_in[o1*3+2]))
        else:
            out_p.append(Float32(0.5)*(p_in[a*3+0]+p_in[b*3+0]))
            out_p.append(Float32(0.5)*(p_in[a*3+1]+p_in[b*3+1]))
            out_p.append(Float32(0.5)*(p_in[a*3+2]+p_in[b*3+2]))

    # New connectivity: each original triangle (v0,v1,v2) -> 4 new triangles,
    # via its 3 edge midpoints (m01,m12,m20), preserving winding order.
    var out_i = List[Int32]()
    out_i.reserve(n_tris * 4 * 3)
    for t in range(n_tris):
        var v0 = i_in[t*3+0]; var v1 = i_in[t*3+1]; var v2 = i_in[t*3+2]
        var m01 = Int32(n_verts) + tri_edge0[t]
        var m12 = Int32(n_verts) + tri_edge1[t]
        var m20 = Int32(n_verts) + tri_edge2[t]
        out_i.append(v0); out_i.append(m01); out_i.append(m20)
        out_i.append(v1); out_i.append(m12); out_i.append(m01)
        out_i.append(v2); out_i.append(m20); out_i.append(m12)
        out_i.append(m01); out_i.append(m12); out_i.append(m20)

    return (out_p^, out_i^)

def _loopsubdiv_tessellate(
    var p_in: List[Float32], var i_in: List[Int32], levels: Int32,
) -> Tuple[List[Float32], List[Int32]]:
    """Run `levels` iterations of _loopsubdiv_one_level, refining a Loop
    subdivision control mesh into the final triangle mesh passed to
    store_mesh -- same object-space contract trianglemesh's own "P"/
    "indices" params already have (CTM world-transform happens in
    store_mesh, not here)."""
    for _ in range(Int(levels)):
        var next_level = _loopsubdiv_one_level(p_in, i_in)
        p_in = next_level[0].copy()
        i_in = next_level[1].copy()
    return (p_in^, i_in^)

# ── Hair curve helpers ────────────────────────────────────────────────────────

def handle_curve_shape(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                            s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """PBRT `Shape "curve"`: stored natively (no tessellation) as one Curve
    per local cubic B-spline segment, CTM-transformed at parse time. See
    Curve / intersect_curve in geometry.mojo for the BVH-time intersection."""
    var params = _psc_collect_params(handle)
    # take_floats moves "P"'s buffer out of the dictionary (List.pop, O(1) --
    # no copy); _psc_collect_params already scanned it straight into the
    # List's own backing buffer sized to exactly what's needed, matching the
    # old hand-rolled cp_buf's cost with none of its 512-point-default waste
    # (hair scenes have thousands of curve directives, most with a handful
    # of control points).
    var cp_list = params.take_floats("P")
    var n_cp = Int32(len(cp_list) / 3)
    var width0 = params.get_float("width0", params.get_float("width", Float32(0.002)))
    var width1 = params.get_float("width1", width0)
    var curve_flat = Int32(1) if params.get_string("type", "flat") == "flat" else Int32(0)
    if n_cp < Int32(4):
        return
    # widths are object-space: scale them with the CTM (mean axis length)
    var cm = s[unsafe_offset=0].ctm.unsafe_ptr()
    var ctm_scale = Float32(0)
    for ax in range(3):
        var ax0 = cm[unsafe_offset=ax*4]; var ax1 = cm[unsafe_offset=ax*4+1]; var ax2 = cm[unsafe_offset=ax*4+2]
        ctm_scale += sqrt(ax0*ax0 + ax1*ax1 + ax2*ax2) / Float32(3)
    width0 *= ctm_scale
    width1 *= ctm_scale

    var n_raw = Int(n_cp)
    var raw4 = unsafe_alloc[Float32](n_raw * 4)
    var xfm4 = unsafe_alloc[Float32](n_raw * 4)
    for i in range(n_raw):
        raw4[unsafe_offset=i*4+0] = cp_list[i*3+0]; raw4[unsafe_offset=i*4+1] = cp_list[i*3+1]
        raw4[unsafe_offset=i*4+2] = cp_list[i*3+2]; raw4[unsafe_offset=i*4+3] = Float32(1)
    transform_points(s[unsafe_offset=0].ctm.unsafe_ptr(), raw4, Int32(n_raw), xfm4)
    raw4.unsafe_free()

    # pbrt's default basis is Bezier (3n+1 points); Curve evaluates uniform B-spline windows.
    var bezier = params.get_string("basis", "bezier") != "bspline"
    var n_seg = (n_raw - 1) // 3 if bezier else n_raw - 3
    var mat_idx = s[unsafe_offset=0].cur_attr.mat_idx
    for seg in range(n_seg):
        var t0 = Float32(seg) / Float32(n_seg)
        var t1 = Float32(seg + 1) / Float32(n_seg)
        if bezier:
            var o = 3 * seg
            for k in range(4):
                for c in range(3):
                    var b0 = xfm4[unsafe_offset=o*4+c]; var b1 = xfm4[unsafe_offset=(o+1)*4+c]
                    var b2 = xfm4[unsafe_offset=(o+2)*4+c]; var b3 = xfm4[unsafe_offset=(o+3)*4+c]
                    var v = Float32(6)*b0 - Float32(7)*b1 + Float32(2)*b2
                    if k == 1: v = Float32(2)*b1 - b2
                    elif k == 2: v = Float32(2)*b2 - b1
                    elif k == 3: v = Float32(2)*b1 - Float32(7)*b2 + Float32(6)*b3
                    s[unsafe_offset=0].curves_cp.append(v)
        else:
            for k in range(4):
                var vi = seg + k
                s[unsafe_offset=0].curves_cp.append(xfm4[unsafe_offset=vi*4+0])
                s[unsafe_offset=0].curves_cp.append(xfm4[unsafe_offset=vi*4+1])
                s[unsafe_offset=0].curves_cp.append(xfm4[unsafe_offset=vi*4+2])
        s[unsafe_offset=0].curves_w0.append(width0 + (width1 - width0) * t0)
        s[unsafe_offset=0].curves_w1.append(width0 + (width1 - width0) * t1)
        s[unsafe_offset=0].curves_mat.append(mat_idx)
        s[unsafe_offset=0].curves_flat.append(curve_flat)
        # An emitter inside an object template is not supported (as for meshes), so its curves do not emit.
        s[unsafe_offset=0].curves_al.append(s[unsafe_offset=0].cur_attr.is_alight and s[unsafe_offset=0].object_depth == Int32(0))
        s[unsafe_offset=0].curves_al_rgb.append(s[unsafe_offset=0].cur_attr.al_rgb)
    xfm4.unsafe_free()

# ── Medium handlers ───────────────────────────────────────────────────────────

# Resolution the procedural "cloud" medium (see handle_named_medium's
# is_cloud branch) is baked to. pbrt evaluates its noise live, at whatever
# resolution the ray marcher happens to sample; baking commits to one fixed
# resolution up front.
#
# CORRECTED 2026-09-10: the original 160 was sized assuming noise frequency
# is relative to a 1-UNIT box (`frequency * 1.99^4 =~ 78 cycles across "the
# unit box"`). That was never the right frame -- pbrt's own Density(p) has
# no reference to p0/p1 at all; `frequency` is cycles per WORLD UNIT, full
# stop, and the box being baked into now correctly matches the medium's
# real geometric extent (see _resolve_pending_cloud_grid -- p0/p1 auto-size
# to the enclosing shape's AABB when the scene omits them, instead of
# silently defaulting to pbrt's own 1-unit-box default and clipping most of
# a several-unit-wide medium to zero density). `clouds.pbrt`'s bounding
# sphere has DIAMETER 2, so the finest octave actually spans
# `5*1.99^4*2 =~ 156` cycles across the true baked extent -- double the
# original estimate, and 160 samples/axis was barely above bare Nyquist
# for that, not "comfortably above" it: trilinear reconstruction needs real
# oversampling margin (bare Nyquist still looks heavily blurred after
# trilinear filtering, which is a poor lowpass compared to ideal sinc
# reconstruction). 320 is a ~2x oversample of the corrected 156-cycle
# figure (~4.6x samples/cycle) -- 320^3 = ~32.8M voxels, ~131MB, still
# comfortably parse-time-tractable. Not tied to any specific scene's
# `frequency`/extent -- a scene requesting a higher frequency or spanning a
# larger shape would need a higher CLOUD_BAKE_RES to stay crisp.
comptime CLOUD_BAKE_RES: Int = 320

def handle_named_medium(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                                  s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var name_buf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, name_buf, 64)
    var params = _psc_collect_params(handle)

    # "string type" used to need its own hand-written bracket-close
    # (["uniformgrid"] form) -- every other branch already consumed its
    # closing ']' when an array, this one didn't, silently truncating the
    # rest of the block (density/nx/ny/nz/sigma_a/sigma_s all skipped) for
    # any medium that happened to bracket-wrap "type". _psc_collect_params's
    # string-type handling always closes the bracket, so that bug class is
    # gone structurally, not just for this one param.
    var type_str = params.get_string("type", "")
    var is_hom = type_str == "homogeneous"
    var is_grid = type_str == "uniformgrid"
    var is_nvdb = type_str == "nanovdb"
    var is_cloud = type_str == "cloud"

    # sigma_a/sigma_s: rgb triple, OR inline numeric spectrum array (mean of
    # samples, replicated to all 3 channels) via the same float-or-rgb
    # duality as texture "value"/"tex1"/"tex2" above -- EXCEPT a "spectrum"-
    # declared inline array (an even count of wavelength/value pairs, e.g.
    # "spectrum sigma_a" [200 .01 900 .01]) is NOT an RGB triple even when
    # it happens to have >=3 floats; _psc_get_sigma_or_rgb (not the shared
    # texture helper) handles that distinction -- see its own docstring for
    # the real bug this fixed (an RGB triple was being read off the raw
    # wavelength/value numbers). A named-spectrum string reference (0
    # floats collected) is silently unsupported, same as before -- no
    # medium in this scene corpus uses one.
    var sa_set = len(params.get_floats("sigma_a")) > 0
    var ss_set = len(params.get_floats("sigma_s")) > 0
    var sa = _psc_get_sigma_or_rgb(params, "sigma_a", RGB(Float32(0)))
    var ss = _psc_get_sigma_or_rgb(params, "sigma_s", RGB(Float32(0)))
    var g_val = params.get_float("g", Float32(0))
    var scale = params.get_float("scale", Float32(1))
    # uniformgrid-specific params
    var g_nx = params.get_int("nx", Int32(0))
    var g_ny = params.get_int("ny", Int32(0))
    var g_nz = params.get_int("nz", Int32(0))
    var g_p0 = params.get_rgb("p0", RGB(Float32(0)))
    var g_p1 = params.get_rgb("p1", RGB(Float32(1)))
    var g_density = params.get_floats("density")

    if is_hom:
        var name_str = String(unsafe_from_utf8_ptr=name_buf.as_imm())
        s[unsafe_offset=0].med_names.append(name_str)
        s[unsafe_offset=0].med_sa.append(sa.r * scale)
        s[unsafe_offset=0].med_sa.append(sa.g * scale)
        s[unsafe_offset=0].med_sa.append(sa.b * scale)
        s[unsafe_offset=0].med_ss.append(ss.r * scale)
        s[unsafe_offset=0].med_ss.append(ss.g * scale)
        s[unsafe_offset=0].med_ss.append(ss.b * scale)
        s[unsafe_offset=0].med_g.append(g_val)
        s[unsafe_offset=0].med_grid_idx.append(Int32(-1))
        s[unsafe_offset=0].med_nvdb_idx.append(Int32(-1))
        s[unsafe_offset=0].med_nvdb_temp_idx.append(Int32(-1))
        s[unsafe_offset=0].med_le_scale.append(Float32(0)); s[unsafe_offset=0].med_temp_offset.append(Float32(0)); s[unsafe_offset=0].med_temp_scale.append(Float32(1))
        s[unsafe_offset=0].med_is_sss.append(Int32(0))
    elif is_grid:
        # PBRT-v4 default for GridMedium sigma_a/sigma_s when unspecified is
        # ConstantSpectrum(1) (see media.cpp) — unlike gonzales's existing
        # HomogeneousMedium path above, which happens to default to 0 (a
        # pre-existing, separate behavior not touched here).
        var sa_eff = sa if sa_set else RGB(Float32(1))
        var ss_eff = ss if ss_set else RGB(Float32(1))
        var name_str = String(unsafe_from_utf8_ptr=name_buf.as_imm())
        s[unsafe_offset=0].med_names.append(name_str)
        s[unsafe_offset=0].med_sa.append(sa_eff.r * scale); s[unsafe_offset=0].med_sa.append(sa_eff.g * scale); s[unsafe_offset=0].med_sa.append(sa_eff.b * scale)
        s[unsafe_offset=0].med_ss.append(ss_eff.r * scale); s[unsafe_offset=0].med_ss.append(ss_eff.g * scale); s[unsafe_offset=0].med_ss.append(ss_eff.b * scale)
        s[unsafe_offset=0].med_g.append(g_val)
        s[unsafe_offset=0].med_grid_idx.append(Int32(len(s[unsafe_offset=0].grid_nx)))
        s[unsafe_offset=0].med_nvdb_idx.append(Int32(-1))
        s[unsafe_offset=0].med_nvdb_temp_idx.append(Int32(-1))
        s[unsafe_offset=0].med_le_scale.append(Float32(0)); s[unsafe_offset=0].med_temp_offset.append(Float32(0)); s[unsafe_offset=0].med_temp_scale.append(Float32(1))
        s[unsafe_offset=0].med_is_sss.append(Int32(0))

        s[unsafe_offset=0].grid_nx.append(g_nx); s[unsafe_offset=0].grid_ny.append(g_ny); s[unsafe_offset=0].grid_nz.append(g_nz)
        s[unsafe_offset=0].grid_p0.append(g_p0.r); s[unsafe_offset=0].grid_p0.append(g_p0.g); s[unsafe_offset=0].grid_p0.append(g_p0.b)
        s[unsafe_offset=0].grid_p1.append(g_p1.r); s[unsafe_offset=0].grid_p1.append(g_p1.g); s[unsafe_offset=0].grid_p1.append(g_p1.b)
        for ci in range(16):
            s[unsafe_offset=0].grid_ctm.append(s[unsafe_offset=0].ctm[ci])
        s[unsafe_offset=0].grid_density_base.append(Int32(len(s[unsafe_offset=0].grid_density)))
        var expected_n = Int(g_nx) * Int(g_ny) * Int(g_nz)
        var copy_n = min(len(g_density), expected_n) if expected_n > 0 else len(g_density)
        for di in range(copy_n):
            s[unsafe_offset=0].grid_density.append(g_density[di])
        # Pad with zeros if the file had fewer values than nx*ny*nz declared
        # (shouldn't happen for well-formed scenes, but keeps indexing safe).
        for _ in range(copy_n, expected_n):
            s[unsafe_offset=0].grid_density.append(Float32(0))
    elif is_cloud:
        # PBRT-v4's procedural Perlin-noise CloudMedium. No baked asset file
        # (unlike "nanovdb") -- density is a live noise function of world
        # position, see noise.mojo's cloud_density (ported line-for-line
        # from real pbrt source, not reconstructed from memory). Baked HERE,
        # at parse time, into an ordinary dense grid -- i.e. this reuses the
        # exact "uniformgrid" branch just above verbatim (same grid_*
        # arrays, same med_grid_idx indexing), just with the density array
        # populated by evaluating cloud_density at each voxel center instead
        # of being read from the scene file. That means every downstream
        # consumer (delta tracking, local majorants, the GPU upload path,
        # NEE ratio tracking) needs zero changes: they already only know
        # "dense grid with a density array", not how it was produced.
        #
        # PBRT-v4 defaults sigma_a/sigma_s to ConstantSpectrum(1) when
        # unspecified, same as GridMedium/NanoVDBMedium above.
        var c_density = params.get_float("density", Float32(1))
        var c_wispiness = params.get_float("wispiness", Float32(1))
        var c_frequency = params.get_float("frequency", Float32(5))
        var sa_eff_c = sa if sa_set else RGB(Float32(1))
        var ss_eff_c = ss if ss_set else RGB(Float32(1))
        var name_str_c = String(unsafe_from_utf8_ptr=name_buf.as_imm())
        s[unsafe_offset=0].med_names.append(name_str_c)
        s[unsafe_offset=0].med_sa.append(sa_eff_c.r * scale); s[unsafe_offset=0].med_sa.append(sa_eff_c.g * scale); s[unsafe_offset=0].med_sa.append(sa_eff_c.b * scale)
        s[unsafe_offset=0].med_ss.append(ss_eff_c.r * scale); s[unsafe_offset=0].med_ss.append(ss_eff_c.g * scale); s[unsafe_offset=0].med_ss.append(ss_eff_c.b * scale)
        s[unsafe_offset=0].med_g.append(g_val)
        s[unsafe_offset=0].med_grid_idx.append(Int32(len(s[unsafe_offset=0].grid_nx)))
        s[unsafe_offset=0].med_nvdb_idx.append(Int32(-1))
        s[unsafe_offset=0].med_nvdb_temp_idx.append(Int32(-1))
        s[unsafe_offset=0].med_le_scale.append(Float32(0)); s[unsafe_offset=0].med_temp_offset.append(Float32(0)); s[unsafe_offset=0].med_temp_scale.append(Float32(1))
        s[unsafe_offset=0].med_is_sss.append(Int32(0))

        s[unsafe_offset=0].grid_nx.append(Int32(CLOUD_BAKE_RES)); s[unsafe_offset=0].grid_ny.append(Int32(CLOUD_BAKE_RES)); s[unsafe_offset=0].grid_nz.append(Int32(CLOUD_BAKE_RES))
        s[unsafe_offset=0].grid_p0.append(g_p0.r); s[unsafe_offset=0].grid_p0.append(g_p0.g); s[unsafe_offset=0].grid_p0.append(g_p0.b)
        s[unsafe_offset=0].grid_p1.append(g_p1.r); s[unsafe_offset=0].grid_p1.append(g_p1.g); s[unsafe_offset=0].grid_p1.append(g_p1.b)
        for ci in range(16):
            s[unsafe_offset=0].grid_ctm.append(s[unsafe_offset=0].ctm[ci])
        s[unsafe_offset=0].grid_density_base.append(Int32(len(s[unsafe_offset=0].grid_density)))

        # CORRECTED 2026-09-10 (second pass): the "auto-size p0/p1 to the
        # enclosing shape's AABB" heuristic below (formerly gated on
        # `has_explicit_bounds`, now removed) was itself wrong, verified
        # against real pbrt source (media.h). pbrt's CloudMedium::Density(p)
        # never references `bounds` in its body -- bounds exists PURELY to
        # gate SampleRay's ray-medium overlap test. A ray segment outside
        # [p0,p1] finds an EMPTY majorant iterator and is treated as vacuum
        # -- Density() is simply never called there. So when a scene omits
        # p0/p1 (as clouds.pbrt does), pbrt's own default of a 1-unit box
        # `(0,0,0)-(1,1,1)` is NOT "most of a several-unit medium clipped to
        # zero density" (the previous framing) -- it is pbrt's actual,
        # intended behavior: the cloud is a small puffy region sitting in
        # one corner of whatever larger shape (here, a radius-1 sphere)
        # marks the medium interface, with the rest of that shape's volume
        # being real vacuum. Verified directly against clouds.pbrt: no
        # transform between WorldBegin and MakeNamedMedium "c", so the
        # medium's own default box IS world-space [0,1]^3 -- entirely
        # inside the sphere (centered (.5,.5,.5), radius 1), occupying only
        # ~24% of its volume.
        #
        # Expanding the baked box to the sphere's AABB [-.5,1.5]^3 (8x the
        # volume) evaluated cloud_density() far outside the altitude
        # falloff's intended y in [0,1] range. For y<0 specifically, the
        # additive base-pad term `2*max(0, 0.5-p.y)` exceeds 1 and clamps
        # to full saturation (density=1, zero noise variation) across the
        # ENTIRE y<0 half of the baked volume -- a large solid-opaque
        # region with no structure at all, which is what was reading as
        # "low contrast" (StdDev ~0.09 vs real pbrt's ~0.24 on this scene).
        #
        # Fix: just bake into [p0,p1] directly, exactly as given (pbrt's
        # own defaults if the scene omits them) -- matching pbrt exactly,
        # same as the sibling "uniformgrid" branch just above already does
        # for its own p0/p1. No shape-AABB inference, no deferred/pending
        # bake. `grid_cloud_pending` and `_resolve_pending_cloud_grid`
        # become permanently dead (every grid_cloud_pending entry is now
        # always 0) -- left in place rather than deleted, since
        # _resolve_pending_cloud_grid's own early-return on pending==0
        # already makes every call a safe no-op, and removing the dead
        # code is a separate, lower-risk cleanup than this fix.
        s[unsafe_offset=0].grid_cloud_pending.append(Int32(0))
        s[unsafe_offset=0].grid_cloud_density.append(Float32(0)); s[unsafe_offset=0].grid_cloud_wispiness.append(Float32(0)); s[unsafe_offset=0].grid_cloud_frequency.append(Float32(0))
        # Voxel centers at half-integer offsets within [p0,p1] -- matches
        # grid_sample_density's own half-texel convention (geometry.mojo),
        # so the trilinear reconstruction of this baked grid lands exactly
        # where cloud_density was evaluated, not off by half a cell.
        var perm = _perlin_perm_table()
        var ext_x = g_p1.r - g_p0.r
        var ext_y = g_p1.g - g_p0.g
        var ext_z = g_p1.b - g_p0.b
        var inv_res = Float32(1.0) / Float32(CLOUD_BAKE_RES)
        for zi in range(CLOUD_BAKE_RES):
            var pz = g_p0.b + ext_z * (Float32(zi) + Float32(0.5)) * inv_res
            for yi in range(CLOUD_BAKE_RES):
                var py = g_p0.g + ext_y * (Float32(yi) + Float32(0.5)) * inv_res
                for xi in range(CLOUD_BAKE_RES):
                    var px = g_p0.r + ext_x * (Float32(xi) + Float32(0.5)) * inv_res
                    var dv = cloud_density(perm, px, py, pz, c_frequency, c_wispiness, c_density)
                    s[unsafe_offset=0].grid_density.append(dv)
    elif is_nvdb:
        # PBRT-v4's NanoVDBMedium ALSO defaults sigma_a/sigma_s to
        # ConstantSpectrum(1) when unspecified (media.cpp), same as
        # GridMedium above -- see that branch's comment.
        var sa_eff_v = sa if sa_set else RGB(Float32(1))
        var ss_eff_v = ss if ss_set else RGB(Float32(1))
        var name_str = String(unsafe_from_utf8_ptr=name_buf.as_imm())
        s[unsafe_offset=0].med_names.append(name_str)
        s[unsafe_offset=0].med_sa.append(sa_eff_v.r * scale); s[unsafe_offset=0].med_sa.append(sa_eff_v.g * scale); s[unsafe_offset=0].med_sa.append(sa_eff_v.b * scale)
        s[unsafe_offset=0].med_ss.append(ss_eff_v.r * scale); s[unsafe_offset=0].med_ss.append(ss_eff_v.g * scale); s[unsafe_offset=0].med_ss.append(ss_eff_v.b * scale)
        s[unsafe_offset=0].med_g.append(g_val)
        s[unsafe_offset=0].med_grid_idx.append(Int32(-1))
        s[unsafe_offset=0].med_nvdb_idx.append(Int32(len(s[unsafe_offset=0].nvdb_filenames)))

        # The actual .nvdb file is loaded later, at finalize_scene time (the
        # C bridge call needs a real file path, and this is the only place
        # that already resolves scene-relative paths against s[0].scene_dir
        # -- do that resolution here, at parse time, same as every other
        # filename param, but defer the actual load).
        var nvdb_rel = params.get_string("filename", "")
        var nvdb_full = scene_path(s[unsafe_offset=0].scene_dir, nvdb_rel, "NanoVDB medium")
        var density_name = params.get_string("densityname", "density")
        s[unsafe_offset=0].nvdb_filenames.append(nvdb_full)
        s[unsafe_offset=0].nvdb_gridnames.append(density_name)
        for ci in range(16):
            s[unsafe_offset=0].nvdb_ctm.append(s[unsafe_offset=0].ctm[ci])

        # Emissive volume (pbrt NanoVDBMedium): a SECOND grid, "temperature",
        # in the SAME file. Always registered -- if the file has no such grid
        # the load simply yields an empty grid whose index bbox rejects every
        # lookup, so Le evaluates to 0 and the medium is non-emissive with no
        # special-casing anywhere downstream. "temperatureoffset" falls back to
        # "temperaturecutoff", matching pbrt's own parameter aliasing.
        var le_scale = params.get_float("Lescale", Float32(1))
        var temp_cut = params.get_float("temperaturecutoff", Float32(0))
        var temp_off = params.get_float("temperatureoffset", temp_cut)
        var temp_scl = params.get_float("temperaturescale", Float32(1))
        var temp_name = params.get_string("temperaturename", "temperature")
        s[unsafe_offset=0].med_nvdb_temp_idx.append(Int32(len(s[unsafe_offset=0].nvdb_filenames)))
        s[unsafe_offset=0].med_le_scale.append(le_scale)
        s[unsafe_offset=0].med_temp_offset.append(temp_off)
        s[unsafe_offset=0].med_temp_scale.append(temp_scl)
        s[unsafe_offset=0].med_is_sss.append(Int32(0))
        s[unsafe_offset=0].nvdb_filenames.append(nvdb_full)
        s[unsafe_offset=0].nvdb_gridnames.append(temp_name)
        for ci in range(16):
            s[unsafe_offset=0].nvdb_ctm.append(s[unsafe_offset=0].ctm[ci])
    else:
        # Unsupported medium type. This branch used not to exist, so an
        # unrecognised type appended NOTHING to med_names -- lookup_medium
        # then returned -1 and the MediumInterface bound to no medium at
        # all, silently -- `clouds.pbrt` (type "cloud") used to hit exactly
        # this (now fixed, see the is_cloud branch above): a bare
        # null-material sphere you see straight through, no cloud, no
        # warning. Same defect class as the .spd/.ply.gz/scale-texture
        # drops -- parsed, recognised as "not mine", and discarded without
        # a word.
        var bad_name = String(unsafe_from_utf8_ptr=name_buf.as_imm())
        warn_unsupported_in("medium type", type_str, "medium", bad_name,
                            "it is DROPPED, so any MediumInterface naming it renders as empty space",
                            "homogeneous, uniformgrid, nanovdb, cloud")
    name_buf.unsafe_free()

def lookup_medium(s: Pointer[SceneParseState, MutUntrackedOrigin],
                  name: Pointer[UInt8, MutUntrackedOrigin]) -> Int32:
    if name[unsafe_offset=0] == UInt8(0):
        return Int32(-1)
    var name_str = String(unsafe_from_utf8_ptr=name.as_imm())
    for i in range(len(s[unsafe_offset=0].med_names)):
        if s[unsafe_offset=0].med_names[i] == name_str:
            return Int32(i)
    return Int32(-1)

def handle_medium_interface(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                            s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var inside_buf  = unsafe_alloc[UInt8](64)
    var outside_buf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, inside_buf, 64)
    _ = scanner_parse_quoted_string(handle, outside_buf, 64)
    s[unsafe_offset=0].cur_attr.inside_medium  = lookup_medium(s, inside_buf)
    s[unsafe_offset=0].cur_attr.outside_medium = lookup_medium(s, outside_buf)
    inside_buf.unsafe_free(); outside_buf.unsafe_free()

# ── Shape handlers ────────────────────────────────────────────────────────────

def handle_sphere_shape(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                             s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var params = _psc_collect_params(handle)
    var radius = params.get_float("radius", Float32(1.0))

    var cx = s[unsafe_offset=0].ctm[12]
    var cy = s[unsafe_offset=0].ctm[13]
    var cz = s[unsafe_offset=0].ctm[14]
    var sx = sqrt(s[unsafe_offset=0].ctm[0]*s[unsafe_offset=0].ctm[0] + s[unsafe_offset=0].ctm[1]*s[unsafe_offset=0].ctm[1] + s[unsafe_offset=0].ctm[2]*s[unsafe_offset=0].ctm[2])
    if sx < Float32(1e-6): sx = Float32(1.0)
    radius *= sx
    s[unsafe_offset=0].spheres_cx.append(cx)
    s[unsafe_offset=0].spheres_cy.append(cy)
    s[unsafe_offset=0].spheres_cz.append(cz)
    s[unsafe_offset=0].spheres_r.append(radius)
    s[unsafe_offset=0].spheres_mat.append(s[unsafe_offset=0].cur_attr.mat_idx)
    s[unsafe_offset=0].spheres_inside_med.append(s[unsafe_offset=0].cur_attr.inside_medium)
    s[unsafe_offset=0].spheres_motion.append(Int32(-1))

    # If this sphere is the inside boundary of a "cloud" medium whose scene
    # file never gave it explicit p0/p1 bounds, size the medium's baked
    # density grid to this sphere's own world AABB now that we know it --
    # see _resolve_pending_cloud_grid's docstring. Only the FIRST shape
    # found using a given pending cloud medium resolves it (documented
    # scope: multiple shapes sharing one unbounded cloud medium is not
    # handled -- rare, and each would want its own bounds anyway).
    var inside_idx = s[unsafe_offset=0].cur_attr.inside_medium
    if inside_idx >= Int32(0) and Int(inside_idx) < len(s[unsafe_offset=0].med_grid_idx):
        var g_idx = s[unsafe_offset=0].med_grid_idx[Int(inside_idx)]
        if g_idx >= Int32(0):
            _resolve_pending_cloud_grid(s, g_idx,
                cx - radius, cy - radius, cz - radius,
                cx + radius, cy + radius, cz + radius)
    s[unsafe_offset=0].spheres_outside_med.append(s[unsafe_offset=0].cur_attr.outside_medium)
    s[unsafe_offset=0].spheres_al.append(s[unsafe_offset=0].cur_attr.is_alight)
    s[unsafe_offset=0].spheres_rgb.append(s[unsafe_offset=0].cur_attr.al_rgb)

def _resolve_pending_cloud_grid(
    s: Pointer[SceneParseState, MutUntrackedOrigin], grid_idx: Int32,
    min_x: Float32, min_y: Float32, min_z: Float32,
    max_x: Float32, max_y: Float32, max_z: Float32,
):
    """Rebakes a "cloud" medium's density grid (see handle_named_medium's
    is_cloud branch) once the first shape using it as an inside-interface is
    known, sizing p0/p1 to that shape's world AABB instead of the synthetic
    default -- called from handle_sphere_shape et al. No-op if grid_idx is
    invalid or this grid isn't a pending cloud (already resolved, or never
    was one -- e.g. a plain "uniformgrid" medium)."""
    if grid_idx < Int32(0) or Int(grid_idx) >= len(s[unsafe_offset=0].grid_cloud_pending):
        return
    var gi = Int(grid_idx)
    if s[unsafe_offset=0].grid_cloud_pending[gi] == Int32(0):
        return
    s[unsafe_offset=0].grid_cloud_pending[gi] = Int32(0)
    s[unsafe_offset=0].grid_p0[gi * 3 + 0] = min_x; s[unsafe_offset=0].grid_p0[gi * 3 + 1] = min_y; s[unsafe_offset=0].grid_p0[gi * 3 + 2] = min_z
    s[unsafe_offset=0].grid_p1[gi * 3 + 0] = max_x; s[unsafe_offset=0].grid_p1[gi * 3 + 1] = max_y; s[unsafe_offset=0].grid_p1[gi * 3 + 2] = max_z

    var c_density = s[unsafe_offset=0].grid_cloud_density[gi]
    var c_wispiness = s[unsafe_offset=0].grid_cloud_wispiness[gi]
    var c_frequency = s[unsafe_offset=0].grid_cloud_frequency[gi]
    var perm = _perlin_perm_table()
    var ext_x = max_x - min_x
    var ext_y = max_y - min_y
    var ext_z = max_z - min_z
    var inv_res = Float32(1.0) / Float32(CLOUD_BAKE_RES)
    var base = Int(s[unsafe_offset=0].grid_density_base[gi])
    var idx = base
    for zi in range(CLOUD_BAKE_RES):
        var pz = min_z + ext_z * (Float32(zi) + Float32(0.5)) * inv_res
        for yi in range(CLOUD_BAKE_RES):
            var py = min_y + ext_y * (Float32(yi) + Float32(0.5)) * inv_res
            for xi in range(CLOUD_BAKE_RES):
                var px = min_x + ext_x * (Float32(xi) + Float32(0.5)) * inv_res
                var dv = cloud_density(perm, px, py, pz, c_frequency, c_wispiness, c_density)
                s[unsafe_offset=0].grid_density[idx] = dv
                idx += 1

comptime DISK_TESSELLATION_SEGMENTS: Int = 32

def handle_disk_shape(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                           s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """PBRT `Shape "disk"`: not a native primitive here (unlike sphere) --
    tessellated into a triangle mesh at parse time and handed to the
    existing trianglemesh machinery (BVH, area-light NEE/ReSTIR, GPU, ...)
    via store_mesh, mirroring loopsubdiv's approach above. A disk lies in
    the OBJECT-SPACE z=height plane, an annulus from innerradius to radius
    swept from phi=0 to phimax (degrees, pbrt convention) -- store_mesh
    applies the CTM, so all of this stays in that local frame.

    Tessellated as an EVEN angular fan (innerradius==0, the common case for
    a light fixture) or an even angular strip (innerradius>0) so every
    triangle spans an equal angular wedge and therefore has equal area by
    construction -- this matters because _sample_light_point_and_normal
    (shading.mojo) picks a UNIFORM RANDOM TRIANGLE, not area-weighted, when
    sampling a mesh light; equal-area triangles make that sampling correctly
    uniform-over-surface-area (see project_pbrt_disk_shape_missing /
    project_restir_migration memory for how a non-uniform tessellation
    would silently bias NEE/ReSTIR toward whichever triangles happen to be
    larger). The two triangles WITHIN one annulus strip quad can still
    differ slightly in area from each other (a trapezoid split on the
    diagonal) -- a minor known residual for the innerradius>0 case, not
    worth a fancier non-uniform-strip tessellation to fully equalize.

    Winding is chosen so the un-reversed normal faces OBJECT-SPACE +z,
    matching pbrt's own disk convention; store_mesh's existing
    reverse_orient handling (from `ReverseOrientation`) applies on top,
    exactly as it does for an ordinary "trianglemesh" shape."""
    var params = _psc_collect_params(handle)
    var radius = params.get_float("radius", Float32(1.0))
    var inner_radius = params.get_float("innerradius", Float32(0.0))
    var height = params.get_float("height", Float32(0.0))
    var phimax_deg = params.get_float("phimax", Float32(360.0))
    if phimax_deg > Float32(360.0):
        phimax_deg = Float32(360.0)
    if phimax_deg <= Float32(0.0) or radius <= Float32(0.0) or inner_radius < Float32(0.0) or inner_radius >= radius:
        return

    from std.math import sin as _sin, cos as _cos
    var phimax = phimax_deg * (PI / Float32(180.0))
    comptime n = DISK_TESSELLATION_SEGMENTS

    var pts = List[Float32]()
    var idx = List[Int32]()

    if inner_radius <= Float32(1e-8):
        # Full disk (or pie slice if phimax < 360): a fan from the center.
        pts.append(Float32(0.0)); pts.append(Float32(0.0)); pts.append(height)
        for i in range(n + 1):
            var phi = phimax * Float32(i) / Float32(n)
            pts.append(radius * _cos(phi)); pts.append(radius * _sin(phi)); pts.append(height)
        for i in range(n):
            idx.append(Int32(0)); idx.append(Int32(i + 1)); idx.append(Int32(i + 2))
    else:
        # Annulus: a strip of quads between the inner and outer rings.
        for i in range(n + 1):
            var phi = phimax * Float32(i) / Float32(n)
            pts.append(inner_radius * _cos(phi)); pts.append(inner_radius * _sin(phi)); pts.append(height)
        for i in range(n + 1):
            var phi = phimax * Float32(i) / Float32(n)
            pts.append(radius * _cos(phi)); pts.append(radius * _sin(phi)); pts.append(height)
        var outer0 = Int32(n + 1)
        for i in range(n):
            var in_i = Int32(i); var in_i1 = Int32(i + 1)
            var out_i = outer0 + Int32(i); var out_i1 = outer0 + Int32(i + 1)
            idx.append(in_i); idx.append(out_i); idx.append(out_i1)
            idx.append(in_i); idx.append(out_i1); idx.append(in_i1)

    var n_verts = Int32(len(pts) // 3)
    var n_tris = Int32(len(idx) // 3)
    store_mesh(s, pts.unsafe_ptr(), idx.unsafe_ptr(), n_verts, n_tris)

def handle_bilinearmesh_shape(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                               s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """PBRT `Shape "bilinearmesh"`: one or more planar-quad patches given as
    "point3 P" (+ optional "integer indices", 4 per patch; pbrt's own
    default when omitted and len(P)==4 is a single patch {0,1,2,3} -- see
    pbrt-v4 BilinearPatch::CreateMesh). Each patch's 4 control points are in
    pbrt's (p00, p10, p01, p11) convention -- verified against
    ~/src/pbrt-v4/src/pbrt/shapes.cpp's BilinearPatch::NormalBounds
    (v[0]=p00, v[1]=p10, v[2]=p01, v[3]=p11; n00 = cross(p10-p00, p01-p00)).

    gonzales has no native bilinear-patch primitive (and the general
    doubly-ruled surface is curved for a non-planar quad, which the
    triangle-fan approximation below does not reproduce) -- but every known
    use in the corpus (sportscar's area-light emitter planes) is a flat
    quad, where two triangles are exact, not an approximation. Tessellated
    into a mesh at parse time exactly like disk/loopsubdiv above, so it goes
    through store_mesh and gets full trianglemesh machinery (BVH, area-light
    NEE/ReSTIR, GPU, ...) for free.

    Winding (p00, p10, p01) / (p10, p11, p01) matches pbrt's own outward
    normal at corner (0,0) -- both triangles share that same winding sense,
    so a planar quad's normal is uniform across the tessellation."""
    var params = _psc_collect_params(handle)
    var p = params.take_floats("P")
    var indices = params.take_ints("indices")
    var n_pts = Int32(len(p) // 3)

    if len(indices) == 0:
        if n_pts == Int32(4):
            indices.append(Int32(0)); indices.append(Int32(1))
            indices.append(Int32(2)); indices.append(Int32(3))
        else:
            print("Warning: Shape \"bilinearmesh\" with no \"integer indices\" needs exactly 4 points per pbrt's own single-patch default; got", n_pts, "-- shape dropped.")
            return
    elif len(indices) % 4 != 0:
        print("Warning: Shape \"bilinearmesh\" \"integer indices\" length", len(indices), "is not a multiple of 4 -- shape dropped.")
        return

    var n_patches = len(indices) // 4
    var idx = List[Int32]()
    for patch in range(n_patches):
        var i00 = indices[patch * 4 + 0]
        var i10 = indices[patch * 4 + 1]
        var i01 = indices[patch * 4 + 2]
        var i11 = indices[patch * 4 + 3]
        if i00 >= n_pts or i10 >= n_pts or i01 >= n_pts or i11 >= n_pts or i00 < 0 or i10 < 0 or i01 < 0 or i11 < 0:
            print("Warning: Shape \"bilinearmesh\" patch", patch, "indexes past the end of \"P\" -- shape dropped.")
            return
        idx.append(i00); idx.append(i10); idx.append(i01)
        idx.append(i10); idx.append(i11); idx.append(i01)

    var n_tris = Int32(len(idx) // 3)
    store_mesh(s, p.unsafe_ptr(), idx.unsafe_ptr(), n_pts, n_tris)
    _psc_apply_shape_alpha(s, params)
    var uv = params.take_floats("uv")
    if len(uv) == 0 and n_pts == Int32(4):
        uv = [Float32(0), 0, 1, 0, 0, 1, 1, 1]   # pbrt's single patch: p00, p10, p01, p11
    if len(uv) >= Int(n_pts) * 2:
        for ui in range(Int(n_pts) * 2):
            s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1].uvs.append(uv[ui])

def _psc_apply_shape_alpha(s: Pointer[SceneParseState, MutUntrackedOrigin],
                           params: ParameterDictionary):
    """Attach a shape's `"texture alpha"` / `"float alpha"` cut-out to the
    mesh store_mesh just appended. Unimplemented until 2026-09-24, which left
    every leaf card opaque: barcelona-pavilion's birch and lime canopies read
    0.79 of pbrt, and matched it to 0.999 once pbrt's own alpha lines were
    deleted from the scene."""
    ref ma = s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1]
    var tex_name = params.get_string("alpha", "")
    if tex_name == "":
        ma.alpha_const = params.get_float("alpha", Float32(1.0))
        return
    # Latest definition wins, as with every named texture.
    var file = String("")
    var ti = len(s[unsafe_offset=0].tex_names) - 1
    while ti >= 0:
        if s[unsafe_offset=0].tex_names[ti] == tex_name:
            file = s[unsafe_offset=0].tex_files[ti]
            break
        ti -= 1
    if file == "":
        warn_unsupported("alpha texture", tex_name,
                         "only an imagemap can cut out a shape, so it renders opaque", "imagemap")
        return
    var aff = _imagemap_affine(s, ti)
    var srgb = file.endswith(".png") or file.endswith(".PNG")   # pbrt decodes an 8-bit png float texture as sRGB
    ma.alpha_mask = psc_alpha_mask(s, file, aff.scale.r, aff.bias.r, srgb)

def psc_alpha_mask(s: Pointer[SceneParseState, MutUntrackedOrigin], file: String, k: Float32, b: Float32, srgb: Bool) -> Int32:
    """Index of the alpha mask of an image (alpha = b + k * texel), loaded once; -1 if it cannot be read."""
    var key = file + "|" + String(k) + "|" + String(b)
    for mi in range(len(s[unsafe_offset=0].alpha_mask_files)):
        if s[unsafe_offset=0].alpha_mask_files[mi] == key:
            return Int32(mi)
    var idx = Int32(-1)
    var data = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](1)
    var wh = unsafe_alloc[Int32](2)
    var flen = file.byte_length()
    var fname = unsafe_alloc[UInt8](flen + 1)
    for ci in range(flen): fname[unsafe_offset=ci] = file.unsafe_ptr()[unsafe_offset=ci]
    fname[unsafe_offset=flen] = UInt8(0)
    var ok = external_call["load_alpha_mask", Int32,
        Pointer[UInt8, MutUntrackedOrigin], Pointer[Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin],
        Pointer[Int32, MutUntrackedOrigin], Pointer[Int32, MutUntrackedOrigin]](
        fname, data, wh, wh.unsafe_offset(1))
    fname.unsafe_free()
    if ok != Int32(0):
        var lut = Array[UInt8, 256](fill=UInt8(0))
        for v in range(256):
            var a = Float32(v) / Float32(255)
            a = min(max(b + k * (_srgb_to_linear(a) if srgb else a), Float32(0)), Float32(1))   # pbrt "scale"/"invert"
            lut[v] = UInt8(Int(a * Float32(255) + Float32(0.5)))
        var px = data[unsafe_offset=0]
        for i in range(Int(wh[unsafe_offset=0]) * Int(wh[unsafe_offset=1])):
            px[unsafe_offset=i] = lut[Int(px[unsafe_offset=i])]
        idx = Int32(len(s[unsafe_offset=0].alpha_mask_files))
        s[unsafe_offset=0].alpha_mask_files.append(key)
        s[unsafe_offset=0].alpha_mask_data.append(data[unsafe_offset=0])
        s[unsafe_offset=0].alpha_mask_w.append(wh[unsafe_offset=0])
        s[unsafe_offset=0].alpha_mask_h.append(wh[unsafe_offset=1])
    else:
        print("Warning: could not load alpha texture", file, "-- the shape renders opaque")
    data.unsafe_free(); wh.unsafe_free()
    return idx

def handle_shape(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                     s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var shape_type = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, shape_type, 64)

    var is_tri = _psc_streq(shape_type, "trianglemesh")
    var is_ply = _psc_streq(shape_type, "plymesh")
    var is_curve = _psc_streq(shape_type, "curve")
    var is_sphere = _psc_streq(shape_type, "sphere")
    var is_loopsubdiv = _psc_streq(shape_type, "loopsubdiv")
    var is_disk = _psc_streq(shape_type, "disk")
    var is_bilinearmesh = _psc_streq(shape_type, "bilinearmesh")
    var shape_type_name = String(unsafe_from_utf8_ptr=shape_type.as_imm())
    shape_type.unsafe_free()

    if is_disk:
        # Tessellated into a mesh (handle_disk_shape above), so it goes
        # through store_mesh exactly like trianglemesh/loopsubdiv --
        # already usable inside ObjectBegin/ObjectEnd instancing templates,
        # no object_depth restriction needed (unlike curve/sphere above,
        # which are native, uninstanced primitives).
        handle_disk_shape(handle, s)
        return

    if is_bilinearmesh:
        # Tessellated into a mesh (handle_bilinearmesh_shape above), same
        # store_mesh path as disk/loopsubdiv -- usable inside
        # ObjectBegin/ObjectEnd instancing templates.
        handle_bilinearmesh_shape(handle, s)
        return

    if is_curve:
        # Inside ObjectBegin/ObjectEnd the curves belong to the template (_psc_finish_object_def records
        # their range) and are reached only through its instances.
        handle_curve_shape(handle, s)
        return

    if is_sphere:
        if s[unsafe_offset=0].object_depth == 0:
            handle_sphere_shape(handle, s)
        else:
            # Same rationale as the curve case above — sphere instancing
            # inside ObjectBegin/ObjectEnd isn't supported yet.
            _psc_skip_params(handle)
        return

    if is_loopsubdiv:
        # Task #159: coarse control mesh ("point3 P" + "integer indices") +
        # "integer levels" subdivision count -- see _loopsubdiv_tessellate
        # above. pbrt's own default when "levels" is omitted is 3.
        var ls_params = _psc_collect_params(handle)
        var levels = Int32(ls_params.get_int("levels", 3))
        var p_ctrl = ls_params.take_floats("P")
        var i_ctrl = ls_params.take_ints("indices")
        var n_ctrl_verts = Int32(len(p_ctrl) // 3)
        var n_ctrl_tris = Int32(len(i_ctrl) // 3)
        if n_ctrl_verts <= 0 or n_ctrl_tris <= 0:
            return
        var fin = _loopsubdiv_tessellate(p_ctrl^, i_ctrl^, levels)
        var fin_p = fin[0].copy()
        var fin_i = fin[1].copy()
        var n_verts = Int32(len(fin_p) // 3)
        var n_tris = Int32(len(fin_i) // 3)
        store_mesh(s, fin_p.unsafe_ptr(), fin_i.unsafe_ptr(), n_verts, n_tris)
        _psc_apply_shape_alpha(s, ls_params)
        return

    if not is_tri and not is_ply:
        # Every shape this parser knows returned above, so this one is
        # unknown. It used to be skipped without a word, which is the silent
        # drop this codebase keeps paying for: the geometry is simply absent
        # from an otherwise plausible image.
        warn_unsupported("shape type", shape_type_name, "the shape is skipped, leaving a hole in the scene",
                         "trianglemesh, plymesh, loopsubdiv, disk, bilinearmesh, sphere, curve")
        _psc_skip_params(handle)
        return

    if is_ply:
        # The only scene-directive param this branch reads is "filename" --
        # the bulk vertex/index/uv/normal data comes from load_ply() parsing
        # a SEPARATE .ply file, not the pbrt token stream, so there's no
        # bulk-array risk going through the generic dictionary here (unlike
        # the trianglemesh "P"/"indices"/"uv" scan below, which stays on its
        # existing dynamic-growth scratch buffers).
        var params = _psc_collect_params(handle)
        var ply_filename_str = params.get_string("filename", "")

        var full_path = unsafe_alloc[UInt8](PSC_FILE_MAX * 2)
        var ply_path = scene_path(s[unsafe_offset=0].scene_dir, ply_filename_str, "PLY mesh")
        var fn_bytes = ply_path.unsafe_ptr()
        var fn_len = ply_path.byte_length()
        var fn_i = 0
        while fn_i < fn_len and fn_i < PSC_FILE_MAX * 2 - 1:
            full_path[unsafe_offset=fn_i] = fn_bytes[unsafe_offset=fn_i]
            fn_i += 1
        full_path[unsafe_offset=fn_i] = UInt8(0)

        var ply_pts     = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](1)
        var ply_nv      = unsafe_alloc[Int32](1)
        var ply_idx     = unsafe_alloc[Pointer[Int32, MutUntrackedOrigin]](1)
        var ply_nt      = unsafe_alloc[Int32](1)
        var ply_uvs     = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](1)
        var ply_has_uvs = unsafe_alloc[Int32](1)
        var ply_nrm     = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](1)
        var ply_has_nrm = unsafe_alloc[Int32](1)
        var ply_fid     = unsafe_alloc[Pointer[Int32, MutUntrackedOrigin]](1)
        ply_fid[unsafe_offset=0] = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        var cur_mi = Int(s[unsafe_offset=0].cur_attr.mat_idx)
        var want_fid = cur_mi >= 0 and cur_mi < len(s[unsafe_offset=0].named_materials) and s[unsafe_offset=0].named_materials[cur_mi].ptex_file.byte_length() > 0
        ply_uvs[unsafe_offset=0] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
        ply_has_uvs[unsafe_offset=0] = Int32(0)
        ply_nrm[unsafe_offset=0] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
        ply_has_nrm[unsafe_offset=0] = Int32(0)
        # For .ply.gz, use the decompressed .ply sibling (strip ".gz"),
        # auto-decompressing once if it isn't there yet. load_ply reads the
        # file raw and rejects anything whose first word isn't "ply", so
        # handing it gzip bytes fails outright -- pbrt-v4-scenes ships
        # ganesha, sssdragon and lte-orb's meshes gzipped, and without this
        # their geometry silently vanished from the render (the statue, the
        # dragon, three of lte-orb's four meshes). Mirrors the `.pbrt.gz`
        # include path below, which already decompresses this way.
        var fp_len = 0
        while full_path[unsafe_offset=fp_len] != UInt8(0): fp_len += 1
        var ends_gz = (fp_len >= 4 and
                       full_path[unsafe_offset=fp_len-3] == UInt8(46) and
                       full_path[unsafe_offset=fp_len-2] == UInt8(103) and
                       full_path[unsafe_offset=fp_len-1] == UInt8(122))
        var ok = Int32(0)
        var cache_i = -1 if (ends_gz or want_fid) else s[unsafe_offset=0].ply_cache[unsafe_offset=0].lookup(ply_path)
        if cache_i >= 0:
            ref pc = s[unsafe_offset=0].ply_cache[unsafe_offset=0]
            ply_pts[unsafe_offset=0] = pc.pts[unsafe_offset=cache_i]
            ply_nv[unsafe_offset=0] = pc.nv[unsafe_offset=cache_i]
            ply_idx[unsafe_offset=0] = pc.idx[unsafe_offset=cache_i]
            ply_nt[unsafe_offset=0] = pc.nt[unsafe_offset=cache_i]
            ply_has_uvs[unsafe_offset=0] = pc.has_uvs[unsafe_offset=cache_i]
            if pc.has_uvs[unsafe_offset=cache_i] != Int32(0):
                ply_uvs[unsafe_offset=0] = pc.uvs[unsafe_offset=cache_i]
            ply_has_nrm[unsafe_offset=0] = pc.has_nrm[unsafe_offset=cache_i]
            if pc.has_nrm[unsafe_offset=cache_i] != Int32(0):
                ply_nrm[unsafe_offset=0] = pc.nrm[unsafe_offset=cache_i]
            ok = Int32(1)
        if ends_gz:
            var ap = unsafe_alloc[UInt8](fp_len - 2)
            for ci in range(fp_len - 3): ap[unsafe_offset=ci] = full_path[unsafe_offset=ci]
            ap[unsafe_offset=fp_len - 3] = UInt8(0)
            var ap_str = String(unsafe_from_utf8_ptr=ap.as_imm())
            if not exists(ap_str):
                var gz_str = String(unsafe_from_utf8_ptr=full_path.as_imm())
                print("decompressing", gz_str, "(one-time, cached alongside it)")
                try:
                    _ = run("gzip -dk '" + gz_str + "'")
                except:
                    pass
                if not exists(ap_str):
                    print("PLY gunzip FAILED (is `gzip` installed?):", gz_str)
            ok = load_ply(ap, ply_pts, ply_nv, ply_idx, ply_nt, ply_uvs, ply_has_uvs, ply_nrm, ply_has_nrm, False, want_fid, ply_fid)
            ap.unsafe_free()
        if ok == 0:
            ok = load_ply(full_path, ply_pts, ply_nv, ply_idx, ply_nt, ply_uvs, ply_has_uvs, ply_nrm, ply_has_nrm, False, want_fid, ply_fid)
        if ok == 0:
            print("PLY load FAILED:", String(unsafe_from_utf8_ptr=full_path.as_imm()))
            full_path.unsafe_free()
            ply_pts.unsafe_free(); ply_nv.unsafe_free(); ply_idx.unsafe_free(); ply_nt.unsafe_free()
            ply_uvs.unsafe_free(); ply_has_uvs.unsafe_free(); ply_nrm.unsafe_free(); ply_has_nrm.unsafe_free(); ply_fid.unsafe_free()
            return
        full_path.unsafe_free()
        var nv = ply_nv[unsafe_offset=0]
        var nt = ply_nt[unsafe_offset=0]
        if nv <= 0 or nt <= 0:
            if cache_i >= 0:
                s[unsafe_offset=0].ply_cache[unsafe_offset=0].release(cache_i)
            else:
                ply_pts[unsafe_offset=0].unsafe_free(); ply_idx[unsafe_offset=0].unsafe_free()
                if ply_has_uvs[unsafe_offset=0] != 0:
                    ply_uvs[unsafe_offset=0].unsafe_free()
                if ply_has_nrm[unsafe_offset=0] != 0:
                    ply_nrm[unsafe_offset=0].unsafe_free()
            ply_pts.unsafe_free(); ply_nv.unsafe_free(); ply_idx.unsafe_free(); ply_nt.unsafe_free()
            ply_uvs.unsafe_free(); ply_has_uvs.unsafe_free(); ply_nrm.unsafe_free(); ply_has_nrm.unsafe_free(); ply_fid.unsafe_free()
            return
        var tmp_f2 = ply_pts[unsafe_offset=0]
        var tmp_i2 = ply_idx[unsafe_offset=0]
        store_mesh(s, tmp_f2, tmp_i2, nv, nt)
        if want_fid and Int(ply_fid[unsafe_offset=0]) != 0:
            var fid_ptr = ply_fid[unsafe_offset=0]
            ref fm = s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1]
            for fi in range(Int(nt)): fm.ptex_faces.append(fid_ptr[unsafe_offset=fi])
            fid_ptr.unsafe_free()
        _psc_apply_shape_alpha(s, params)
        if ply_has_uvs[unsafe_offset=0] != 0:
            var uv_ptr = ply_uvs[unsafe_offset=0]
            var n_uv_floats = Int(nv) * 2
            for uvi in range(n_uv_floats):
                s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1].uvs.append(uv_ptr[unsafe_offset=uvi])
            if cache_i < 0:
                uv_ptr.unsafe_free()
        if ply_has_nrm[unsafe_offset=0] != 0:
            var nrm_ptr = ply_nrm[unsafe_offset=0]
            var ctm_inv = unsafe_alloc[Float32](16)
            _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), ctm_inv)
            var nrm_world = unsafe_alloc[Float32](Int(nv) * 3)
            transform_normals(ctm_inv, nrm_ptr, nv, nrm_world)
            ref last_mesh = s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1]
            last_mesh.normals.reserve(Int(nv) * 3)
            var nsgn = Float32(-1.0) if s[unsafe_offset=0].cur_attr.reverse_orient else Float32(1.0)   # pbrt negates mesh normals under ReverseOrientation
            for ni in range(Int(nv)):
                var nx = nsgn * nrm_world[unsafe_offset=ni*3+0]; var ny = nsgn * nrm_world[unsafe_offset=ni*3+1]; var nz = nsgn * nrm_world[unsafe_offset=ni*3+2]
                var nlen = sqrt(nx*nx + ny*ny + nz*nz)
                if nlen > Float32(1e-12):
                    var inv = Float32(1.0) / nlen
                    nx *= inv; ny *= inv; nz *= inv
                last_mesh.normals.append(nx)
                last_mesh.normals.append(ny)
                last_mesh.normals.append(nz)
            nrm_world.unsafe_free(); ctm_inv.unsafe_free()
            if cache_i < 0:
                nrm_ptr.unsafe_free()
        apply_shape_displacement(s, params)
        apply_subdiv_displacement(s)
        if cache_i >= 0:
            s[unsafe_offset=0].ply_cache[unsafe_offset=0].release(cache_i)
        else:
            tmp_f2.unsafe_free(); tmp_i2.unsafe_free()
        ply_pts.unsafe_free(); ply_nv.unsafe_free(); ply_idx.unsafe_free(); ply_nt.unsafe_free()
        ply_uvs.unsafe_free(); ply_has_uvs.unsafe_free(); ply_nrm.unsafe_free(); ply_has_nrm.unsafe_free(); ply_fid.unsafe_free()
        return

    # take_floats/take_ints move each bulk array's buffer straight out of the
    # dictionary (List.pop, O(1), no copy) -- _psc_collect_params already
    # scanned "P"/"indices"/"uv" directly into each List's own backing
    # buffer sized to exactly what's needed, matching this branch's old
    # hand-rolled scratch-buffer cost with no extra copies. "uv"/"st" are
    # aliases for the same logical param; try "uv" first.
    var params = _psc_collect_params(handle)
    var p_list = params.take_floats("P")
    var i_list = params.take_ints("indices")
    var uv_list = params.take_floats("uv")
    if len(uv_list) == 0:
        uv_list = params.take_floats("st")
    var n_list = params.take_floats("N")
    var ptex_ids = params.take_ints("faceIndices")

    var n_verts = Int32(len(p_list) / 3)
    var n_tris  = Int32(len(i_list) / 3)

    if n_verts <= 0 or n_tris <= 0:
        return

    store_mesh(s, p_list.unsafe_ptr(), i_list.unsafe_ptr(), n_verts, n_tris)
    if Int32(len(ptex_ids)) == n_tris:
        ref pm = s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1]
        for pi in range(Int(n_tris)): pm.ptex_faces.append(Int32(ptex_ids[pi]))
    _psc_apply_shape_alpha(s, params)
    if Int32(len(uv_list)) >= n_verts * Int32(2):
        for ui in range(Int(n_verts) * 2):
            s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1].uvs.append(uv_list[ui])
    # "N" (per-vertex shading normals) -- same treatment plymesh already
    # gives its PLY-supplied normals: inverse-transpose CTM into world
    # space, then normalize. Dropping these (as this handler did) is not
    # merely a loss of smooth shading: a one-sided area light's facing test
    # consults them, and pbrt takes them as authoritative over the index
    # winding (Triangle::InteractionFromIntersection does
    # `n = FaceForward(n, ns)`). staircase2's big window emitter supplies
    # N = (1,0,0) against indices that wind to (-1,0,0), so with N dropped
    # it faced away from the room: rendered black where the reference shows
    # its full 4.575/3.591/1.550 radiance, and lit nothing through NEE.
    if Int32(len(n_list)) >= n_verts * Int32(3):
        var ctm_inv = unsafe_alloc[Float32](16)
        _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), ctm_inv)
        var nrm_world = unsafe_alloc[Float32](Int(n_verts) * 3)
        var nrm_src = unsafe_alloc[Float32](Int(n_verts) * 3)
        for ni in range(Int(n_verts) * 3): nrm_src[unsafe_offset=ni] = n_list[ni]
        transform_normals(ctm_inv, nrm_src, n_verts, nrm_world)
        nrm_src.unsafe_free()
        ref nm = s[unsafe_offset=0].meshes[len(s[unsafe_offset=0].meshes) - 1]
        nm.normals.reserve(Int(n_verts) * 3)
        var nsgn = Float32(-1.0) if s[unsafe_offset=0].cur_attr.reverse_orient else Float32(1.0)   # pbrt negates mesh normals under ReverseOrientation
        for ni in range(Int(n_verts)):
            var nx = nsgn * nrm_world[unsafe_offset=ni*3+0]; var ny = nsgn * nrm_world[unsafe_offset=ni*3+1]; var nz = nsgn * nrm_world[unsafe_offset=ni*3+2]
            var nlen = sqrt(nx*nx + ny*ny + nz*nz)
            if nlen > Float32(1e-12):
                var inv = Float32(1.0) / nlen
                nx *= inv; ny *= inv; nz *= inv
            nm.normals.append(nx)
            nm.normals.append(ny)
            nm.normals.append(nz)
        nrm_world.unsafe_free(); ctm_inv.unsafe_free()
    apply_shape_displacement(s, params)

# ── Texture handler ───────────────────────────────────────────────────────────

def _psc_get_float_or_rgb(params: ParameterDictionary, name: StringLiteral, default: RGB) -> RGB:
    """"value"/"tex1"/"tex2"-style texture params: a bare float replicates to
    all 3 channels, an rgb triple sets them independently -- same duality as
    material_builder.mojo's "eta" RGB-vs-scalar case, just without a
    named-string third form here."""
    var f = params.get_floats(name)
    if len(f) >= 3:
        return RGB(f[0], f[1], f[2])
    elif len(f) == 1:
        return RGB(f[0])
    return default

def _psc_get_sigma_or_rgb(params: ParameterDictionary, name: StringLiteral, default: RGB) -> RGB:
    """Medium "sigma_a"/"sigma_s" only -- NOT `_psc_get_float_or_rgb`'s
    texture-RGB duality, which this deliberately does not share (only 2
    call sites, both here).

    pbrt declares these `"spectrum sigma_a"`. `ParamValue` collapses every
    float-bearing pbrt type (float/rgb/spectrum-numeric-array/...) into one
    flat `floats` list with no surviving type tag (see its own docstring),
    so a bare `len(f)` count is the only signal left to tell an RGB TRIPLE
    (always exactly 3 floats: r, g, b) apart from a SPECTRUM NUMERIC ARRAY
    (an even, usually >3, count of alternating `wavelength value` pairs --
    e.g. `[200 .01 900 .01]` means sigma_a=.01 at both 200nm and 900nm, NOT
    the RGB triple (200, .01, 900)).

    Before this function existed, both medium call sites went through
    `_psc_get_float_or_rgb`, which has no spectrum case at all and read ANY
    `len(f) >= 3` as a bare RGB triple -- so `[200 .01 900 .01]` (4 floats)
    became `RGB(200, .01, 900)`: sigma_a in the R and B channels off by
    four orders of magnitude (200/900 instead of .01), sigma_t there
    (R/B ~200-900 vs the real ~10) making those channels essentially fully
    opaque at any real path length, while G alone carried sane values --
    exactly the washed-out, low-contrast "doesn't look right" a cloud
    medium using this exact spectrum form produced (`clouds.pbrt`'s
    "spectrum sigma_s"/"spectrum sigma_a"). The existing comment above this
    function's own call sites already claimed the intended behaviour was
    "mean of samples, replicated to all 3 channels" -- this makes the code
    match that stated intent, using only the VALUE half of each pair (the
    odd indices), not the wavelengths themselves."""
    var f = params.get_floats(name)
    var n = len(f)
    if n == 1:
        return RGB(f[0])
    if n == 3:
        return RGB(f[0], f[1], f[2])
    if n >= 4 and n % 2 == 0:
        var sum_v = Float32(0.0)
        var n_pairs = n // 2
        for i in range(n_pairs):
            sum_v += f[2 * i + 1]
        var mean_v = sum_v / Float32(n_pairs)
        return RGB(mean_v)
    return default

def handle_texture(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                       s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var tex_name = unsafe_alloc[UInt8](PSC_NAME_MAX)
    _ = scanner_parse_quoted_string(handle, tex_name, PSC_NAME_MAX)
    var tex_type = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, tex_type, 64)
    var tex_class = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, tex_class, 64)
    var name_str = String(unsafe_from_utf8_ptr=tex_name.as_imm())
    tex_name.unsafe_free()

    if _psc_streq(tex_class, "constant"):
        tex_type.unsafe_free(); tex_class.unsafe_free()
        var params = _psc_collect_params(handle)
        var crgb = _psc_get_float_or_rgb(params, "value", RGB(Float32(0.5)))
        s[unsafe_offset=0].const_tex_names.append(name_str)
        s[unsafe_offset=0].const_tex_rgb.append(crgb.r)
        s[unsafe_offset=0].const_tex_rgb.append(crgb.g)
        s[unsafe_offset=0].const_tex_rgb.append(crgb.b)
        return
    if _psc_streq(tex_class, "checkerboard"):
        tex_type.unsafe_free(); tex_class.unsafe_free()
        var params = _psc_collect_params(handle)
        # pbrt defaults: tex1=1 (white), tex2=0 (black), uscale=vscale=1.
        var ktex1 = _psc_get_float_or_rgb(params, "tex1", RGB(Float32(1.0)))
        var ktex2 = _psc_get_float_or_rgb(params, "tex2", RGB(Float32(0.0)))
        var kuscale = params.get_float("uscale", Float32(1.0))
        var kvscale = params.get_float("vscale", Float32(1.0))
        s[unsafe_offset=0].checker_tex_names.append(name_str)
        s[unsafe_offset=0].checker_tex1.append(ktex1.r); s[unsafe_offset=0].checker_tex1.append(ktex1.g); s[unsafe_offset=0].checker_tex1.append(ktex1.b)
        s[unsafe_offset=0].checker_tex2.append(ktex2.r); s[unsafe_offset=0].checker_tex2.append(ktex2.g); s[unsafe_offset=0].checker_tex2.append(ktex2.b)
        s[unsafe_offset=0].checker_uscale.append(kuscale)
        s[unsafe_offset=0].checker_vscale.append(kvscale)
        return
    if _psc_streq(tex_class, "scale"):
        tex_type.unsafe_free(); tex_class.unsafe_free()
        var params = _psc_collect_params(handle)
        # Both operands may be a nested texture or a literal -- see the
        # scale_tex_* comment in parse_types.mojo. get_string returns "" when
        # the operand has no string form, which is the "it's a literal" marker.
        var base_name = params.get_string("tex", "")
        var base_rgb = _psc_get_float_or_rgb(params, "tex", RGB(Float32(1.0)))
        var scale_name = params.get_string("scale", "")
        var scale_val = params.get_float("scale", Float32(1))
        s[unsafe_offset=0].scale_tex_names.append(name_str)
        s[unsafe_offset=0].scale_tex_base.append(base_name)
        s[unsafe_offset=0].scale_tex_base_rgb.append(base_rgb.r)
        s[unsafe_offset=0].scale_tex_base_rgb.append(base_rgb.g)
        s[unsafe_offset=0].scale_tex_base_rgb.append(base_rgb.b)
        s[unsafe_offset=0].scale_tex_scale.append(scale_val)
        s[unsafe_offset=0].scale_tex_scale_name.append(scale_name)
        return
    if _psc_streq(tex_class, "mix"):
        tex_type.unsafe_free(); tex_class.unsafe_free()
        var params = _psc_collect_params(handle)
        # Each slot is either a nested texture reference (lands in the
        # dictionary's `strs` -- `"texture tex1" "name"`) or a literal
        # (lands in `floats` -- `"rgb tex1" [r g b]` / `"float tex1" [v]`).
        # get_string returns "" when the slot has no string form, which is
        # exactly the "this one is a constant" marker the tables expect.
        var t1_name = params.get_string("tex1", "")
        var t2_name = params.get_string("tex2", "")
        var am_name = params.get_string("amount", "")
        # pbrt's own defaults: tex1 = 0, tex2 = 1, amount = 0.5.
        var t1_rgb = _psc_get_float_or_rgb(params, "tex1", RGB(Float32(0.0)))
        var t2_rgb = _psc_get_float_or_rgb(params, "tex2", RGB(Float32(1.0)))
        var am_val = params.get_float("amount", Float32(0.5))
        s[unsafe_offset=0].mix_tex_names.append(name_str)
        s[unsafe_offset=0].mix_tex1_name.append(t1_name)
        s[unsafe_offset=0].mix_tex1_rgb.append(t1_rgb.r); s[unsafe_offset=0].mix_tex1_rgb.append(t1_rgb.g); s[unsafe_offset=0].mix_tex1_rgb.append(t1_rgb.b)
        s[unsafe_offset=0].mix_tex2_name.append(t2_name)
        s[unsafe_offset=0].mix_tex2_rgb.append(t2_rgb.r); s[unsafe_offset=0].mix_tex2_rgb.append(t2_rgb.g); s[unsafe_offset=0].mix_tex2_rgb.append(t2_rgb.b)
        s[unsafe_offset=0].mix_amount_name.append(am_name)
        s[unsafe_offset=0].mix_amount_val.append(am_val)
        return

    if _psc_streq(tex_class, "ptex"):
        tex_type.unsafe_free(); tex_class.unsafe_free()
        var params = _psc_collect_params(handle)
        # Ptex goes into the texture table (per-face lookup, see _sample_ptex); the file's mean
        # colour is also kept as a constant for uses that have no per-face path yet (transmittance).
        var pfile = scene_path(s[unsafe_offset=0].scene_dir, params.get_string("filename", ""), "ptex texture")
        var pscale = params.get_float("scale", Float32(1))
        var penc = params.get_string("encoding", "gamma 2.2")
        var pgamma = Float32(1) if penc == "linear" else Float32(2.2)
        var flen = pfile.byte_length()
        var fname = unsafe_alloc[UInt8](flen + 1)
        for ci in range(flen): fname[unsafe_offset=ci] = pfile.unsafe_ptr()[unsafe_offset=ci]
        fname[unsafe_offset=flen] = UInt8(0)
        var avg = unsafe_alloc[Float32](3)
        var pok = external_call["ptex_average_rgb", Int32,
            Pointer[UInt8, MutUntrackedOrigin], Float32, Pointer[Float32, MutUntrackedOrigin]](fname, pgamma, avg)
        fname.unsafe_free()
        s[unsafe_offset=0].ptex_tex_names.append(name_str)
        s[unsafe_offset=0].ptex_tex_files.append(pfile)
        s[unsafe_offset=0].ptex_tex_scale.append(pscale)
        s[unsafe_offset=0].ptex_tex_gamma.append(pgamma)
        if pok != Int32(0):
            s[unsafe_offset=0].tex_names.append(name_str)
            s[unsafe_offset=0].tex_files.append(pfile)
        if pok != Int32(0):
            s[unsafe_offset=0].const_tex_names.append(name_str)
            s[unsafe_offset=0].const_tex_rgb.append(avg[unsafe_offset=0] * pscale)
            s[unsafe_offset=0].const_tex_rgb.append(avg[unsafe_offset=1] * pscale)
            s[unsafe_offset=0].const_tex_rgb.append(avg[unsafe_offset=2] * pscale)
        else:
            warn_unsupported_in("texture file", pfile, "texture", name_str, "it renders as a flat default", "readable Ptex files")
        avg.unsafe_free()
        return

    if not _psc_streq(tex_class, "imagemap"):
        # Unsupported texture class. Warn rather than dropping it in silence:
        # a silently-ignored texture renders as a plausible flat surface with
        # no error, which is exactly how the "scale"-on-reflectance gap
        # survived (killeroos' floor grid). Same convention as the
        # unsupported-material warnings in material_builder.mojo.
        var class_str = String(unsafe_from_utf8_ptr=tex_class.as_imm())
        var type_str  = String(unsafe_from_utf8_ptr=tex_type.as_imm())
        warn_unsupported_in("texture class", class_str + " (" + type_str + ")",
                            "texture", name_str, "it renders as a flat default",
                            "imagemap, scale, mix, checkerboard, constant")
        tex_type.unsafe_free(); tex_class.unsafe_free()
        _psc_skip_params(handle)
        return

    tex_type.unsafe_free(); tex_class.unsafe_free()
    var params = _psc_collect_params(handle)
    var filename = params.get_string("filename", "")
    if filename != "":
        var file_str = scene_path(s[unsafe_offset=0].scene_dir, filename, "image texture")
        s[unsafe_offset=0].tex_names.append(name_str)
        s[unsafe_offset=0].tex_files.append(file_str)
        var k = params.get_float("scale", Float32(1))
        var inv = params.get_bool("invert", False)
        if k != Float32(1) or inv:   # pbrt: invert ? 1 - scale * texel : scale * texel
            s[unsafe_offset=0].img_tex_names.append(name_str)
            s[unsafe_offset=0].img_tex_scale.append(-k if inv else k)
            s[unsafe_offset=0].img_tex_bias.append(Float32(1) if inv else Float32(0))
        var m = _texture_mapping(s, params, name_str)
        if m != GpuTexture.UV_IDENTITY:
            s[unsafe_offset=0].map_tex_idx.append(len(s[unsafe_offset=0].tex_files) - 1)
            for c in range(16): s[unsafe_offset=0].map_tex_map.append(m[c])


def _texture_mapping(s: Pointer[SceneParseState, MutUntrackedOrigin], params: ParameterDictionary, name: String) -> SIMD[DType.float32, 16]:
    """pbrt's TextureMapping2D as GpuTexture.map; the non-uv kinds read the hit point in the CTM's space."""
    var m = GpuTexture.UV_IDENTITY
    var du = params.get_float("udelta", Float32(0))
    var dv = params.get_float("vdelta", Float32(0))
    var mapping = params.get_string("mapping", "uv")
    if mapping == "uv":
        m[0] = params.get_float("uscale", Float32(1)); m[1] = params.get_float("vscale", Float32(1)); m[2] = du; m[3] = dv
        return m
    if mapping != "planar" and mapping != "cylindrical" and mapping != "spherical":
        warn_unsupported_in("texture mapping", mapping, "texture", name, "it maps by the mesh uv", "uv, planar, cylindrical, spherical")
        return m
    var tfw = unsafe_alloc[Float32](16)
    _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), tfw)   # texture from world, column-major
    if mapping == "planar":
        var v1 = params.get_floats("v1"); var v2 = params.get_floats("v2")
        if len(v1) < 3: v1 = [Float32(1), Float32(0), Float32(0)]
        if len(v2) < 3: v2 = [Float32(0), Float32(1), Float32(0)]
        m = SIMD[DType.float32, 16](0)
        m[3] = du; m[7] = dv
        for j in range(4):   # s = du + v1 . (texture-from-world p), t likewise
            for i in range(3):
                m[j] += v1[i] * tfw[unsafe_offset=4 * j + i]
                m[4 + j] += v2[i] * tfw[unsafe_offset=4 * j + i]
        m[15] = Float32(GpuTexture.MAP_PLANAR)
    else:
        for i in range(3):
            for j in range(4):
                m[4 * i + j] = tfw[unsafe_offset=4 * j + i]
        m[15] = Float32(GpuTexture.MAP_CYLINDRICAL if mapping == "cylindrical" else GpuTexture.MAP_SPHERICAL)
    tfw.unsafe_free()
    return m

# ── ObjectBegin/ObjectEnd/ObjectInstance (two-level BVH instancing) ──────────
# See geometry.mojo's Instance docs and bvh.mojo's traverse_bvh2_core
# type==6 branch for the traversal side. Design: geometry inside
# ObjectBegin/ObjectEnd is parsed normally (baked at whatever CTM is active
# during that block, "definition space") but tagged is_object_template=True so
# finalize_scene excludes it from the ordinary top-level primitive list —
# instead a private BLAS is built once per template, and each ObjectInstance
# placement contributes a small TLAS leaf (transform + BLAS reference) rather
# than a duplicated copy of the geometry.

def _displaced_bounds(s: Pointer[SceneParseState, MutUntrackedOrigin], mi: Int, ti: Int, b: Pointer[Float32, MutUntrackedOrigin]):
    """A displaced triangle's BVH box is its prism's, a patch's stand-in triangle's its control points'."""
    if len(s[unsafe_offset=0].meshes[mi].patch_cp) > 0:
        for c in range(3):
            var lo = Float32(1e38); var hi = Float32(-1e38)
            for k in range(16):
                var q = s[unsafe_offset=0].meshes[mi].patch_cp[ti * 48 + k * 3 + c]
                lo = min(lo, q); hi = max(hi, q)
            b[unsafe_offset=c] = lo; b[unsafe_offset=3 + c] = hi
        return
    var di = Int(s[unsafe_offset=0].meshes[mi].disp_idx)
    if di < 0:
        return
    var tri = s[unsafe_offset=0].disp_meshes[di].tris[unsafe_offset=ti]
    if not tri.ok():
        return
    var bb = tri.bounds()
    b[unsafe_offset=0] = bb[0].x; b[unsafe_offset=1] = bb[0].y; b[unsafe_offset=2] = bb[0].z
    b[unsafe_offset=3] = bb[1].x; b[unsafe_offset=4] = bb[1].y; b[unsafe_offset=5] = bb[1].z


def _tri_kind(s: Pointer[SceneParseState, MutUntrackedOrigin], mi: Int, ti: Int) -> Int8:
    """A mesh triangle's PrimKind: a patch's stand-in, displaced, or plain."""
    if len(s[unsafe_offset=0].meshes[mi].patch_cp) > 0:
        return PrimKind.patch
    return PrimKind.displaced if _is_displaced(s, mi, ti) else PrimKind.triangle


def _is_displaced(s: Pointer[SceneParseState, MutUntrackedOrigin], mi: Int, ti: Int) -> Bool:
    var di = Int(s[unsafe_offset=0].meshes[mi].disp_idx)
    return di >= 0 and s[unsafe_offset=0].disp_meshes[di].tris[unsafe_offset=ti].ok()


def _is_quad_soup(vis: Pointer[Int32, MutUntrackedOrigin], n_verts: Int, n_tris: Int) -> Bool:
    """Whether a mesh is quads with four vertices of their own each, split as (0, 1, 2) and (0, 2, 3)."""
    if n_tris == 0 or n_tris % 2 != 0 or n_verts != n_tris * 2:
        return False
    for q in range(n_tris // 2):
        var b = Int32(q * 4)
        if (vis[unsafe_offset=q * 6] != b or vis[unsafe_offset=q * 6 + 1] != b + 1 or vis[unsafe_offset=q * 6 + 2] != b + 2
                or vis[unsafe_offset=q * 6 + 3] != b or vis[unsafe_offset=q * 6 + 4] != b + 2 or vis[unsafe_offset=q * 6 + 5] != b + 3):
            return False
    return True


def _wrap_world_meshes(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """In a scene that uses object instancing, turn each run of ordinary meshes placed directly in the scene
    into a template with one identity instance. They then get the template form (_merge_template_meshes:
    one mesh in BVH order, no 32-byte record a triangle) and become units like any other object. A scene
    without instances is left alone: the extra level would only slow its traversal. Emitters, alpha
    cutouts and medium boundaries stay as they are. GONZALES_MERGE_TEMPLATES=0 switches this off too."""
    if env_str["GONZALES_MERGE_TEMPLATES"]("1") == "0" or len(s[unsafe_offset=0].instance_template_idx) == 0:
        return
    var n = len(s[unsafe_offset=0].meshes)
    var i = 0
    while i < n:
        var has_uv = False; var has_nrm = False
        var j = i
        while j < n:
            ref m = s[unsafe_offset=0].meshes[j]
            var nv = len(m.points) // 4
            if (m.is_object_template or m.is_area_light or m.alpha_mask >= Int32(0) or m.alpha_const < Float32(1.0)
                    or m.inside_medium >= Int32(0) or m.outside_medium >= Int32(0) or nv == 0 or len(m.face_idxs) == 0
                    or m.disp_idx >= Int32(0) or m.subdiv_idx >= Int32(0) or len(m.patch_cp) > 0):
                break
            var uv = len(m.uvs) >= nv * 2; var nrm = len(m.normals) >= nv * 3
            if j == i:
                has_uv = uv; has_nrm = nrm
            elif uv != has_uv or nrm != has_nrm:
                break   # the merge needs uvs and normals on all of a template's meshes or on none
            j += 1
        if j == i:
            i += 1
            continue
        for k in range(i, j): s[unsafe_offset=0].meshes[k].is_object_template = True
        var tmpl = len(s[unsafe_offset=0].object_names)
        s[unsafe_offset=0].object_names.append(String("__world_") + String(tmpl))
        s[unsafe_offset=0].object_mesh_start.append(Int32(i)); s[unsafe_offset=0].object_mesh_end.append(Int32(j))
        s[unsafe_offset=0].object_curve_start.append(Int32(0)); s[unsafe_offset=0].object_curve_end.append(Int32(0))
        s[unsafe_offset=0].instance_template_idx.append(Int32(tmpl))
        s[unsafe_offset=0].instance_motion.append(Int32(-1))
        for ci in range(16):
            var e = Float32(1) if ci % 5 == 0 else Float32(0)
            s[unsafe_offset=0].object_ctm.append(e)
            s[unsafe_offset=0].instance_obj_to_world.append(e)
            s[unsafe_offset=0].instance_world_to_obj.append(e)
        i = j


def _merge_template_meshes(s: Pointer[SceneParseState, MutUntrackedOrigin], default_mat_idx: Int32):
    """Merge each object template's meshes into its first one, with a material per triangle, leaving the
    others empty. A production object has thousands of small meshes; one mesh a template is what lets
    its BLAS index triangles directly (PrimId.type 7) instead of through a 32-byte record each.
    Templates whose meshes differ in ways the mesh itself carries (alpha, media, uvs or normals on
    some only) keep the old form. GONZALES_MERGE_TEMPLATES=0 switches this off."""
    if env_str["GONZALES_MERGE_TEMPLATES"]("1") == "0":
        return
    var n_mats = len(s[unsafe_offset=0].named_materials)
    for tmpl in range(len(s[unsafe_offset=0].object_mesh_start)):
        var mstart = Int(s[unsafe_offset=0].object_mesh_start[tmpl])
        var mend = Int(s[unsafe_offset=0].object_mesh_end[tmpl])
        if mend <= mstart:
            continue
        var has_uv = len(s[unsafe_offset=0].meshes[mstart].uvs) > 0
        var has_nrm = len(s[unsafe_offset=0].meshes[mstart].normals) > 0
        var ok = True
        var n_verts = 0; var n_tris = 0
        for mi in range(mstart, mend):
            ref m = s[unsafe_offset=0].meshes[mi]
            var nv = len(m.points) // 4
            if (m.is_area_light or m.alpha_mask >= Int32(0) or m.alpha_const < Float32(1.0)
                    or m.inside_medium >= Int32(0) or m.outside_medium >= Int32(0) or m.disp_idx >= Int32(0) or m.subdiv_idx >= Int32(0) or len(m.patch_cp) > 0
                    or (len(m.uvs) >= nv * 2 and nv > 0) != has_uv or (len(m.normals) >= nv * 3 and nv > 0) != has_nrm):
                ok = False
                break
            n_verts += nv; n_tris += len(m.face_idxs)
        if not ok or n_tris == 0 or n_verts >= 0x7FFFFFFF:
            continue
        var merged = MeshAccum(s[unsafe_offset=0].meshes[mstart].mat_idx, Int32(-1), Int32(-1))
        merged.is_object_template = True
        merged.points.reserve(n_verts * 4); merged.vert_idxs.reserve(n_tris * 3); merged.face_idxs.reserve(n_tris)
        merged.tri_mats.reserve(n_tris)
        if has_uv: merged.uvs.reserve(n_verts * 2)
        if has_nrm: merged.normals.reserve(n_verts * 3)
        var vbase = 0
        for mi in range(mstart, mend):
            ref m = s[unsafe_offset=0].meshes[mi]
            var nv = len(m.points) // 4
            var nt = len(m.face_idxs)
            var mat = m.mat_idx if m.mat_idx >= Int32(0) else default_mat_idx
            # A Ptex material reads the triangle's own face id (0 without ids, as in pbrt).
            var is_ptex = Int(mat) >= 0 and Int(mat) < n_mats and s[unsafe_offset=0].named_materials[Int(mat)].ptex_file.byte_length() > 0
            var have_fids = len(m.ptex_faces) == nt
            for k in range(nv * 4): merged.points.append(m.points[k])
            for k in range(nt * 3): merged.vert_idxs.append(m.vert_idxs[k] + Int64(vbase))
            for k in range(nt):
                if is_ptex:
                    merged.face_idxs.append(Int64(m.ptex_faces[k]) if have_fids else Int64(0))
                else:
                    merged.face_idxs.append(m.face_idxs[k])
                merged.tri_mats.append(mat)
            if has_uv:
                for k in range(nv * 2): merged.uvs.append(m.uvs[k])
            if has_nrm:
                for k in range(nv * 3): merged.normals.append(m.normals[k])
            vbase += nv
            var empty = MeshAccum(m.mat_idx, Int32(-1), Int32(-1))
            empty.is_object_template = True
            s[unsafe_offset=0].meshes[mi] = empty^
        s[unsafe_offset=0].meshes[mstart] = merged^

def _plan_ptex_budget(files: List[String]):
    """Pick the largest per-face Ptex resolution cap whose packed size, summed over the scene's .ptx files, fits
    GONZALES_PTEX_BUDGET_MB (default 2048), and the base cap and pool size for demand paging.
    GONZALES_PTEX_LOG2RES, if set, forces a uniform cap."""
    var bytes = unsafe_alloc[Int64](13)
    for c in range(13): bytes[unsafe_offset=c] = Int64(0)
    var n_ptx = 0
    for i in range(len(files)):
        if not files[i].endswith(".ptx") and not files[i].startswith("udim:"):
            continue
        var flen = files[i].byte_length()
        var fname = unsafe_alloc[UInt8](flen + 1)
        for ci in range(flen): fname[unsafe_offset=ci] = files[i].unsafe_ptr()[unsafe_offset=ci]
        fname[unsafe_offset=flen] = UInt8(0)
        if external_call["ptex_bytes_by_cap", Int32, Pointer[UInt8, MutUntrackedOrigin], Pointer[Int64, MutUntrackedOrigin]](fname, bytes) != Int32(0):
            n_ptx += 1
        fname.unsafe_free()
    if n_ptx > 0:
        var budget_mb = 2048
        var env = env_str["GONZALES_PTEX_BUDGET_MB"]("")
        if env != "":
            try:
                budget_mb = Int(env)
            except:
                pass
        var budget = budget_mb * 1024 * 1024
        var cap = 0
        var base = 0
        for c in range(13):
            if Int(bytes[unsafe_offset=c]) <= budget:
                cap = c
            if Int(bytes[unsafe_offset=c]) <= budget // 4:
                base = c
        # Everything fits at full resolution: no paging. Otherwise drivers that page (ptex_set_paging) keep
        # faces at `base` and load finer ones on demand into the rest of the budget.
        var pool = 0 if Int(bytes[unsafe_offset=12]) <= budget else budget - Int(bytes[unsafe_offset=base])
        _ = external_call["ptex_set_plan", NoneType, Int32, Int32, Int64](Int32(cap), Int32(base), Int64(pool))
        print("Ptex:", n_ptx, "file(s),", Int(bytes[unsafe_offset=12]) // (1024 * 1024), "MB at full resolution; budget", budget_mb,
              "MB fits faces capped at", 1 << cap, "texels per side (" + String(Int(bytes[unsafe_offset=cap]) // (1024 * 1024)) + " MB)")
    bytes.unsafe_free()

def _psc_finish_object_def(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """Called when the outermost ObjectEnd closes a template: mark the
    meshes captured since the matching ObjectBegin as template-only and
    record the template's (name, mesh range, definition-time CTM) for
    finalize_scene and later ObjectInstance directives."""
    var start = Int(s[unsafe_offset=0].pending_object_start)
    var end   = len(s[unsafe_offset=0].meshes)
    var cstart = Int(s[unsafe_offset=0].pending_object_curve_start)
    var cend   = len(s[unsafe_offset=0].curves_mat)
    if end <= start and cend <= cstart:
        return  # empty object (e.g. only an unsupported AreaLightSource) — nothing to instance
    s[unsafe_offset=0].object_curve_start.append(Int32(cstart))
    s[unsafe_offset=0].object_curve_end.append(Int32(cend))
    for i in range(start, end):
        s[unsafe_offset=0].meshes[i].is_object_template = True
    s[unsafe_offset=0].object_names.append(s[unsafe_offset=0].pending_object_name)
    s[unsafe_offset=0].object_mesh_start.append(Int32(start))
    s[unsafe_offset=0].object_mesh_end.append(Int32(end))
    for ci in range(16):
        s[unsafe_offset=0].object_ctm.append(s[unsafe_offset=0].pending_object_ctm[ci])

def _psc_emit_object_instance(s: Pointer[SceneParseState, MutUntrackedOrigin], name: String):
    """Called on ObjectInstance "name": look up the named template and record
    a placement (template index + obj_to_world/world_to_obj transforms,
    derived from the CTM active now vs. the CTM active at that template's
    ObjectBegin) for finalize_scene to turn into an Instance."""
    var tmpl_idx = -1
    for i in range(len(s[unsafe_offset=0].object_names)):
        if s[unsafe_offset=0].object_names[i] == name:
            tmpl_idx = i
            break
    if tmpl_idx < 0:
        return  # unknown/empty object name — nothing to place (e.g. all-skipped-content object)

    # obj_to_world = CTM_now * inverse(CTM_at_ObjectBegin) — since template
    # geometry is already baked in "CTM_at_ObjectBegin space", this maps it
    # into this placement's world position without re-parsing/duplicating it.
    var mdef = unsafe_alloc[Float32](16)
    for ci in range(16): mdef[unsafe_offset=ci] = s[unsafe_offset=0].object_ctm[tmpl_idx * 16 + ci]
    var mdef_inv = unsafe_alloc[Float32](16)
    _ = matrix_invert(mdef, mdef_inv)
    var obj_to_world = unsafe_alloc[Float32](16)
    matrix_multiply(s[unsafe_offset=0].ctm.unsafe_ptr(), mdef_inv, obj_to_world)
    var world_to_obj = unsafe_alloc[Float32](16)
    _ = matrix_invert(obj_to_world, world_to_obj)

    s[unsafe_offset=0].instance_template_idx.append(Int32(tmpl_idx))
    s[unsafe_offset=0].instance_motion.append(_psc_push_motion(s, mdef_inv) if ctm_moving(s[unsafe_offset=0]) else Int32(-1))
    for ci in range(16):
        s[unsafe_offset=0].instance_obj_to_world.append(obj_to_world[unsafe_offset=ci])
        s[unsafe_offset=0].instance_world_to_obj.append(world_to_obj[unsafe_offset=ci])

    mdef.unsafe_free(); mdef_inv.unsafe_free(); obj_to_world.unsafe_free(); world_to_obj.unsafe_free()

def _psc_push_motion(s: Pointer[SceneParseState, MutUntrackedOrigin], base: Pointer[Float32, MutUntrackedOrigin]) -> Int32:
    """Record the current start and end CTMs as a motion acting on template space mapped by `base`."""
    var k = Int32(len(s[unsafe_offset=0].motion_mats) // 48)
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(s[unsafe_offset=0].ctm[ci]))
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(s[unsafe_offset=0].ctm_end[ci]))
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(base[unsafe_offset=ci]))
    return k

def _psc_light_motion(s: Pointer[SceneParseState, MutUntrackedOrigin], np0: Int, nd0: Int):
    """The point and distant lights just added, at their start, move by the motion relative to the start."""
    var np1 = len(s[unsafe_offset=0].point_pos) // 3
    var nd1 = len(s[unsafe_offset=0].distant_dirs) // 3
    if np1 == np0 and nd1 == nd0:
        print("Warning: only point and distant lights can move; a light stays at its start transform.")
        return
    var inv = unsafe_alloc[Float32](16)
    _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), inv)
    var k = _psc_push_motion(s, inv)
    inv.unsafe_free()
    for i in range(np0, np1):
        s[unsafe_offset=0].point_motion_pairs.append(Int32(i)); s[unsafe_offset=0].point_motion_pairs.append(k)
    for i in range(nd0, nd1):
        s[unsafe_offset=0].distant_motion_pairs.append(Int32(i)); s[unsafe_offset=0].distant_motion_pairs.append(k)


def _motion_index(pairs: List[Int32], n: Int) -> Pointer[Int32, MutUntrackedOrigin]:
    """Per light: its motion record, -1 static."""
    var idx = unsafe_alloc[Int32](max(n, 1))
    for i in range(max(n, 1)):
        idx[unsafe_offset=i] = Int32(-1)
    for j in range(len(pairs) // 2):
        idx[unsafe_offset=Int(pairs[2 * j])] = pairs[2 * j + 1]
    return idx


def _psc_push_camera_motion(s: Pointer[SceneParseState, MutUntrackedOrigin]):
    """The camera's world-from-camera at start and end, acting after the start camera-from-world: a camera ray of the
    start camera, moved to its time."""
    var w0 = unsafe_alloc[Float32](16); var w1 = unsafe_alloc[Float32](16)
    _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), w0)
    _ = matrix_invert(s[unsafe_offset=0].ctm_end.unsafe_ptr(), w1)
    # A mirrored camera (Scale -1 1 1) has no rotation to slerp: interpolate W·F and undo F in the base.
    var det = w0[unsafe_offset=0] * (w0[unsafe_offset=5] * w0[unsafe_offset=10] - w0[unsafe_offset=9] * w0[unsafe_offset=6]) \
            - w0[unsafe_offset=4] * (w0[unsafe_offset=1] * w0[unsafe_offset=10] - w0[unsafe_offset=9] * w0[unsafe_offset=2]) \
            + w0[unsafe_offset=8] * (w0[unsafe_offset=1] * w0[unsafe_offset=6] - w0[unsafe_offset=5] * w0[unsafe_offset=2])
    var f = Float64(-1) if det < Float32(0) else Float64(1)
    s[unsafe_offset=0].camera_motion = Int32(len(s[unsafe_offset=0].motion_mats) // 48)
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(w0[unsafe_offset=ci]) * (f if ci < 4 else Float64(1)))
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(w1[unsafe_offset=ci]) * (f if ci < 4 else Float64(1)))
    for ci in range(16): s[unsafe_offset=0].motion_mats.append(Float64(s[unsafe_offset=0].ctm[ci]) * (f if ci % 4 == 0 else Float64(1)))
    w0.unsafe_free(); w1.unsafe_free()

def _psc_make_moving(s: Pointer[SceneParseState, MutUntrackedOrigin], mesh_start: Int, curve_start: Int, sphere_start: Int):
    """A shape under an animated CTM: its meshes and curves, baked with the start CTM, become a template with one
    moving instance; its spheres, at their start, move by the motion relative to the start."""
    var mesh_end = len(s[unsafe_offset=0].meshes)
    var curve_end = len(s[unsafe_offset=0].curves_mat)
    var sphere_end = len(s[unsafe_offset=0].spheres_cx)
    if sphere_end > sphere_start:
        var inv_s = unsafe_alloc[Float32](16)
        _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), inv_s)
        var k = _psc_push_motion(s, inv_s)
        for i in range(sphere_start, sphere_end):
            s[unsafe_offset=0].spheres_motion[i] = k
        inv_s.unsafe_free()
    if mesh_end == mesh_start and curve_end == curve_start:
        if sphere_end == sphere_start:
            print("Warning: only meshes, curves and spheres can move; a shape stays at its start transform.")
        return
    if s[unsafe_offset=0].cur_attr.is_alight:
        print("Warning: moving area lights are not supported; a shape stays at its start transform.")
        return
    for i in range(mesh_start, mesh_end):
        s[unsafe_offset=0].meshes[i].is_object_template = True
    var tmpl = len(s[unsafe_offset=0].object_names)
    s[unsafe_offset=0].object_names.append(String("__moving_") + String(tmpl))
    s[unsafe_offset=0].object_mesh_start.append(Int32(mesh_start)); s[unsafe_offset=0].object_mesh_end.append(Int32(mesh_end))
    s[unsafe_offset=0].object_curve_start.append(Int32(curve_start)); s[unsafe_offset=0].object_curve_end.append(Int32(curve_end))
    var inv = unsafe_alloc[Float32](16)
    _ = matrix_invert(s[unsafe_offset=0].ctm.unsafe_ptr(), inv)
    s[unsafe_offset=0].instance_template_idx.append(Int32(tmpl))
    s[unsafe_offset=0].instance_motion.append(_psc_push_motion(s, inv))
    for ci in range(16):
        var e = Float32(1) if ci % 5 == 0 else Float32(0)
        s[unsafe_offset=0].object_ctm.append(s[unsafe_offset=0].ctm[ci])
        s[unsafe_offset=0].instance_obj_to_world.append(e)
        s[unsafe_offset=0].instance_world_to_obj.append(e)
    inv.unsafe_free()

# ── Main parse loop ───────────────────────────────────────────────────────────

def parse_scene_file(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
              s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var kw_buf = unsafe_alloc[UInt8](256)
    var ws_delims = unsafe_alloc[UInt8](4)
    ws_delims[unsafe_offset=0] = UInt8(32); ws_delims[unsafe_offset=1] = UInt8(9)
    ws_delims[unsafe_offset=2] = UInt8(10); ws_delims[unsafe_offset=3] = UInt8(13)

    while scanner_is_at_end(handle) == 0:
        var n = scanner_scan_token(handle, ws_delims, 4, kw_buf, 256)
        if n < 0:
            break
        if n == 0:
            continue

        if kw_buf[unsafe_offset=0] == UInt8(35):  # '#'
            _psc_skip_line(handle)
            continue

        if _psc_streq(kw_buf, "Integrator"):
            _psc_handle_integrator(handle, s)
        elif _psc_streq(kw_buf, "Sampler"):
            _psc_handle_sampler(handle, s)
        elif _psc_streq(kw_buf, "PixelFilter"):
            _psc_handle_filter(handle, s)
        elif _psc_streq(kw_buf, "Film"):
            _psc_handle_film(handle, s)
        elif _psc_streq(kw_buf, "Camera"):
            _psc_handle_camera(handle, s)
        elif _psc_streq(kw_buf, "Transform"):
            _psc_handle_transform(handle, s)
        elif _psc_streq(kw_buf, "Translate"):
            _psc_handle_translate(handle, s)
        elif _psc_streq(kw_buf, "Scale"):
            _psc_handle_scale_kw(handle, s)
        elif _psc_streq(kw_buf, "Rotate"):
            _psc_handle_rotate(handle, s)
        elif _psc_streq(kw_buf, "LookAt"):
            _psc_handle_lookat(handle, s)
        elif _psc_streq(kw_buf, "WorldBegin"):
            _psc_handle_world_begin(s)
        elif _psc_streq(kw_buf, "WorldEnd"):
            break
        elif _psc_streq(kw_buf, "MakeNamedMaterial"):
            _psc_handle_make_named_material(handle, s)
        elif _psc_streq(kw_buf, "NamedMaterial"):
            _psc_handle_named_material(handle, s)
        elif _psc_streq(kw_buf, "ObjectBegin"):
            var obj_name = unsafe_alloc[UInt8](PSC_NAME_MAX)
            _ = scanner_parse_quoted_string(handle, obj_name, PSC_NAME_MAX)
            if s[unsafe_offset=0].object_depth == 0:
                s[unsafe_offset=0].pending_object_name  = String(unsafe_from_utf8_ptr=obj_name.as_imm())
                s[unsafe_offset=0].pending_object_start = Int32(len(s[unsafe_offset=0].meshes))
                s[unsafe_offset=0].pending_object_curve_start = Int32(len(s[unsafe_offset=0].curves_mat))
                s[unsafe_offset=0].pending_object_ctm   = s[unsafe_offset=0].ctm.copy()
            obj_name.unsafe_free()
            s[unsafe_offset=0].object_depth += 1
        elif _psc_streq(kw_buf, "ObjectEnd"):
            if s[unsafe_offset=0].object_depth > 0:
                s[unsafe_offset=0].object_depth -= 1
                if s[unsafe_offset=0].object_depth == 0:
                    _psc_finish_object_def(s)
        elif _psc_streq(kw_buf, "ObjectInstance"):
            var obj_name = unsafe_alloc[UInt8](PSC_NAME_MAX)
            _ = scanner_parse_quoted_string(handle, obj_name, PSC_NAME_MAX)
            var inst_name = String(unsafe_from_utf8_ptr=obj_name.as_imm())
            obj_name.unsafe_free()
            _psc_emit_object_instance(s, inst_name)
        elif _psc_streq(kw_buf, "Shape"):
            # Shapes inside an ObjectBegin/ObjectEnd block ARE parsed (into a
            # template mesh range, see _psc_finish_object_def) — unlike
            # AreaLightSource/LightSource below, which stay scoped out.
            var moving = s[unsafe_offset=0].object_depth == 0 and ctm_moving(s[unsafe_offset=0])
            var mesh_start = len(s[unsafe_offset=0].meshes)
            var curve_start = len(s[unsafe_offset=0].curves_mat)
            var sphere_start = len(s[unsafe_offset=0].spheres_cx)
            handle_shape(handle, s)
            if moving:
                _psc_make_moving(s, mesh_start, curve_start, sphere_start)
        elif _psc_streq(kw_buf, "AttributeBegin"):
            _psc_handle_attribute_begin(s)
        elif _psc_streq(kw_buf, "AttributeEnd"):
            _psc_handle_attribute_end(s)
        elif _psc_streq(kw_buf, "TransformBegin"):
            ctm_push(s[unsafe_offset=0])
        elif _psc_streq(kw_buf, "TransformEnd"):
            ctm_pop(s[unsafe_offset=0])
        elif _psc_streq(kw_buf, "ReverseOrientation"):
            s[unsafe_offset=0].cur_attr.reverse_orient = not s[unsafe_offset=0].cur_attr.reverse_orient
        elif _psc_streq(kw_buf, "AreaLightSource"):
            if s[unsafe_offset=0].object_depth == 0:
                _psc_handle_area_light_source(handle, s)
            else:
                _psc_skip_params(handle)
        elif _psc_streq(kw_buf, "LightSource"):
            if s[unsafe_offset=0].object_depth == 0:
                var np0 = len(s[unsafe_offset=0].point_pos) // 3
                var nd0 = len(s[unsafe_offset=0].distant_dirs) // 3
                handle_light_source(handle, s)
                if ctm_moving(s[unsafe_offset=0]):
                    _psc_light_motion(s, np0, nd0)
            else:
                _psc_skip_params(handle)
        elif _psc_streq(kw_buf, "Texture"):
            handle_texture(handle, s)
        elif _psc_streq(kw_buf, "Include") or _psc_streq(kw_buf, "Import"):
            var inc_name = unsafe_alloc[UInt8](PSC_FILE_MAX)
            _ = scanner_parse_quoted_string(handle, inc_name, PSC_FILE_MAX)
            var inc_path = unsafe_alloc[UInt8](PSC_FILE_MAX * 2)
            var inc_resolved = scene_path(s[unsafe_offset=0].scene_dir,
                                          String(unsafe_from_utf8_ptr=inc_name.as_imm()), "Include")
            var inc_bytes = inc_resolved.unsafe_ptr()
            var inc_len = inc_resolved.byte_length()
            var fi = 0
            while fi < inc_len and fi < PSC_FILE_MAX * 2 - 1:
                inc_path[unsafe_offset=fi] = inc_bytes[unsafe_offset=fi]
                fi += 1
            inc_path[unsafe_offset=fi] = UInt8(0)

            # `.pbrt.gz` includes (e.g. pbrt-v4-scenes' curve/hair geometry)
            # are NOT decompressed by the tokenizer -- without this, the
            # scanner opens the raw gzip bytes as if they were text and
            # silently tokenizes garbage, producing zero shapes with no
            # error at all. Auto-decompress once into a cached ".pbrt"
            # sibling next to the source (mirrors the pre-existing ".ply.gz"
            # sibling-file convention above), then open that instead.
            var open_path: Pointer[UInt8, MutUntrackedOrigin] = inc_path
            var inc_path_len = fi
            var ends_gz = (inc_path_len >= 3 and
                           inc_path[unsafe_offset=inc_path_len-3] == UInt8(46) and
                           inc_path[unsafe_offset=inc_path_len-2] == UInt8(103) and
                           inc_path[unsafe_offset=inc_path_len-1] == UInt8(122))
            var stripped = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            if ends_gz:
                stripped = unsafe_alloc[UInt8](inc_path_len - 2)
                for ci in range(inc_path_len - 3):
                    stripped[unsafe_offset=ci] = inc_path[unsafe_offset=ci]
                stripped[unsafe_offset=inc_path_len - 3] = UInt8(0)
                var stripped_str = String(unsafe_from_utf8_ptr=stripped.as_imm())
                if not exists(stripped_str):
                    var inc_path_str = String(unsafe_from_utf8_ptr=inc_path.as_imm())
                    try:
                        _ = run("gzip -dk '" + inc_path_str + "'")
                    except:
                        pass
                open_path = stripped

            var sub_handle = scanner_open(open_path)
            if scanner_is_at_end(sub_handle) == 0:
                # Splice the included file's bytes in front of this scanner's
                # remaining bytes so both halves form one continuous token
                # stream, matching pbrt's own tokenizer semantics. This lets a
                # directive's parameter list (e.g. MakeNamedMedium) continue
                # across the Include boundary instead of being cut short.
                var inc_len = Int(sub_handle[unsafe_offset=0].total_bytes)
                var rest_start = Int(handle[unsafe_offset=0].cursor)
                var rest_len = Int(handle[unsafe_offset=0].total_bytes) - rest_start
                var merged_len = inc_len + rest_len
                var merged = unsafe_alloc[UInt8](merged_len + 1)
                for mi in range(inc_len):
                    merged[unsafe_offset=mi] = sub_handle[unsafe_offset=0].buffer[unsafe_offset=mi]
                for mi in range(rest_len):
                    merged[unsafe_offset=inc_len + mi] = handle[unsafe_offset=0].buffer[unsafe_offset=rest_start + mi]
                merged[unsafe_offset=merged_len] = UInt8(0)
                if _is_real_ptr(handle[unsafe_offset=0].buffer):
                    handle[unsafe_offset=0].buffer.unsafe_free()
                handle[unsafe_offset=0].buffer = merged
                handle[unsafe_offset=0].total_bytes = Int32(merged_len)
                handle[unsafe_offset=0].cursor = Int32(0)
                handle[unsafe_offset=0].is_at_end = Int32(0)
            else:
                var inc_str = String(unsafe_from_utf8_ptr=inc_name.as_imm())
                if inc_str.endswith(".xz"):
                    print("Warning: cannot open include (decompress first with xz -dk):", inc_str)
                elif inc_str.endswith(".gz"):
                    print("Warning: cannot open include (gzip decompression failed):", inc_str)
                else:
                    print("Warning: cannot open include:", inc_str)
            scanner_free(sub_handle)
            if ends_gz:
                stripped.unsafe_free()
            inc_name.unsafe_free(); inc_path.unsafe_free()
        elif _psc_streq(kw_buf, "Material"):
            _psc_handle_make_named_material(handle, s, True)
            s[unsafe_offset=0].cur_attr.mat_idx = Int32(len(s[unsafe_offset=0].named_materials)) - Int32(1)
        elif _psc_streq(kw_buf, "MakeNamedMedium"):
            handle_named_medium(handle, s)
        elif _psc_streq(kw_buf, "MediumInterface"):
            handle_medium_interface(handle, s)
        elif _psc_streq(kw_buf, "ConcatTransform"):
            _ = scanner_scan_char(handle, UInt8(91))  # '['
            var tmp = unsafe_alloc[Float32](16)
            for i in range(16):
                _ = scanner_scan_float(handle, tmp.unsafe_offset(i))
            _ = scanner_scan_char(handle, UInt8(93))  # ']'
            _psc_ctm_concat(s, tmp)
            tmp.unsafe_free()
        elif _psc_streq(kw_buf, "ActiveTransform"):
            _ = scanner_scan_token(handle, ws_delims, 4, kw_buf, 256)
            if _psc_streq(kw_buf, "StartTime"):
                s[unsafe_offset=0].cur_attr.active_xf = Int32(1)
            elif _psc_streq(kw_buf, "EndTime"):
                s[unsafe_offset=0].cur_attr.active_xf = Int32(2)
            elif _psc_streq(kw_buf, "All"):
                s[unsafe_offset=0].cur_attr.active_xf = Int32(3)
            else:
                print("Warning: unknown ActiveTransform", String(unsafe_from_utf8_ptr=kw_buf.as_imm()))
        elif _psc_streq(kw_buf, "TransformTimes"):
            var tt = unsafe_alloc[Float32](2)
            tt[unsafe_offset=0] = Float32(0); tt[unsafe_offset=1] = Float32(1)
            _ = scanner_scan_float(handle, tt)
            _ = scanner_scan_float(handle, tt.unsafe_offset(1))
            s[unsafe_offset=0].transform_times = SIMD[DType.float32, 2](tt[unsafe_offset=0], tt[unsafe_offset=1])
            tt.unsafe_free()
        else:
            _ = scanner_parse_quoted_string(handle, kw_buf, 256)
            _psc_skip_params(handle)

    kw_buf.unsafe_free()
    ws_delims.unsafe_free()

# ── Camera/film matrix helpers ────────────────────────────────────────────────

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

comptime CURVE_GROUP_MAX: Int = 2   # hard cap on pieces merged per BVH leaf — see _curve_greedy_groups

# ── Curve BVH-leaf grouping ─────────────────────────────────────────────────
# Curly curves are chopped into up to CURVE_N_PIECES locally-linear pieces
# (see the flatness test in finalize_scene). Giving every piece its own BVH
# leaf fixed a severe GPU divergence/false-positive-candidate problem from
# one loose whole-segment leaf, but made BVH construction ~7x slower on
# curly-heavy scenes (more leaves to build). Curl is usually gradual rather
# than zigzag, so adjacent pieces of the same curly curve are very often
# still collinear with each other even when the whole 4-control-point
# segment isn't — this greedily merges such runs into one leaf, so a curl
# typically costs 2-4 leaves instead of always exactly CURVE_N_PIECES.

def _curve_greedy_groups(
    curve: Curve,
    n_pieces: Int,
    out_first: Pointer[Int32, MutUntrackedOrigin],
    out_count: Pointer[Int32, MutUntrackedOrigin],
    write: Bool,
) -> Int:
    """Greedy-merge adjacent pieces of one curve into flat runs. Returns the
    number of groups. If write=True, fills out_first/out_count (each must
    have capacity >= n_pieces) with (first_piece, piece_count) per group; if
    write=False the out pointers are ignored — used for a cheap first pass
    to size the final arrays before allocating them."""
    var pts = Array[Vec3f, CURVE_N_PIECES + 1](fill=Vec3f(0, 0, 0))
    for k in range(n_pieces + 1):
        pts[k] = curve_bspline_point(curve, Float32(k) / Float32(n_pieces))
    var maxw = max(curve.width0, curve.width1)
    var thresh = maxw * Float32(0.5)

    var n_groups = 0
    var start = 0
    while start < n_pieces:
        var end = start + 1
        while end < n_pieces and end - start < CURVE_GROUP_MAX:
            # Would including piece `end` (run becomes [start, end+1)) still
            # look flat? Same chord-deviation test as the whole-segment
            # flatness check, just applied to this candidate sub-run.
            # Capped at CURVE_GROUP_MAX regardless of flatness: the
            # flatness-only version measured avg ~4 pieces/group, which
            # brought back most of the divergent-internal-loop cost that
            # per-piece leaves were meant to remove (render time regressed
            # 2.2s -> 14.9s on furball even though BVH build got faster) —
            # the cap bounds the worst case while still merging the common,
            # genuinely-flat 2-piece case.
            var chord = pts[end + 1] - pts[start]
            var chord_len_sq = dot(chord, chord)
            var ok = True
            if chord_len_sq > Float32(1e-16):
                var inv_len = Float32(1.0) / sqrt(chord_len_sq)
                var dir = chord * inv_len
                for k in range(start + 1, end + 1):
                    var v = pts[k] - pts[start]
                    var proj = dot(v, dir)
                    var perp = v - proj * dir
                    if sqrt(dot(perp, perp)) > thresh:
                        ok = False
                        break
            if not ok:
                break
            end += 1
        if write:
            out_first[unsafe_offset=n_groups] = Int32(start)
            out_count[unsafe_offset=n_groups] = Int32(end - start)
        n_groups += 1
        start = end
    return n_groups

# ── Film sensor: white balance ────────────────────────────────────────────────
# pbrt's PixelSensor applies a von Kries (Bradford) chromatic adaptation from
# the illuminant named by the film's "whitebalance" colour temperature to the
# output colour space's white (D65 for sRGB), then scales by an imaging ratio
# of exposuretime * iso / 100. Both are reproduced exactly here for pbrt's
# DEFAULT sensor; a named sensor's measured response curves are not ported
# (see the warning in the Film handler). Returns a 3x3 row-major RGB->RGB
# matrix in lanes 0..8 -- identity when whitebalance is 0 (pbrt's default,
# meaning "no white balancing").

def _film_white_balance_matrix(temp_k: Float32) -> SIMD[DType.float32, 16]:
    var m = SIMD[DType.float32, 16](0)
    m[0] = Float32(1); m[4] = Float32(1); m[8] = Float32(1)
    if temp_k <= Float32(0):
        return m
    # CIE D-illuminant chromaticity locus for the requested temperature.
    var t = Float64(temp_k)
    var x: Float64
    if t <= 7000.0:
        x = -4.6070e9/(t*t*t) + 2.9678e6/(t*t) + 0.09911e3/t + 0.244063
    else:
        x = -2.0064e9/(t*t*t) + 1.9018e6/(t*t) + 0.24748e3/t + 0.237040
    var y = -3.000*x*x + 2.870*x - 0.275

    var src = Array[Float64, 3](fill=0.0)
    src[0] = x/y; src[1] = 1.0; src[2] = (1.0 - x - y)/y
    var dst = Array[Float64, 3](fill=0.0)
    var dx = 0.3127; var dy = 0.3290          # sRGB white (D65)
    dst[0] = dx/dy; dst[1] = 1.0; dst[2] = (1.0 - dx - dy)/dy

    # Bradford LMS<->XYZ, the same matrices pbrt uses.
    var L = Array[Float64, 9](fill=0.0)
    L[0]= 0.8951; L[1]= 0.2664; L[2]=-0.1614
    L[3]=-0.7502; L[4]= 1.7135; L[5]= 0.0367
    L[6]= 0.0389; L[7]=-0.0685; L[8]= 1.0296
    var Li = Array[Float64, 9](fill=0.0)
    Li[0]= 0.986993;   Li[1]=-0.147054;  Li[2]= 0.159963
    Li[3]= 0.432305;   Li[4]= 0.51836;   Li[5]= 0.0492912
    Li[6]=-0.00852866; Li[7]= 0.0400428; Li[8]= 0.968487
    # sRGB primaries.
    var XR = Array[Float64, 9](fill=0.0)
    XR[0]=0.4124564; XR[1]=0.3575761; XR[2]=0.1804375
    XR[3]=0.2126729; XR[4]=0.7151522; XR[5]=0.0721750
    XR[6]=0.0193339; XR[7]=0.1191920; XR[8]=0.9503041
    var RX = Array[Float64, 9](fill=0.0)
    RX[0]= 3.2404542; RX[1]=-1.5371385; RX[2]=-0.4985314
    RX[3]=-0.9692660; RX[4]= 1.8760108; RX[5]= 0.0415560
    RX[6]= 0.0556434; RX[7]=-0.2040259; RX[8]= 1.0572252

    var sl = Array[Float64, 3](fill=0.0)
    var dl = Array[Float64, 3](fill=0.0)
    for r in range(3):
        sl[r] = L[r*3]*src[0] + L[r*3+1]*src[1] + L[r*3+2]*src[2]
        dl[r] = L[r*3]*dst[0] + L[r*3+1]*dst[1] + L[r*3+2]*dst[2]

    # M = RGBfromXYZ * (XYZfromLMS * diag(dl/sl) * LMSfromXYZ) * XYZfromRGB
    var A = Array[Float64, 9](fill=0.0)     # XYZfromLMS * diag
    for r in range(3):
        for c in range(3):
            var g = dl[c] / sl[c] if sl[c] != 0.0 else 1.0
            A[r*3+c] = Li[r*3+c] * g
    var B = Array[Float64, 9](fill=0.0)     # A * LMSfromXYZ
    for r in range(3):
        for c in range(3):
            var acc = 0.0
            for k in range(3): acc += A[r*3+k] * L[k*3+c]
            B[r*3+c] = acc
    var C = Array[Float64, 9](fill=0.0)     # B * XYZfromRGB
    for r in range(3):
        for c in range(3):
            var acc = 0.0
            for k in range(3): acc += B[r*3+k] * XR[k*3+c]
            C[r*3+c] = acc
    for r in range(3):
        for c in range(3):
            var acc = 0.0
            for k in range(3): acc += RX[r*3+k] * C[k*3+c]
            m[r*3+c] = Float32(acc)
    return m

# ── Scene finalization ────────────────────────────────────────────────────────

# GONZALES_CULL_SIZE=<f>: keep only instances whose projected diameter is at least f of the image height.
# Seen from GONZALES_CAMERA_SCENE's camera if set. Writes the kept indices, returns their count.
def _cull_small_instances(s: Pointer[SceneParseState, MutUntrackedOrigin], psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
                          tmpl_bounds: Pointer[Float32, MutUntrackedOrigin], keep: Pointer[Int32, MutUntrackedOrigin]) -> Int:
    var n = len(s[unsafe_offset=0].instance_template_idx)
    var limit = Float32(0)
    try:
        limit = Float32(Float64(env_str["GONZALES_CULL_SIZE"]("0")))
    except:
        pass
    if limit <= Float32(0) or n == 0:
        for k in range(n): keep[unsafe_offset=k] = Int32(k)
        return n
    var px = psc[unsafe_offset=0].camera_to_world[unsafe_offset=12]
    var py = psc[unsafe_offset=0].camera_to_world[unsafe_offset=13]
    var pz = psc[unsafe_offset=0].camera_to_world[unsafe_offset=14]
    var fov = s[unsafe_offset=0].camera_fov
    var env = env_str["GONZALES_CAMERA_SCENE"]()
    if env.byte_length() > 0:
        var cpath = unsafe_alloc[UInt8](env.byte_length() + 1)
        for k in range(env.byte_length()): cpath[unsafe_offset=k] = env.as_bytes()[k]
        cpath[unsafe_offset=env.byte_length()] = UInt8(0)
        var cam = mojo_parse_scene(cpath, False, Pointer[PlyPrefetch, MutUntrackedOrigin].unsafe_dangling())
        cpath.unsafe_free()
        px = cam[unsafe_offset=0].camera_to_world[unsafe_offset=12]
        py = cam[unsafe_offset=0].camera_to_world[unsafe_offset=13]
        pz = cam[unsafe_offset=0].camera_to_world[unsafe_offset=14]
        fov = cam[unsafe_offset=0].camera_fov
    var scale = limit * tan(fov * Float32(3.14159265 / 360.0))
    var n_keep = 0
    for k in range(n):
        var t = Int(s[unsafe_offset=0].instance_template_idx[k]) * 6
        var hx = Float32(0.5) * (tmpl_bounds[unsafe_offset=t + 3] - tmpl_bounds[unsafe_offset=t])
        var hy = Float32(0.5) * (tmpl_bounds[unsafe_offset=t + 4] - tmpl_bounds[unsafe_offset=t + 1])
        var hz = Float32(0.5) * (tmpl_bounds[unsafe_offset=t + 5] - tmpl_bounds[unsafe_offset=t + 2])
        var cx = tmpl_bounds[unsafe_offset=t] + hx; var cy = tmpl_bounds[unsafe_offset=t + 1] + hy; var cz = tmpl_bounds[unsafe_offset=t + 2] + hz
        var b = k * 16
        var m = s[unsafe_offset=0].instance_obj_to_world.unsafe_ptr().unsafe_offset(b)
        var wx = m[unsafe_offset=0]*cx + m[unsafe_offset=4]*cy + m[unsafe_offset=8]*cz + m[unsafe_offset=12] - px
        var wy = m[unsafe_offset=1]*cx + m[unsafe_offset=5]*cy + m[unsafe_offset=9]*cz + m[unsafe_offset=13] - py
        var wz = m[unsafe_offset=2]*cx + m[unsafe_offset=6]*cy + m[unsafe_offset=10]*cz + m[unsafe_offset=14] - pz
        var ax = m[unsafe_offset=0]*hx; var ay = m[unsafe_offset=1]*hx; var az = m[unsafe_offset=2]*hx
        var bx = m[unsafe_offset=4]*hy; var by = m[unsafe_offset=5]*hy; var bz = m[unsafe_offset=6]*hy
        var gx = m[unsafe_offset=8]*hz; var gy = m[unsafe_offset=9]*hz; var gz = m[unsafe_offset=10]*hz
        var r = sqrt(ax*ax + ay*ay + az*az + bx*bx + by*by + bz*bz + gx*gx + gy*gy + gz*gz)
        var d = sqrt(wx*wx + wy*wy + wz*wz) - r
        if d <= Float32(0) or r >= scale * d:
            keep[unsafe_offset=n_keep] = Int32(k)
            n_keep += 1
    print("Instance culling: kept", n_keep, "of", n, "instances (size limit", limit, "of the image height)")
    return n_keep


def finalize_scene(s: Pointer[SceneParseState, MutUntrackedOrigin],
                 psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
                 verbose: Bool = False,
                 curves_apart: Bool = False):     # the curves stay out of the BVHs: the GPU builds their clusters

    load_subdiv_meshes(s)   # displaced subdivision meshes, now that the instances are known

    # ---- Camera matrices ----
    var c2w = unsafe_alloc[Float32](16)
    var cam2w_tmp = unsafe_alloc[Float32](16)
    for i in range(16): cam2w_tmp[unsafe_offset=i] = s[unsafe_offset=0].cam2w_raw[i]
    _ = matrix_invert(cam2w_tmp, c2w)
    cam2w_tmp.unsafe_free()
    psc[unsafe_offset=0].camera_to_world = c2w

    if verbose:
        print("=== GONZALES DEBUG: Scene Summary ===")
        print("  Camera position (c2w col3):", c2w[unsafe_offset=12], c2w[unsafe_offset=13], c2w[unsafe_offset=14])
        print("  Camera forward (-Z):", -c2w[unsafe_offset=8], -c2w[unsafe_offset=9], -c2w[unsafe_offset=10])
        print("  Camera FOV:", s[unsafe_offset=0].camera_fov)
        print("  Film:", s[unsafe_offset=0].film_w, "x", s[unsafe_offset=0].film_h)
        print("  Meshes:", len(s[unsafe_offset=0].meshes))
        print("  Named materials:", len(s[unsafe_offset=0].named_materials))
        print("=== END DEBUG ===")

    var cts = unsafe_alloc[Float32](16)
    make_perspective_matrix(s[unsafe_offset=0].camera_fov, Float32(0.01), cts)

    var frame = Float32(s[unsafe_offset=0].film_w) / Float32(s[unsafe_offset=0].film_h)
    var smin_x: Float32; var smax_x: Float32
    var smin_y: Float32; var smax_y: Float32
    if frame >= Float32(1):
        smin_x = -frame; smax_x = frame; smin_y = Float32(-1); smax_y = Float32(1)
    else:
        smin_x = Float32(-1); smax_x = Float32(1)
        smin_y = -Float32(1)/frame; smax_y = Float32(1)/frame

    var str_mat = unsafe_alloc[Float32](16)
    make_screen_to_raster(s[unsafe_offset=0].film_w, s[unsafe_offset=0].film_h,
                                smin_x, smax_x, smin_y, smax_y, str_mat)

    var rts = unsafe_alloc[Float32](16)
    _ = matrix_invert(str_mat, rts)

    var cts_inv = unsafe_alloc[Float32](16)
    _ = matrix_invert(cts, cts_inv)

    var r2c = unsafe_alloc[Float32](16)
    matrix_multiply(cts_inv, rts, r2c)
    psc[unsafe_offset=0].raster_to_camera = r2c

    cts.unsafe_free(); str_mat.unsafe_free(); rts.unsafe_free(); cts_inv.unsafe_free()

    # ---- Materials ----
    # A Shape parsed with no active Material directive keeps cur_attr.mat_idx at
    # its -1 "unset" sentinel (parse_types.mojo's SceneParseState init). PBRT's
    # own default in that case is a plain 50%-grey diffuse material (see
    # DiffuseMaterial::Create's `reflectance` fallback) — NOT whatever happens to
    # be the first Material statement encountered in the file. Previously -1 was
    # clamped to material index 0 below, so an unrelated shape silently borrowed
    # material index 0's appearance (e.g. ganesha.pbrt's floor, parsed before the
    # scene's sole "coateddiffuse" Material statement, rendered with Ganesha's
    # near-mirror coat instead of a matte grey floor). Only append the synthetic
    # default when something actually needs it.
    var needs_default_mat = False
    for i in range(len(s[unsafe_offset=0].meshes)):
        if s[unsafe_offset=0].meshes[i].mat_idx == Int32(-1) and not s[unsafe_offset=0].meshes[i].is_area_light:
            needs_default_mat = True
            break
    if not needs_default_mat:
        for i in range(len(s[unsafe_offset=0].spheres_mat)):
            if s[unsafe_offset=0].spheres_mat[i] == Int32(-1):
                needs_default_mat = True
                break
    if not needs_default_mat:
        for i in range(len(s[unsafe_offset=0].curves_mat)):
            var curve_is_al = i < len(s[unsafe_offset=0].curves_al) and s[unsafe_offset=0].curves_al[i]
            if s[unsafe_offset=0].curves_mat[i] == Int32(-1) and not curve_is_al:
                needs_default_mat = True
                break
    var default_mat_idx = Int32(-1)
    if needs_default_mat:
        var default_nm = NamedMaterial(String("__default_diffuse__"))
        default_nm.kind = MatKind.diffuse
        default_nm.albedo = RGB(Float32(0.5), Float32(0.5), Float32(0.5))
        s[unsafe_offset=0].named_materials.append(default_nm^)
        default_mat_idx = Int32(len(s[unsafe_offset=0].named_materials) - 1)

    var n_regular = len(s[unsafe_offset=0].named_materials)
    _wrap_world_meshes(s)
    _merge_template_meshes(s, default_mat_idx)

    var n_al_mesh = 0
    for i in range(len(s[unsafe_offset=0].meshes)):
        if s[unsafe_offset=0].meshes[i].is_area_light:
            n_al_mesh += 1

    # Curve area lights (see curves_al/curves_al_rgb) get their own synthetic
    # material slots too, right after the mesh area-light slots — one per
    # emissive curve *segment* (a `Shape "curve"` directive splits into
    # several local B-spline segments, see curves_mat; they all share the
    # same cur_attr.al_rgb at parse time, so this is simply the simplest
    # correct granularity, not a meaningful dedup opportunity lost).
    var n_al_curve = 0
    for i in range(len(s[unsafe_offset=0].curves_al)):
        if s[unsafe_offset=0].curves_al[i]:
            n_al_curve += 1

    var n_al = n_al_mesh + n_al_curve
    var n_mats = n_regular + n_al

    # "measured" materials: dedup by resolved .bsdf path, load each unique
    # file once via the real tensor-file loader (measured_bsdf.mojo). Stage 1
    # of the real-MeasuredBxDF port — shading doesn't consume this yet
    # (material_builder.mojo still routes "measured" through the approximate
    # conductor path); this just populates measured_brdfs/measured_idx so
    # Stage 2 can flip the switch without further parser changes.
    var measured_paths = List[String]()
    var measured_ok    = List[Bool]()
    var measured_list  = List[MeasuredBRDF]()
    for i in range(n_regular):
        var mpath = s[unsafe_offset=0].named_materials[i].measured_bsdf_path
        if mpath == "":
            continue
        var already = False
        for j in range(len(measured_paths)):
            if measured_paths[j] == mpath:
                already = True
                break
        if already:
            continue
        var (mok, mb) = load_measured_brdf_full(mpath)
        if not mok:
            print("Warning: could not load full measured BRDF '" + mpath + "' (real MeasuredBxDF unavailable, using approximation)")
        measured_paths.append(mpath)
        measured_ok.append(mok)
        measured_list.append(mb)
    psc[unsafe_offset=0].measured_count = Int32(len(measured_list))
    var measured_brdfs_buf = unsafe_alloc[MeasuredBRDF](max(len(measured_list), 1))
    for i in range(len(measured_list)):
        measured_brdfs_buf[unsafe_offset=i] = measured_list[i]
    psc[unsafe_offset=0].measured_brdfs = measured_brdfs_buf

    var mats = unsafe_alloc[Material](max(n_mats, 1))
    for i in range(max(n_mats, 1)):
        mats[unsafe_offset=i].emit_tex_idx = Int32(-1)       # unsafe_alloc does not zero; only regular materials emit
    for i in range(n_regular):
        var nm3 = s[unsafe_offset=0].named_materials[i]
        var material_kind = nm3.kind
        var ior = nm3.ior
        mats[unsafe_offset=i].type = material_kind
        mats[unsafe_offset=i].tex_idx = nm3.tex_idx
        mats[unsafe_offset=i].roughU  = nm3.roughness_u
        mats[unsafe_offset=i].roughV  = nm3.roughness_v
        mats[unsafe_offset=i].normal_tex_idx = nm3.normal_tex_idx
        mats[unsafe_offset=i].bump_tex_idx = nm3.bump_tex_idx
        mats[unsafe_offset=i].bump_scale = nm3.bump_scale
        mats[unsafe_offset=i].tex_scale = nm3.tex_scale
        mats[unsafe_offset=i].dt_tex_lobes = nm3.dt_tex_lobes
        mats[unsafe_offset=i].sss_mean_refl = nm3.sss_mean_refl
        mats[unsafe_offset=i].tex_bias = nm3.tex_bias
        mats[unsafe_offset=i].rough_tex_idx = nm3.rough_tex_idx
        mats[unsafe_offset=i].rough_scale = nm3.rough_scale
        mats[unsafe_offset=i].rough_bias = nm3.rough_bias
        mats[unsafe_offset=i].emit_tex_idx = nm3.emit_tex_idx
        mats[unsafe_offset=i].medium_interface_idx = Int32(-1)
        # `mats` comes from unsafe_alloc, which does NOT zero. Every other
        # field is assigned below, but sss_boundary was only ever written on
        # the medium-interface duplication path further down -- so a material
        # with no medium kept whatever byte happened to be on the heap, and
        # that byte differs per process run. It is read as a plain
        # `!= 0` flag, so ~2/3 of this corpus's materials claimed to be
        # subsurface boundaries at random. See
        # project_sppm_nondeterministic_photon_pass memory: barcelona's water
        # flipped between refracting and absorbing every photon on it.
        mats[unsafe_offset=i].sss_boundary = Int8(0)
        mats[unsafe_offset=i].sss_walk = Int8(0)
        if nm3.measured_bsdf_path == "":
            mats[unsafe_offset=i].measured_idx = Int32(-1)
        else:
            var midx = Int32(-1)
            for j in range(len(measured_paths)):
                if measured_paths[j] == nm3.measured_bsdf_path:
                    if measured_ok[j]:
                        midx = Int32(j)
                    break
            mats[unsafe_offset=i].measured_idx = midx
            if midx >= Int32(0):
                # Real MeasuredBxDF loaded successfully -- route through the
                # real algorithm (shading.mojo's shade_measured) instead of
                # material_builder.mojo's achromatic rough-conductor
                # approximation (material_kind, still MatKind.conductor,
                # stays as the graceful fallback for a load failure above).
                mats[unsafe_offset=i].type = MatKind.measured
        mats[unsafe_offset=i].checker_tex1   = nm3.checker_tex1
        mats[unsafe_offset=i].checker_tex2   = nm3.checker_tex2
        mats[unsafe_offset=i].checker_uscale = nm3.checker_uscale
        mats[unsafe_offset=i].checker_vscale = nm3.checker_vscale
        if material_kind == MatKind.dielectric:
            mats[unsafe_offset=i].albedo = RGB(ior, Float32(0), Float32(0))
            mats[unsafe_offset=i].emission = RGB(Float32(0))
            if nm3.sss_medium_idx >= Int32(0):
                # pbrt's subsurface: the path tracer walks the interior as Cycles does (Material.sss_walk_interior).
                var k = Int(nm3.sss_medium_idx)
                ref ps = s[unsafe_offset=0]
                var sa = RGB(ps.med_sa[3 * k], ps.med_sa[3 * k + 1], ps.med_sa[3 * k + 2])
                var ss = RGB(ps.med_ss[3 * k], ps.med_ss[3 * k + 1], ps.med_ss[3 * k + 2])
                mats[unsafe_offset=i].sss_walk = Int8(1)
                mats[unsafe_offset=i].checker_tex1 = sa
                mats[unsafe_offset=i].checker_tex2 = ss
                mats[unsafe_offset=i].checker_uscale = ps.med_g[k]
        elif material_kind == MatKind.coated_diffuse:
            mats[unsafe_offset=i].albedo = nm3.albedo
            # The coat's eta and thickness, and 1 for Cycles' Principled layering (shading.mojo _shade_principled).
            mats[unsafe_offset=i].emission = RGB(ior, nm3.coat_thickness, Float32(1) if nm3.principled else Float32(0))
            if nm3.sss_weight > Float32(0) and nm3.tex_idx != Int32(-2):
                mats[unsafe_offset=i].sss_walk = Int8(1)
                mats[unsafe_offset=i].checker_tex1 = nm3.sss_mfp
                mats[unsafe_offset=i].checker_tex2 = RGB(nm3.sss_g, nm3.sss_weight, Float32(nm3.sss_van_de_hulst))
        elif material_kind == MatKind.coated_conductor:
            mats[unsafe_offset=i].albedo = nm3.albedo
            mats[unsafe_offset=i].emission = RGB(ior, nm3.coat_thickness, nm3.coat_alpha)   # the coat's eta, thickness and alpha
        elif material_kind == MatKind.thin_dielectric:
            mats[unsafe_offset=i].albedo = RGB(ior, Float32(0), Float32(0))
            mats[unsafe_offset=i].emission = RGB(Float32(0))
        elif material_kind == MatKind.mix:
            var idx1 = Int32(0)
            var idx2 = Int32(0)
            for j in range(n_regular):
                if s[unsafe_offset=0].named_materials[j].name == nm3.mix_name1: idx1 = Int32(j)
                if s[unsafe_offset=0].named_materials[j].name == nm3.mix_name2: idx2 = Int32(j)
            mats[unsafe_offset=i].tex_idx = (idx2 << 16) | (idx1 & Int32(0xFFFF))
            mats[unsafe_offset=i].roughU  = nm3.mix_amount
            mats[unsafe_offset=i].albedo  = nm3.albedo
            mats[unsafe_offset=i].emission = RGB(Float32(0))
        elif material_kind == MatKind.diffuse_transmit:
            mats[unsafe_offset=i].albedo = nm3.albedo
            mats[unsafe_offset=i].emission = nm3.transmittance
        elif material_kind == MatKind.hair:
            mats[unsafe_offset=i].albedo = nm3.albedo   # sigma_a per channel (absorption coefficient)
            mats[unsafe_offset=i].emission = RGB(nm3.ior, nm3.hair_alpha, Float32(0))  # cuticle IOR and scale tilt
            if nm3.roughness_u == Float32(0):
                mats[unsafe_offset=i].roughU = Float32(0.3)  # betaM default
            else:
                mats[unsafe_offset=i].roughU = nm3.roughness_u
            if nm3.roughness_v == Float32(0):
                mats[unsafe_offset=i].roughV = Float32(0.3)  # betaN default
            else:
                mats[unsafe_offset=i].roughV = nm3.roughness_v
            mats[unsafe_offset=i].type = MatKind.hair
        else:
            mats[unsafe_offset=i].albedo = nm3.albedo
            mats[unsafe_offset=i].emission = RGB(Float32(0))

    # ---- Meshes + area lights ----
    var n_meshes = len(s[unsafe_offset=0].meshes)
    var meshes   = unsafe_alloc[TriangleMesh](max(n_meshes, 1))
    var out_pts  = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](max(n_meshes, 1))
    var out_vis  = unsafe_alloc[Pointer[Int32, MutUntrackedOrigin]](max(n_meshes, 1))
    var out_fis  = unsafe_alloc[Pointer[Int32, MutUntrackedOrigin]](max(n_meshes, 1))
    var out_nv    = unsafe_alloc[Int32](max(n_meshes, 1))
    var out_nt    = unsafe_alloc[Int32](max(n_meshes, 1))
    var out_uv_nv = unsafe_alloc[Int32](max(n_meshes, 1))
    var out_nrm_nv = unsafe_alloc[Int32](max(n_meshes, 1))

    # al_list (used for NEE light sampling) covers mesh area lights (kind=0,
    # filled below) AND curve area lights (kind=1, appended once curve_buf
    # is built further down in "Native curves") — sized for both up front
    # since it's one contiguous allocation.
    var al_list  = unsafe_alloc[AreaLight](max(n_al_mesh + n_al_curve, 1))
    var lt_bounds = List[LightBounds]()   # one per emissive triangle and curve light, see light_tree.mojo
    var lt_base = List[Int]()
    var al_count = Int32(0)
    var al_mat_base = n_regular

    for i in range(n_meshes):
        ref ma = s[unsafe_offset=0].meshes[i]
        var nv = len(ma.points) // 4
        var nt = len(ma.face_idxs)
        var pts_c = unsafe_alloc[Float32](max(nv * 4, 1))
        for vi in range(nv * 4): pts_c[unsafe_offset=vi] = ma.points[vi]
        var vis_c = unsafe_alloc[Int32](max(nt * 3, 1))
        for ti2 in range(nt * 3): vis_c[unsafe_offset=ti2] = Int32(ma.vert_idxs[ti2])
        var fis_c = unsafe_alloc[Int32](max(nt, 1))
        for ti2 in range(nt): fis_c[unsafe_offset=ti2] = Int32(ma.face_idxs[ti2])
        meshes[unsafe_offset=i].materials = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        if len(ma.tri_mats) == nt and nt > 0:
            # A merged template: face ids are final already, and each triangle has its own material.
            var mats_c = unsafe_alloc[Int32](nt)
            for ti2 in range(nt): mats_c[unsafe_offset=ti2] = ma.tri_mats[ti2]
            meshes[unsafe_offset=i].materials = mats_c
        elif ma.mat_idx >= Int32(0) and Int(ma.mat_idx) < n_regular and s[unsafe_offset=0].named_materials[Int(ma.mat_idx)].ptex_file.byte_length() > 0:
            # Ptex material: faceIndices holds each triangle's Ptex face id (0 without ids, as in pbrt).
            var have_fids = len(ma.ptex_faces) == nt
            for ti2 in range(nt): fis_c[unsafe_offset=ti2] = ma.ptex_faces[ti2] if have_fids else Int32(0)
        out_pts[unsafe_offset=i] = pts_c
        out_vis[unsafe_offset=i] = vis_c
        out_fis[unsafe_offset=i] = fis_c
        out_nv[unsafe_offset=i]  = Int32(nv)
        out_nt[unsafe_offset=i]  = Int32(nt)
        meshes[unsafe_offset=i].points        = pts_c
        meshes[unsafe_offset=i].vertexIndices = vis_c
        meshes[unsafe_offset=i].faceIndices   = fis_c
        meshes[unsafe_offset=i].uv_corners = Int32(0)
        meshes[unsafe_offset=i].quads = Int32(0)
        # A soup of quads each mapped to its own unit square (every Ptex mesh of a production scene): the
        # coordinates follow from the vertex index and are not stored (primitives.mesh_uv).
        var corners = len(ma.uvs) >= nv * 2 and nv > 0 and nv % 4 == 0
        if corners:
            for vi2 in range(nv):
                var cn = vi2 & 3
                if ma.uvs[vi2 * 2] != (Float32(1) if (cn == 1 or cn == 2) else Float32(0)) or ma.uvs[vi2 * 2 + 1] != (Float32(1) if cn >= 2 else Float32(0)):
                    corners = False
                    break
        if corners:
            meshes[unsafe_offset=i].uvs = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            meshes[unsafe_offset=i].uv_corners = Int32(1)
            out_uv_nv[unsafe_offset=i] = Int32(0)
        elif len(ma.uvs) >= nv * 2:
            var uv_c = unsafe_alloc[Float32](nv * 2)
            for ui in range(nv * 2): uv_c[unsafe_offset=ui] = ma.uvs[ui]
            meshes[unsafe_offset=i].uvs = uv_c
            out_uv_nv[unsafe_offset=i] = Int32(nv)
        else:
            meshes[unsafe_offset=i].uvs = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            out_uv_nv[unsafe_offset=i] = Int32(0)
        meshes[unsafe_offset=i].alpha_const = ma.alpha_const
        meshes[unsafe_offset=i].emit_two_sided = Int32(1) if (ma.is_area_light and ma.al_two_sided) else Int32(0)
        if ma.alpha_mask >= Int32(0):
            var am = Int(ma.alpha_mask)
            meshes[unsafe_offset=i].alpha   = s[unsafe_offset=0].alpha_mask_data[am]
            meshes[unsafe_offset=i].alpha_w = s[unsafe_offset=0].alpha_mask_w[am]
            meshes[unsafe_offset=i].alpha_h = s[unsafe_offset=0].alpha_mask_h[am]
        else:
            meshes[unsafe_offset=i].alpha   = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            meshes[unsafe_offset=i].alpha_w = Int32(0)
            meshes[unsafe_offset=i].alpha_h = Int32(0)
        meshes[unsafe_offset=i].disp = Pointer[DisplacedMesh, MutUntrackedOrigin].unsafe_dangling()
        if ma.disp_idx >= Int32(0):
            var dm = unsafe_alloc[DisplacedMesh](1)
            dm[unsafe_offset=0] = s[unsafe_offset=0].disp_meshes[Int(ma.disp_idx)]
            meshes[unsafe_offset=i].disp = dm
        meshes[unsafe_offset=i].subdiv = Pointer[SubdivSurface, MutUntrackedOrigin].unsafe_dangling()
        if ma.subdiv_idx >= Int32(0):
            meshes[unsafe_offset=i].subdiv = subdiv_host_surface(s, Int(ma.subdiv_idx))
        meshes[unsafe_offset=i].patches = Pointer[BezierPatch, MutUntrackedOrigin].unsafe_dangling()
        if nt > 0 and len(ma.patch_cp) >= nt * 48:
            var pa = unsafe_alloc[BezierPatch](nt)
            for k in range(nt):
                var x = SIMD[DType.float32, 16](0); var y = SIMD[DType.float32, 16](0); var z = SIMD[DType.float32, 16](0)
                for c in range(16):
                    x[c] = ma.patch_cp[k * 48 + c * 3]; y[c] = ma.patch_cp[k * 48 + c * 3 + 1]; z[c] = ma.patch_cp[k * 48 + c * 3 + 2]
                pa[unsafe_offset=k] = BezierPatch(x, y, z)
            meshes[unsafe_offset=i].patches = pa
        if len(ma.normals) >= nv * 3:
            var nrm_c = unsafe_alloc[Float32](nv)   # one encoded word a vertex, see TriangleMesh.normals
            var nrm_w = nrm_c.unsafe_bitcast[UInt32]()
            for ni in range(nv): nrm_w[unsafe_offset=ni] = encode_normal(ma.normals[ni * 3], ma.normals[ni * 3 + 1], ma.normals[ni * 3 + 2])
            meshes[unsafe_offset=i].normals = nrm_c
            out_nrm_nv[unsafe_offset=i] = Int32(nv)
        else:
            meshes[unsafe_offset=i].normals = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            out_nrm_nv[unsafe_offset=i] = Int32(0)

        if ma.is_area_light:
            var al_idx = Int(al_count)
            var em = ma.al_rgb
            var t_area  = Float32(0.0)
            var tri_cdf = unsafe_alloc[Float32](max(nt, 1))   # see AreaLight.tri_cdf
            for ti in range(nt):
                var vi0 = Int(vis_c[unsafe_offset=ti*3+0]) * 4
                var vi1 = Int(vis_c[unsafe_offset=ti*3+1]) * 4
                var vi2 = Int(vis_c[unsafe_offset=ti*3+2]) * 4
                var ex = pts_c[unsafe_offset=vi1+0] - pts_c[unsafe_offset=vi0+0]
                var ey = pts_c[unsafe_offset=vi1+1] - pts_c[unsafe_offset=vi0+1]
                var ez = pts_c[unsafe_offset=vi1+2] - pts_c[unsafe_offset=vi0+2]
                var fx = pts_c[unsafe_offset=vi2+0] - pts_c[unsafe_offset=vi0+0]
                var fy = pts_c[unsafe_offset=vi2+1] - pts_c[unsafe_offset=vi0+1]
                var fz = pts_c[unsafe_offset=vi2+2] - pts_c[unsafe_offset=vi0+2]
                var cxv = ey*fz - ez*fy
                var cyv = ez*fx - ex*fz
                var czv = ex*fy - ey*fx
                t_area += Float32(0.5) * sqrt(cxv*cxv + cyv*cyv + czv*czv)
                tri_cdf[unsafe_offset=ti] = t_area
            for ti in range(nt):
                tri_cdf[unsafe_offset=ti] = tri_cdf[unsafe_offset=ti] / t_area if t_area > Float32(0) else Float32(ti + 1) / Float32(nt)
            if nt > 0:
                tri_cdf[unsafe_offset=nt - 1] = Float32(1)   # exact, whatever the rounding
            lt_base.append(len(lt_bounds))
            var em_max = max(em.r, max(em.g, em.b)) * PI * (Float32(2) if ma.al_two_sided else Float32(1))
            for ti in range(nt):
                var vid = Array[Int, 3](fill=0)
                var q = Array[Vec3f, 3](fill=Vec3f(Float32(0)))
                for k in range(3):
                    vid[k] = Int(vis_c[unsafe_offset=ti*3+k])
                    q[k] = Vec3f(pts_c[unsafe_offset=vid[k]*4], pts_c[unsafe_offset=vid[k]*4+1], pts_c[unsafe_offset=vid[k]*4+2])
                var gn = cross(q[1] - q[0], q[2] - q[0])
                var gl = sqrt(dot(gn, gn))
                var two = ma.al_two_sided
                if gl > Float32(0):
                    gn = gn * (Float32(1) / gl)
                # The emitting side follows the interpolated normal (_emitter_face_normal): vertices that disagree make both sides emit.
                if len(ma.normals) > 0:
                    var pos = 0
                    var neg = 0
                    for k in range(3):
                        var d = gn.x * ma.normals[vid[k]*3] + gn.y * ma.normals[vid[k]*3+1] + gn.z * ma.normals[vid[k]*3+2]
                        if d > Float32(0):
                            pos += 1
                        elif d < Float32(0):
                            neg += 1
                    if pos == 0 and neg > 0:
                        gn = -gn
                    elif pos > 0 and neg > 0:
                        two = True
                lt_bounds.append(LightBounds(
                    Vec3f(min(q[0].x, min(q[1].x, q[2].x)), min(q[0].y, min(q[1].y, q[2].y)), min(q[0].z, min(q[1].z, q[2].z))),
                    Vec3f(max(q[0].x, max(q[1].x, q[2].x)), max(q[0].y, max(q[1].y, q[2].y)), max(q[0].z, max(q[1].z, q[2].z))),
                    gn, em_max * Float32(0.5) * gl, Float32(1), Float32(0), two))
            al_list[unsafe_offset=al_idx].tri_cdf    = tri_cdf
            al_list[unsafe_offset=al_idx].meshIdx    = Int32(i)
            al_list[unsafe_offset=al_idx].n_tris     = Int32(nt)
            al_list[unsafe_offset=al_idx].emission   = em
            al_list[unsafe_offset=al_idx].total_area = t_area
            al_list[unsafe_offset=al_idx].kind       = Int8(0)
            al_list[unsafe_offset=al_idx]._pad0      = Int8(1) if ma.al_two_sided else Int8(0)
            mats[unsafe_offset=al_mat_base + al_idx].type     = MatKind.lamp if ma.al_transparent else Int8(2)
            mats[unsafe_offset=al_mat_base + al_idx].albedo   = RGB(Float32(0))
            mats[unsafe_offset=al_mat_base + al_idx].emission = em
            mats[unsafe_offset=al_mat_base + al_idx].tex_idx  = Int32(-1)
            mats[unsafe_offset=al_mat_base + al_idx].roughU   = Float32(1) if ma.al_hidden else Float32(0)   # Material.lamp_hidden
            mats[unsafe_offset=al_mat_base + al_idx].roughV   = Float32(0)
            mats[unsafe_offset=al_mat_base + al_idx].normal_tex_idx = Int32(-1)
            mats[unsafe_offset=al_mat_base + al_idx].bump_tex_idx = Int32(-1)
            mats[unsafe_offset=al_mat_base + al_idx].bump_scale = Float32(1)
            mats[unsafe_offset=al_mat_base + al_idx].tex_scale = RGB(Float32(1))
            mats[unsafe_offset=al_mat_base + al_idx].sss_mean_refl = RGB(Float32(1))
            mats[unsafe_offset=al_mat_base + al_idx].tex_bias = RGB(Float32(0))
            mats[unsafe_offset=al_mat_base + al_idx].rough_tex_idx = Int32(-1)
            mats[unsafe_offset=al_mat_base + al_idx].medium_interface_idx = Int32(-1)
            mats[unsafe_offset=al_mat_base + al_idx].measured_idx = Int32(-1)
            al_count += 1

    # ---- Curve area light material slots ----
    # Each emissive curve segment gets its own synthetic material slot here
    # (used by the direct-hit path in shade_nee_core), same as before. Their
    # AreaLight/NEE entries (al_list[n_al_mesh:]) are appended further down
    # in "Native curves" once curve_buf/curve_n_pieces exist — total_area
    # needs the curve's actual piece tessellation (curve_light_tube_area).
    var curve_al_mat_idx = unsafe_alloc[Int32](max(len(s[unsafe_offset=0].curves_al), 1))
    var curve_al_running = Int32(0)
    for ci in range(len(s[unsafe_offset=0].curves_al)):
        if s[unsafe_offset=0].curves_al[ci]:
            var slot = al_mat_base + n_al_mesh + Int(curve_al_running)
            curve_al_mat_idx[unsafe_offset=ci] = Int32(slot)
            var em = s[unsafe_offset=0].curves_al_rgb[ci]
            mats[unsafe_offset=slot].type     = MatKind.area_light
            mats[unsafe_offset=slot].albedo   = RGB(Float32(0))
            mats[unsafe_offset=slot].emission = em
            mats[unsafe_offset=slot].tex_idx  = Int32(-1)
            mats[unsafe_offset=slot].roughU   = Float32(0)
            mats[unsafe_offset=slot].roughV   = Float32(0)
            mats[unsafe_offset=slot].normal_tex_idx = Int32(-1)
            mats[unsafe_offset=slot].bump_tex_idx = Int32(-1)
            mats[unsafe_offset=slot].bump_scale = Float32(1)
            mats[unsafe_offset=slot].tex_scale = RGB(Float32(1))
            mats[unsafe_offset=slot].tex_bias = RGB(Float32(0))
            mats[unsafe_offset=slot].rough_tex_idx = Int32(-1)
            mats[unsafe_offset=slot].medium_interface_idx = Int32(-1)
            mats[unsafe_offset=slot].measured_idx = Int32(-1)
            curve_al_running += 1
        else:
            curve_al_mat_idx[unsafe_offset=ci] = Int32(-1)

    # ---- BVH construction ----
    var n_with_mi = 0
    for mi in range(n_meshes):
        if s[unsafe_offset=0].meshes[mi].inside_medium >= Int32(0) or s[unsafe_offset=0].meshes[mi].outside_medium >= Int32(0):
            n_with_mi += 1
    for si in range(len(s[unsafe_offset=0].spheres_cx)):
        if s[unsafe_offset=0].spheres_inside_med[si] >= Int32(0) or s[unsafe_offset=0].spheres_outside_med[si] >= Int32(0):
            n_with_mi += 1

    if n_with_mi > 0:
        var expanded_n = n_mats + n_with_mi
        var new_mats = unsafe_alloc[Material](expanded_n)
        for ci in range(n_mats):
            new_mats[unsafe_offset=ci] = mats[unsafe_offset=ci]
        mats.unsafe_free()
        mats = new_mats

        var iface_buf = unsafe_alloc[MediumInterface](n_with_mi)
        var dup_idx = n_mats
        var iface_idx = 0

        # An interface whose INTERIOR is a subsurface medium marks its
        # material, so shade_dielectric can keep the resulting boundary
        # events off the maxdepth budget (see Material.sss_boundary).
        def _ins_is_sss(ins: Int32) {imm} -> Int8:
            if ins < Int32(0): return Int8(0)
            if Int(ins) >= len(s[unsafe_offset=0].med_is_sss): return Int8(0)
            return Int8(1) if s[unsafe_offset=0].med_is_sss[Int(ins)] != Int32(0) else Int8(0)

        for mi in range(n_meshes):
            var ins = s[unsafe_offset=0].meshes[mi].inside_medium
            var out = s[unsafe_offset=0].meshes[mi].outside_medium
            if ins < Int32(0) and out < Int32(0): continue
            var orig_mat = Int(s[unsafe_offset=0].meshes[mi].mat_idx)
            if orig_mat < 0: continue
            mats[unsafe_offset=dup_idx] = mats[unsafe_offset=orig_mat]
            mats[unsafe_offset=dup_idx].medium_interface_idx = Int32(iface_idx)
            mats[unsafe_offset=dup_idx].sss_boundary = _ins_is_sss(ins)
            iface_buf[unsafe_offset=iface_idx] = MediumInterface(ins, out)
            s[unsafe_offset=0].meshes[mi].mat_idx = Int32(dup_idx)
            dup_idx += 1
            iface_idx += 1

        for si in range(len(s[unsafe_offset=0].spheres_cx)):
            var ins = s[unsafe_offset=0].spheres_inside_med[si]
            var out = s[unsafe_offset=0].spheres_outside_med[si]
            if ins < Int32(0) and out < Int32(0): continue
            var orig_mat = Int(s[unsafe_offset=0].spheres_mat[si])
            if orig_mat < 0: continue
            mats[unsafe_offset=dup_idx] = mats[unsafe_offset=orig_mat]
            mats[unsafe_offset=dup_idx].medium_interface_idx = Int32(iface_idx)
            mats[unsafe_offset=dup_idx].sss_boundary = _ins_is_sss(ins)
            iface_buf[unsafe_offset=iface_idx] = MediumInterface(ins, out)
            s[unsafe_offset=0].spheres_mat[si] = Int32(dup_idx)
            dup_idx += 1
            iface_idx += 1

        n_mats = dup_idx
        psc[unsafe_offset=0].medium_ifaces = iface_buf
        psc[unsafe_offset=0].medium_iface_count = Int32(iface_idx)
    else:
        psc[unsafe_offset=0].medium_ifaces = Pointer[MediumInterface, MutUntrackedOrigin].unsafe_dangling()
        psc[unsafe_offset=0].medium_iface_count = Int32(0)

    var total_tris = Int32(0)
    for i in range(n_meshes):
        if not s[unsafe_offset=0].meshes[i].is_object_template:
            total_tris += Int32(len(s[unsafe_offset=0].meshes[i].face_idxs))

    # Native curves: precompute per-curve piece count via the same flatness
    # test used for the Curve upload below, then greedily merge adjacent
    # flat-enough pieces of each curly curve into single BVH leaves (see
    # _curve_greedy_groups) so the leaf count stays close to the number of
    # visually-distinct bends, not always CURVE_N_PIECES.
    var n_curves = Int32(len(s[unsafe_offset=0].curves_mat))
    # The template a curve belongs to, -1 for one placed directly in the scene.
    var curve_tmpl = unsafe_alloc[Int32](max(Int(n_curves), 1))
    for i in range(Int(n_curves)): curve_tmpl[unsafe_offset=i] = Int32(-1)
    for t in range(len(s[unsafe_offset=0].object_curve_start)):
        for i in range(Int(s[unsafe_offset=0].object_curve_start[t]), Int(s[unsafe_offset=0].object_curve_end[t])):
            curve_tmpl[unsafe_offset=i] = Int32(t)
    var curve_n_pieces = unsafe_alloc[Int32](max(Int(n_curves), 1))
    var curve_group_base = unsafe_alloc[Int32](max(Int(n_curves), 1))
    var total_curve_groups = Int32(0)
    # Never dereferenced (the counting pass below only counts groups; the
    # write=False branch of _curve_greedy_groups skips all writes) — just
    # needs to be a valid, non-dangling pointer to satisfy the signature.
    var count_pass_scratch = unsafe_alloc[Int32](1)
    comptime CURVE_CHUNK = 65536                     # curves a parallel task takes
    var n_curve_chunks = (Int(n_curves) + CURVE_CHUNK - 1) // CURVE_CHUNK

    def count_chunk(chunk: Int) {imm}:
        for i in range(chunk * CURVE_CHUNK, min(chunk * CURVE_CHUNK + CURVE_CHUNK, Int(n_curves))):
            var cb = i * 12
            var cx0 = s[unsafe_offset=0].curves_cp[cb+0]; var cy0 = s[unsafe_offset=0].curves_cp[cb+1]; var cz0 = s[unsafe_offset=0].curves_cp[cb+2]
            var cx3 = s[unsafe_offset=0].curves_cp[cb+9]; var cy3 = s[unsafe_offset=0].curves_cp[cb+10]; var cz3 = s[unsafe_offset=0].curves_cp[cb+11]
            var chord_x = cx3 - cx0; var chord_y = cy3 - cy0; var chord_z = cz3 - cz0
            var chord_len = sqrt(chord_x*chord_x + chord_y*chord_y + chord_z*chord_z)
            var max_dev = Float32(0.0)
            if chord_len > Float32(1e-8):
                var dcx = chord_x / chord_len; var dcy = chord_y / chord_len; var dcz = chord_z / chord_len
                for k in range(1, 3):
                    var vx = s[unsafe_offset=0].curves_cp[cb+k*3+0] - cx0
                    var vy = s[unsafe_offset=0].curves_cp[cb+k*3+1] - cy0
                    var vz = s[unsafe_offset=0].curves_cp[cb+k*3+2] - cz0
                    var ccx = vy*dcz - vz*dcy
                    var ccy = vz*dcx - vx*dcz
                    var ccz = vx*dcy - vy*dcx
                    var dist = sqrt(ccx*ccx + ccy*ccy + ccz*ccz)
                    if dist > max_dev: max_dev = dist
            var maxw = max(s[unsafe_offset=0].curves_w0[i], s[unsafe_offset=0].curves_w1[i])
            curve_n_pieces[unsafe_offset=i] = Int32(1) if max_dev < maxw * Float32(0.5) else Int32(CURVE_N_PIECES)
            var ngroups = 1                          # one piece is one group
            if curve_n_pieces[unsafe_offset=i] != Int32(1):
                var curve_i = Curve(
                    Point3f(s[unsafe_offset=0].curves_cp[cb+0], s[unsafe_offset=0].curves_cp[cb+1], s[unsafe_offset=0].curves_cp[cb+2]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+3], s[unsafe_offset=0].curves_cp[cb+4], s[unsafe_offset=0].curves_cp[cb+5]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+6], s[unsafe_offset=0].curves_cp[cb+7], s[unsafe_offset=0].curves_cp[cb+8]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+9], s[unsafe_offset=0].curves_cp[cb+10], s[unsafe_offset=0].curves_cp[cb+11]),
                    s[unsafe_offset=0].curves_w0[i], s[unsafe_offset=0].curves_w1[i], s[unsafe_offset=0].curves_mat[i], curve_n_pieces[unsafe_offset=i], s[unsafe_offset=0].curves_flat[i])
                ngroups = _curve_greedy_groups(curve_i, Int(curve_n_pieces[unsafe_offset=i]), count_pass_scratch, count_pass_scratch, False)
            curve_group_base[unsafe_offset=i] = Int32(0) if curve_tmpl[unsafe_offset=i] >= Int32(0) else Int32(ngroups)   # a template's curves are in its own BVH

    parallelize(count_chunk, n_curve_chunks)
    for i in range(Int(n_curves)):                   # counts -> first group of each curve
        var c = curve_group_base[unsafe_offset=i]
        curve_group_base[unsafe_offset=i] = total_curve_groups
        total_curve_groups += c

    var total_instances = Int32(len(s[unsafe_offset=0].instance_template_idx))
    var total_prims_gpu = total_tris + total_curve_groups
    # The top level holds the triangles, the curve groups and ONE leaf for all instances, which have a BVH of
    # their own (below); prim_bounds still has a slot an instance, used to build that BVH.
    var total_prims = total_prims_gpu + (Int32(1) if total_instances > Int32(0) else Int32(0))

    # GONZALES_RT_PRUNE (instanced scenes, GPU path tracer on the RT cores): the software structures hold no triangles, only
    # the curves, and instances of templates that have curves; the RT cores trace the triangles.
    var prune_mask = 0
    if total_instances > Int32(0):
        try:
            prune_mask = env_int["GONZALES_RT_PRUNE"](0)
        except:
            prune_mask = 0
    if prune_mask != 0 and len(s[unsafe_offset=0].motion_mats) > 0:
        print("GONZALES_RT_PRUNE: off, moving instances are traced in software after the RT hardware")
        prune_mask = 0
    if prune_mask == 1:
        prune_mask = 7          # all; 8 + bits selects single steps (debugging)
    elif prune_mask >= 8:
        prune_mask -= 8
    var rt_prune = (prune_mask & 1) != 0      # templates keep no triangle BVH
    var prune_top = (prune_mask & 2) != 0     # the top level holds no triangles
    var prune_inst = (prune_mask & 4) != 0    # the instance BVH covers only instances of templates with curves

    # GONZALES_WIDE_BVH=1: quad templates and the instance tree get wide quantised nodes (bvh.collapse_bvh_wide).
    var wide_bvh = env_str["GONZALES_WIDE_BVH"]("0") == "1"
    var inst_wide = Int8(0)

    var prim_bounds = unsafe_alloc[Float32](Int(total_prims_gpu + total_instances) * 6 + 6)
    var tri_mesh    = unsafe_alloc[Int32](max(Int(total_tris), 1))
    var tri_local   = unsafe_alloc[Int32](max(Int(total_tris), 1))

    var flat_idx = Int32(0)
    for mi in range(n_meshes):
        if s[unsafe_offset=0].meshes[mi].is_object_template:
            continue
        var pts = out_pts[unsafe_offset=mi]
        var vis = out_vis[unsafe_offset=mi]
        var nt  = Int(out_nt[unsafe_offset=mi])
        for ti in range(nt):
            var v0 = Int(vis[unsafe_offset=ti*3+0]) * 4
            var v1 = Int(vis[unsafe_offset=ti*3+1]) * 4
            var v2 = Int(vis[unsafe_offset=ti*3+2]) * 4
            var x0 = pts[unsafe_offset=v0]; var y0 = pts[unsafe_offset=v0+1]; var z0 = pts[unsafe_offset=v0+2]
            var x1 = pts[unsafe_offset=v1]; var y1 = pts[unsafe_offset=v1+1]; var z1 = pts[unsafe_offset=v1+2]
            var x2 = pts[unsafe_offset=v2]; var y2 = pts[unsafe_offset=v2+1]; var z2 = pts[unsafe_offset=v2+2]
            var b = Int(flat_idx) * 6
            prim_bounds[unsafe_offset=b+0] = min(x0, min(x1, x2))
            prim_bounds[unsafe_offset=b+1] = min(y0, min(y1, y2))
            prim_bounds[unsafe_offset=b+2] = min(z0, min(z1, z2))
            prim_bounds[unsafe_offset=b+3] = max(x0, max(x1, x2))
            prim_bounds[unsafe_offset=b+4] = max(y0, max(y1, y2))
            prim_bounds[unsafe_offset=b+5] = max(z0, max(z1, z2))
            _displaced_bounds(s, mi, ti, prim_bounds.unsafe_offset(b))
            tri_mesh[unsafe_offset=Int(flat_idx)]  = Int32(mi)
            tri_local[unsafe_offset=Int(flat_idx)] = Int32(ti)
            flat_idx += 1

    # Native curve groups: one BVH leaf per greedily-merged run of pieces
    # (see _curve_greedy_groups), each with a tight AABB — the union of that
    # run's individual piece bounds, still far tighter than the old
    # whole-segment hull since a run rarely spans the entire curly curve.
    var group_curve_idx = unsafe_alloc[Int32](max(Int(total_curve_groups), 1))
    var group_id2 = unsafe_alloc[Int32](max(Int(total_curve_groups), 1))  # packed first_piece*8 + piece_count
    var skip_bounds = curves_apart and total_instances == Int32(0)     # apart: no BVH over the curves to bound

    def group_chunk(chunk: Int) {imm}:
        var group_first_scratch = unsafe_alloc[Int32](CURVE_N_PIECES)
        var group_count_scratch = unsafe_alloc[Int32](CURVE_N_PIECES)
        for ci in range(chunk * CURVE_CHUNK, min(chunk * CURVE_CHUNK + CURVE_CHUNK, Int(n_curves))):
            if curve_tmpl[unsafe_offset=ci] >= Int32(0):
                continue
            var base = ci * 12
            var curve_i = Curve(
                Point3f(s[unsafe_offset=0].curves_cp[base+0], s[unsafe_offset=0].curves_cp[base+1], s[unsafe_offset=0].curves_cp[base+2]),
                Point3f(s[unsafe_offset=0].curves_cp[base+3], s[unsafe_offset=0].curves_cp[base+4], s[unsafe_offset=0].curves_cp[base+5]),
                Point3f(s[unsafe_offset=0].curves_cp[base+6], s[unsafe_offset=0].curves_cp[base+7], s[unsafe_offset=0].curves_cp[base+8]),
                Point3f(s[unsafe_offset=0].curves_cp[base+9], s[unsafe_offset=0].curves_cp[base+10], s[unsafe_offset=0].curves_cp[base+11]),
                s[unsafe_offset=0].curves_w0[ci], s[unsafe_offset=0].curves_w1[ci], s[unsafe_offset=0].curves_mat[ci], curve_n_pieces[unsafe_offset=ci], s[unsafe_offset=0].curves_flat[ci])
            var ngroups = 1
            if curve_n_pieces[unsafe_offset=ci] == Int32(1):
                group_first_scratch[unsafe_offset=0] = Int32(0); group_count_scratch[unsafe_offset=0] = Int32(1)
            else:
                ngroups = _curve_greedy_groups(curve_i, Int(curve_n_pieces[unsafe_offset=ci]), group_first_scratch, group_count_scratch, True)
            for g in range(ngroups):
                var global_group = Int(curve_group_base[unsafe_offset=ci]) + g
                var first_piece = Int(group_first_scratch[unsafe_offset=g])
                var piece_count = Int(group_count_scratch[unsafe_offset=g])
                group_curve_idx[unsafe_offset=global_group] = Int32(ci)
                group_id2[unsafe_offset=global_group] = Int32(first_piece * 8 + piece_count)
                if skip_bounds:
                    continue
                var (xmin, ymin, zmin, xmax, ymax, zmax) = curve_piece_bounds(curve_i, first_piece)
                for p in range(first_piece + 1, first_piece + piece_count):
                    var (pxmin, pymin, pzmin, pxmax, pymax, pzmax) = curve_piece_bounds(curve_i, p)
                    xmin = min(xmin, pxmin); ymin = min(ymin, pymin); zmin = min(zmin, pzmin)
                    xmax = max(xmax, pxmax); ymax = max(ymax, pymax); zmax = max(zmax, pzmax)
                var b = (Int(total_tris) + global_group) * 6
                prim_bounds[unsafe_offset=b+0] = xmin; prim_bounds[unsafe_offset=b+1] = ymin; prim_bounds[unsafe_offset=b+2] = zmin
                prim_bounds[unsafe_offset=b+3] = xmax; prim_bounds[unsafe_offset=b+4] = ymax; prim_bounds[unsafe_offset=b+5] = zmax
        group_first_scratch.unsafe_free(); group_count_scratch.unsafe_free()

    parallelize(group_chunk, n_curve_chunks)
    count_pass_scratch.unsafe_free()

    # ---- Object instancing: one BLAS per template, then a TLAS instance leaf
    # (transform + BLAS reference) per ObjectInstance placement — see
    # geometry.mojo's Instance docs. A BLAS is a private BVH2 built over
    # just that template's own mesh range, with ordinary type==0 PrimId
    # entries referencing the SAME GLOBAL `meshes` array (no per-BLAS mesh
    # storage, no geometry duplication).
    var n_templates = len(s[unsafe_offset=0].object_names)
    # Templates first, then the instances' BVH, then one curve BVH for each template that has curves.
    var blas_nodes_arr   = unsafe_alloc[Pointer[BVH2Node, MutUntrackedOrigin]](n_templates * 2 + 1)
    var blas_primids_arr = unsafe_alloc[Pointer[PrimId, MutUntrackedOrigin]](n_templates * 2 + 1)
    # Per-BLAS array lengths — the CPU traversal side never needs these (it
    # just walks from node/primid index 0, self-describing via each node's
    # offset/count), but GPU upload does: it copies each BLAS's arrays into
    # their own device buffers and needs to know how many bytes that is.
    var blas_node_counts   = unsafe_alloc[Int32](n_templates * 2 + 1)
    var blas_primid_counts = unsafe_alloc[Int32](n_templates * 2 + 1)
    var template_mesh_start = unsafe_alloc[Int32](max(n_templates, 1))
    var template_mesh_end   = unsafe_alloc[Int32](max(n_templates, 1))
    var blas_total = n_templates + 1
    # Object-space bounds of each template: its triangles' and its curves'.
    var tmpl_bounds = unsafe_alloc[Float32](max(n_templates, 1) * 6)
    var cg_first = unsafe_alloc[Int32](CURVE_N_PIECES)
    var cg_count = unsafe_alloc[Int32](CURVE_N_PIECES)
    var curves_dropped = 0
    for tmpl in range(n_templates):
        var mstart = Int(s[unsafe_offset=0].object_mesh_start[tmpl])
        var mend   = Int(s[unsafe_offset=0].object_mesh_end[tmpl])
        template_mesh_start[unsafe_offset=tmpl] = Int32(mstart)
        template_mesh_end[unsafe_offset=tmpl]   = Int32(mend)
        for bk in range(3):
            tmpl_bounds[unsafe_offset=tmpl * 6 + bk] = Float32(1e38); tmpl_bounds[unsafe_offset=tmpl * 6 + 3 + bk] = Float32(-1e38)
        # ---- The template's curves: a BVH of their piece groups, with the top level's PrimId form ----
        var curve_blas = 0   # its index in blas_nodes_arr; 0 = the template has no curves
        var cstart = Int(s[unsafe_offset=0].object_curve_start[tmpl])
        var cend = Int(s[unsafe_offset=0].object_curve_end[tmpl])
        if cend > cstart:
            var cap = (cend - cstart) * CURVE_N_PIECES
            var c_bounds = unsafe_alloc[Float32](cap * 6)
            var c_curve = unsafe_alloc[Int32](cap)
            var c_id2 = unsafe_alloc[Int32](cap)
            var n_groups = 0
            for ci in range(cstart, cend):
                var cb = ci * 12
                var curve_t = Curve(
                    Point3f(s[unsafe_offset=0].curves_cp[cb+0], s[unsafe_offset=0].curves_cp[cb+1], s[unsafe_offset=0].curves_cp[cb+2]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+3], s[unsafe_offset=0].curves_cp[cb+4], s[unsafe_offset=0].curves_cp[cb+5]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+6], s[unsafe_offset=0].curves_cp[cb+7], s[unsafe_offset=0].curves_cp[cb+8]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+9], s[unsafe_offset=0].curves_cp[cb+10], s[unsafe_offset=0].curves_cp[cb+11]),
                    s[unsafe_offset=0].curves_w0[ci], s[unsafe_offset=0].curves_w1[ci], s[unsafe_offset=0].curves_mat[ci], curve_n_pieces[unsafe_offset=ci], s[unsafe_offset=0].curves_flat[ci])
                var ng = _curve_greedy_groups(curve_t, Int(curve_n_pieces[unsafe_offset=ci]), cg_first, cg_count, True)
                for g in range(ng):
                    var fp = Int(cg_first[unsafe_offset=g]); var pc = Int(cg_count[unsafe_offset=g])
                    var (xmin, ymin, zmin, xmax, ymax, zmax) = curve_piece_bounds(curve_t, fp)
                    for pp in range(fp + 1, fp + pc):
                        var (pxmin, pymin, pzmin, pxmax, pymax, pzmax) = curve_piece_bounds(curve_t, pp)
                        xmin = min(xmin, pxmin); ymin = min(ymin, pymin); zmin = min(zmin, pzmin)
                        xmax = max(xmax, pxmax); ymax = max(ymax, pymax); zmax = max(zmax, pzmax)
                    var gb = n_groups * 6
                    c_bounds[unsafe_offset=gb+0] = xmin; c_bounds[unsafe_offset=gb+1] = ymin; c_bounds[unsafe_offset=gb+2] = zmin
                    c_bounds[unsafe_offset=gb+3] = xmax; c_bounds[unsafe_offset=gb+4] = ymax; c_bounds[unsafe_offset=gb+5] = zmax
                    c_curve[unsafe_offset=n_groups] = Int32(ci); c_id2[unsafe_offset=n_groups] = Int32(fp * 8 + pc)
                    n_groups += 1
            var c_nodes = unsafe_alloc[BVH2Node](n_groups * 2 + 4)
            var c_order = unsafe_alloc[Int32](max(n_groups, 1))
            var c_node_count = build_bvh2(c_bounds, Int32(n_groups), c_nodes, c_order)
            var c_prims = unsafe_alloc[PrimId](max(n_groups, 1))
            for k in range(n_groups):
                var og = Int(c_order[unsafe_offset=k])
                var cmat = Int(s[unsafe_offset=0].curves_mat[Int(c_curve[unsafe_offset=og])])
                c_prims[unsafe_offset=k] = PrimId(Int64(c_curve[unsafe_offset=og]), Int64(c_id2[unsafe_offset=og]),
                    Int64(cmat) if cmat >= 0 else Int64(default_mat_idx), Int32(-1), PrimKind.curve, Int8(0), Int8(0), Int8(0))
            c_bounds.unsafe_free(); c_curve.unsafe_free(); c_id2.unsafe_free(); c_order.unsafe_free()
            if c_node_count > Int32(0):
                curve_blas = blas_total
                blas_total += 1
                blas_nodes_arr[unsafe_offset=curve_blas] = c_nodes
                blas_primids_arr[unsafe_offset=curve_blas] = c_prims
                blas_node_counts[unsafe_offset=curve_blas] = c_node_count
                blas_primid_counts[unsafe_offset=curve_blas] = Int32(n_groups)
                var cr = c_nodes[unsafe_offset=0]
                tmpl_bounds[unsafe_offset=tmpl * 6 + 0] = cr.min.x; tmpl_bounds[unsafe_offset=tmpl * 6 + 1] = cr.min.y; tmpl_bounds[unsafe_offset=tmpl * 6 + 2] = cr.min.z
                tmpl_bounds[unsafe_offset=tmpl * 6 + 3] = cr.max.x; tmpl_bounds[unsafe_offset=tmpl * 6 + 4] = cr.max.y; tmpl_bounds[unsafe_offset=tmpl * 6 + 5] = cr.max.z
            else:
                c_nodes.unsafe_free(); c_prims.unsafe_free()
        # ---- A merged template that is a soup of quads (every production mesh is): store it as quads ----
        # Vertices go in the leaf order of a BVH built over the quads, four a quad, so vertex indices are
        # implied and the face id and material are kept once a quad (TriangleMesh.quads).
        if mend > mstart and _is_real_ptr(meshes[unsafe_offset=mstart].materials) and _is_quad_soup(
                meshes[unsafe_offset=mstart].vertexIndices, Int(out_nv[unsafe_offset=mstart]), Int(out_nt[unsafe_offset=mstart])):
            var nq = Int(out_nt[unsafe_offset=mstart]) // 2
            var q_pts = meshes[unsafe_offset=mstart].points
            var q_bounds = unsafe_alloc[Float32](nq * 6)
            for q in range(nq):
                var bx0 = Float32(1e38); var by0 = Float32(1e38); var bz0 = Float32(1e38)
                var bx1 = Float32(-1e38); var by1 = Float32(-1e38); var bz1 = Float32(-1e38)
                for c in range(4):
                    var o = (q * 4 + c) * 4
                    bx0 = min(bx0, q_pts[unsafe_offset=o]); by0 = min(by0, q_pts[unsafe_offset=o + 1]); bz0 = min(bz0, q_pts[unsafe_offset=o + 2])
                    bx1 = max(bx1, q_pts[unsafe_offset=o]); by1 = max(by1, q_pts[unsafe_offset=o + 1]); bz1 = max(bz1, q_pts[unsafe_offset=o + 2])
                q_bounds[unsafe_offset=q * 6] = bx0; q_bounds[unsafe_offset=q * 6 + 1] = by0; q_bounds[unsafe_offset=q * 6 + 2] = bz0
                q_bounds[unsafe_offset=q * 6 + 3] = bx1; q_bounds[unsafe_offset=q * 6 + 4] = by1; q_bounds[unsafe_offset=q * 6 + 5] = bz1
            var q_nodes = unsafe_alloc[BVH2Node](nq * 2 + 4)
            var q_order = unsafe_alloc[Int32](nq)
            var quad_leaf = 8
            try:
                quad_leaf = env_int["GONZALES_QUAD_LEAF"](8)
            except:
                pass
            var q_node_count = build_bvh2(q_bounds, Int32(nq), q_nodes, q_order, min_leaf=quad_leaf, max_leaf=quad_leaf)
            q_bounds.unsafe_free()
            var has_qn = Int(out_nrm_nv[unsafe_offset=mstart]) > 0
            var n_pts = unsafe_alloc[Float32](mesh_points_floats(nq * 4, Int32(2)))
            var n_dq = unsafe_alloc[Float32](nq * 16)
            var n_nrm = unsafe_alloc[Float32](nq * 4 if has_qn else 1)
            var n_fis = unsafe_alloc[Int32](nq)
            var n_mats = unsafe_alloc[Int32](nq)
            var o_nrm = meshes[unsafe_offset=mstart].normals
            var o_fis = meshes[unsafe_offset=mstart].faceIndices
            var o_mats = meshes[unsafe_offset=mstart].materials
            for k in range(nq):
                var oq = Int(q_order[unsafe_offset=k])
                for c in range(16): n_dq[unsafe_offset=k * 16 + c] = q_pts[unsafe_offset=oq * 16 + c]
                if has_qn:
                    for c in range(4): n_nrm[unsafe_offset=k * 4 + c] = o_nrm[unsafe_offset=oq * 4 + c]
                n_fis[unsafe_offset=k] = o_fis[unsafe_offset=oq * 2]
                n_mats[unsafe_offset=k] = o_mats[unsafe_offset=oq * 2]
            quantise_quads(n_pts, n_dq, nq, q_nodes, Int(q_node_count))
            q_order.unsafe_free()
            q_pts.unsafe_free(); o_fis.unsafe_free(); o_mats.unsafe_free()
            meshes[unsafe_offset=mstart].vertexIndices.unsafe_free()
            if has_qn:
                o_nrm.unsafe_free()
                meshes[unsafe_offset=mstart].normals = n_nrm
            else:
                n_nrm.unsafe_free()
            # The index array stays as a one-element placeholder: the scene frees one a mesh.
            var no_vis = unsafe_alloc[Int32](1)
            no_vis[unsafe_offset=0] = Int32(0)
            meshes[unsafe_offset=mstart].points = n_pts
            meshes[unsafe_offset=mstart].vertexIndices = no_vis
            meshes[unsafe_offset=mstart].faceIndices = n_fis
            meshes[unsafe_offset=mstart].materials = n_mats
            meshes[unsafe_offset=mstart].quads = Int32(2)
            out_pts[unsafe_offset=mstart] = n_pts; out_vis[unsafe_offset=mstart] = no_vis; out_fis[unsafe_offset=mstart] = n_fis
            var qr = q_nodes[unsafe_offset=0]
            tmpl_bounds[unsafe_offset=tmpl * 6 + 0] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 0], qr.min.x)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 1] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 1], qr.min.y)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 2] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 2], qr.min.z)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 3] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 3], qr.max.x)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 4] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 4], qr.max.y)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 5] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 5], qr.max.z)
            var q_wide = Int8(0)
            if rt_prune:
                q_nodes.unsafe_free()
                q_nodes = unsafe_alloc[BVH2Node](1)
                q_nodes[unsafe_offset=0] = BVH2Node(Point3f(Float32(0)), Point3f(Float32(0)), Int32(0), Int32(0))
                q_node_count = Int32(1)
            elif wide_bvh:
                var qw = collapse_bvh_wide(q_nodes, Int(q_node_count))
                if qw[1] > Int32(0):
                    q_nodes.unsafe_free()
                    q_nodes = qw[0]; q_node_count = qw[1]
                    q_wide = Int8(1)
            var q_rec = unsafe_alloc[PrimId](1)
            q_rec[unsafe_offset=0] = PrimId(Int64(-1 if rt_prune else mstart), Int64(curve_blas), Int64(0), Int32(-1), Int8(7), q_wide, Int8(0), Int8(0))
            blas_nodes_arr[unsafe_offset=tmpl]   = q_nodes
            blas_primids_arr[unsafe_offset=tmpl] = q_rec
            blas_node_counts[unsafe_offset=tmpl]   = q_node_count
            blas_primid_counts[unsafe_offset=tmpl] = Int32(1)
            continue
        var t_tris = Int32(0)
        for mi in range(mstart, mend):
            t_tris += Int32(len(s[unsafe_offset=0].meshes[mi].face_idxs))
        var t_bounds = unsafe_alloc[Float32](max(Int(t_tris), 1) * 6)
        var t_mesh   = unsafe_alloc[Int32](max(Int(t_tris), 1))
        var t_local  = unsafe_alloc[Int32](max(Int(t_tris), 1))
        var t_flat = Int32(0)
        for mi in range(mstart, mend):
            var pts = out_pts[unsafe_offset=mi]
            var vis = out_vis[unsafe_offset=mi]
            var nt  = Int(out_nt[unsafe_offset=mi])
            for ti in range(nt):
                var v0 = Int(vis[unsafe_offset=ti*3+0]) * 4
                var v1 = Int(vis[unsafe_offset=ti*3+1]) * 4
                var v2 = Int(vis[unsafe_offset=ti*3+2]) * 4
                var x0 = pts[unsafe_offset=v0]; var y0 = pts[unsafe_offset=v0+1]; var z0 = pts[unsafe_offset=v0+2]
                var x1 = pts[unsafe_offset=v1]; var y1 = pts[unsafe_offset=v1+1]; var z1 = pts[unsafe_offset=v1+2]
                var x2 = pts[unsafe_offset=v2]; var y2 = pts[unsafe_offset=v2+1]; var z2 = pts[unsafe_offset=v2+2]
                var tb = Int(t_flat) * 6
                t_bounds[unsafe_offset=tb+0] = min(x0, min(x1, x2))
                t_bounds[unsafe_offset=tb+1] = min(y0, min(y1, y2))
                t_bounds[unsafe_offset=tb+2] = min(z0, min(z1, z2))
                t_bounds[unsafe_offset=tb+3] = max(x0, max(x1, x2))
                t_bounds[unsafe_offset=tb+4] = max(y0, max(y1, y2))
                t_bounds[unsafe_offset=tb+5] = max(z0, max(z1, z2))
                _displaced_bounds(s, mi, ti, t_bounds.unsafe_offset(tb))
                for bk in range(3):
                    tmpl_bounds[unsafe_offset=tmpl * 6 + bk] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + bk], t_bounds[unsafe_offset=tb + bk])
                    tmpl_bounds[unsafe_offset=tmpl * 6 + 3 + bk] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 3 + bk], t_bounds[unsafe_offset=tb + 3 + bk])
                t_mesh[unsafe_offset=Int(t_flat)]  = Int32(mi)
                t_local[unsafe_offset=Int(t_flat)] = Int32(ti)
                t_flat += 1
        var t_max_nodes = 4 if rt_prune else max(Int(t_tris) * 2 + 4, 1)
        var t_nodes = unsafe_alloc[BVH2Node](t_max_nodes)
        var t_order = unsafe_alloc[Int32](max(Int(t_tris), 1))
        var t_node_count = Int32(0) if rt_prune else build_bvh2(t_bounds, t_tris, t_nodes, t_order, min_leaf=4)   # halves the nodes; measured no slower
        t_bounds.unsafe_free()
        if t_node_count > Int32(0):
            var tr = t_nodes[unsafe_offset=0]
            tmpl_bounds[unsafe_offset=tmpl * 6 + 0] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 0], tr.min.x)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 1] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 1], tr.min.y)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 2] = min(tmpl_bounds[unsafe_offset=tmpl * 6 + 2], tr.min.z)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 3] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 3], tr.max.x)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 4] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 4], tr.max.y)
            tmpl_bounds[unsafe_offset=tmpl * 6 + 5] = max(tmpl_bounds[unsafe_offset=tmpl * 6 + 5], tr.max.z)
        else:
            # No triangles (a template of curves only): the record says so with mesh -1.
            t_nodes[unsafe_offset=0] = BVH2Node(Point3f(Float32(0)), Point3f(Float32(0)), Int32(0), Int32(0))
            t_mesh.unsafe_free(); t_local.unsafe_free(); t_order.unsafe_free()
            var none_rec = unsafe_alloc[PrimId](1)
            none_rec[unsafe_offset=0] = PrimId(Int64(-1), Int64(curve_blas), Int64(0), Int32(-1), PrimKind.merged_blas, Int8(0), Int8(0), Int8(0))
            blas_nodes_arr[unsafe_offset=tmpl]   = t_nodes
            blas_primids_arr[unsafe_offset=tmpl] = none_rec
            blas_node_counts[unsafe_offset=tmpl]   = Int32(1)
            blas_primid_counts[unsafe_offset=tmpl] = Int32(1)
            continue
        if mend > mstart and _is_real_ptr(meshes[unsafe_offset=mstart].materials):
            # A merged template: put its triangles in leaf order, so a leaf is a triangle range.
            var nt_m = Int(t_tris)
            var vis_m = meshes[unsafe_offset=mstart].vertexIndices
            var fis_m = meshes[unsafe_offset=mstart].faceIndices
            var mats_m = meshes[unsafe_offset=mstart].materials
            var tmp = unsafe_alloc[Int32](max(nt_m * 3, 1))
            for k in range(nt_m * 3): tmp[unsafe_offset=k] = vis_m[unsafe_offset=k]
            for k in range(nt_m):
                var orig = Int(t_local[unsafe_offset=Int(t_order[unsafe_offset=k])])
                vis_m[unsafe_offset=k * 3] = tmp[unsafe_offset=orig * 3]
                vis_m[unsafe_offset=k * 3 + 1] = tmp[unsafe_offset=orig * 3 + 1]
                vis_m[unsafe_offset=k * 3 + 2] = tmp[unsafe_offset=orig * 3 + 2]
            for k in range(nt_m): tmp[unsafe_offset=k] = fis_m[unsafe_offset=k]
            for k in range(nt_m): fis_m[unsafe_offset=k] = tmp[unsafe_offset=Int(t_local[unsafe_offset=Int(t_order[unsafe_offset=k])])]
            for k in range(nt_m): tmp[unsafe_offset=k] = mats_m[unsafe_offset=k]
            for k in range(nt_m): mats_m[unsafe_offset=k] = tmp[unsafe_offset=Int(t_local[unsafe_offset=Int(t_order[unsafe_offset=k])])]
            tmp.unsafe_free()
            t_mesh.unsafe_free(); t_local.unsafe_free(); t_order.unsafe_free()
            var one = unsafe_alloc[PrimId](1)
            one[unsafe_offset=0] = PrimId(Int64(mstart), Int64(curve_blas), Int64(0), Int32(-1), PrimKind.merged_blas, Int8(0), Int8(0), Int8(0))
            blas_nodes_arr[unsafe_offset=tmpl]   = t_nodes
            blas_primids_arr[unsafe_offset=tmpl] = one
            blas_node_counts[unsafe_offset=tmpl]   = t_node_count
            blas_primid_counts[unsafe_offset=tmpl] = Int32(1)
            continue
        if curve_blas != 0:
            curves_dropped += cend - cstart   # only a merged template's record can name a curve BVH
        var t_prim_ids = unsafe_alloc[PrimId](max(Int(t_tris), 1))
        for k in range(Int(t_tris)):
            var orig = Int(t_order[unsafe_offset=k])
            var mi = Int(t_mesh[unsafe_offset=orig])
            var ti = Int(t_local[unsafe_offset=orig])
            var mat_idx = Int(s[unsafe_offset=0].meshes[mi].mat_idx)
            var mat_idx_r = mat_idx if mat_idx >= 0 else Int(default_mat_idx)
            t_prim_ids[unsafe_offset=k] = PrimId(Int64(mi), Int64(ti * 3), Int64(mat_idx_r), Int32(-1),
                                                 _tri_kind(s, mi, ti), Int8(0), Int8(0), Int8(0))
        t_mesh.unsafe_free(); t_local.unsafe_free(); t_order.unsafe_free()
        blas_nodes_arr[unsafe_offset=tmpl]   = t_nodes
        blas_primids_arr[unsafe_offset=tmpl] = t_prim_ids
        blas_node_counts[unsafe_offset=tmpl]   = t_node_count
        blas_primid_counts[unsafe_offset=tmpl] = t_tris
    cg_first.unsafe_free(); cg_count.unsafe_free(); curve_tmpl.unsafe_free()
    if curves_dropped > 0:
        print("Warning:", curves_dropped, "curve(s) dropped: they are in object templates whose meshes could not be merged.")

    var keep = unsafe_alloc[Int32](max(Int(total_instances), 1))
    total_instances = Int32(_cull_small_instances(s, psc, tmpl_bounds, keep))
    var instances_c = unsafe_alloc[Instance](max(Int(total_instances), 1))
    # Pruned: the instances of templates with curves first, so the instance BVH covers a prefix of the array.
    var inst_src = unsafe_alloc[Int32](max(Int(total_instances), 1))
    var n_ci = Int(total_instances)
    if prune_inst:
        n_ci = 0
        for q in range(Int(total_instances)):
            var k = Int(keep[unsafe_offset=q])
            var tk = Int(s[unsafe_offset=0].instance_template_idx[k])
            if blas_primids_arr[unsafe_offset=tk][unsafe_offset=0].id2 > Int64(0):
                inst_src[unsafe_offset=n_ci] = Int32(k)
                n_ci += 1
        var w_other = n_ci
        for q in range(Int(total_instances)):
            var k = Int(keep[unsafe_offset=q])
            var tk = Int(s[unsafe_offset=0].instance_template_idx[k])
            if blas_primids_arr[unsafe_offset=tk][unsafe_offset=0].id2 <= Int64(0):
                inst_src[unsafe_offset=w_other] = Int32(k)
                w_other += 1
    else:
        for q in range(Int(total_instances)):
            inst_src[unsafe_offset=q] = keep[unsafe_offset=q]
    keep.unsafe_free()
    var n_motion = len(s[unsafe_offset=0].motion_mats) // 48
    var motions = unsafe_alloc[InstanceMotion](max(n_motion, 1))
    for mi in range(n_motion):
        var mm = SIMD[DType.float64, 64](0)
        for ci in range(48): mm[ci] = s[unsafe_offset=0].motion_mats[mi * 48 + ci]
        motions[unsafe_offset=mi] = InstanceMotion(mm.slice[16](), mm.slice[16, offset=16](), mm.slice[16, offset=32]())
    var inst_motion = unsafe_alloc[Int32](max(Int(total_instances), 1))
    for kk in range(Int(total_instances)):
        var k = Int(inst_src[unsafe_offset=kk])
        var tmpl_idx = Int(s[unsafe_offset=0].instance_template_idx[k])
        var o2w = SIMD[DType.float32, 16](0.0)
        var w2o = SIMD[DType.float32, 16](0.0)
        for ci in range(16):
            o2w[ci] = s[unsafe_offset=0].instance_obj_to_world[k*16+ci]
            w2o[ci] = s[unsafe_offset=0].instance_world_to_obj[k*16+ci]
        instances_c[unsafe_offset=kk] = Instance(w2o, Int32(tmpl_idx))
        var motion_idx = s[unsafe_offset=0].instance_motion[k]
        inst_motion[unsafe_offset=kk] = motion_idx
        if kk >= n_ci:
            continue

        # World-space AABB for the TLAS leaf: transform the BLAS root's 8 corners.
        var root = BVH2Node(
            Point3f(tmpl_bounds[unsafe_offset=tmpl_idx * 6], tmpl_bounds[unsafe_offset=tmpl_idx * 6 + 1], tmpl_bounds[unsafe_offset=tmpl_idx * 6 + 2]),
            Point3f(tmpl_bounds[unsafe_offset=tmpl_idx * 6 + 3], tmpl_bounds[unsafe_offset=tmpl_idx * 6 + 4], tmpl_bounds[unsafe_offset=tmpl_idx * 6 + 5]),
            Int32(0), Int32(0))
        var wxmin = Float32(1e38); var wymin = Float32(1e38); var wzmin = Float32(1e38)
        var wxmax = Float32(-1e38); var wymax = Float32(-1e38); var wzmax = Float32(-1e38)
        # A moving instance: the union over the motion, padded by the arc a corner can bulge out between samples.
        comptime MOTION_SAMPLES = 64
        var n_samples = 1 if motion_idx < Int32(0) else MOTION_SAMPLES
        var pad = Float32(0)
        for si in range(n_samples):
            var pad_scale = Float32(0)
            var pivot = SIMD[DType.float32, 4](0)
            if motion_idx >= Int32(0):
                ref mo = motions[unsafe_offset=Int(motion_idx)]
                var dt = Float32(si) / Float32(MOTION_SAMPLES - 1)
                o2w = mo.obj_to_world(dt)
                pivot = mo.t0 * (1 - dt) + mo.t1 * dt
                var step = mo.rotation_angle() / Float32(MOTION_SAMPLES - 1)
                pad_scale = step * step / Float32(4) + Float32(1e-4)
            for corner in range(8):
                var cx = root.max.x if (corner & 1) != 0 else root.min.x
                var cy = root.max.y if (corner & 2) != 0 else root.min.y
                var cz = root.max.z if (corner & 4) != 0 else root.min.z
                var wx = o2w[0]*cx + o2w[4]*cy + o2w[8]*cz  + o2w[12]
                var wy = o2w[1]*cx + o2w[5]*cy + o2w[9]*cz  + o2w[13]
                var wz = o2w[2]*cx + o2w[6]*cy + o2w[10]*cz + o2w[14]
                wxmin = min(wxmin, wx); wymin = min(wymin, wy); wzmin = min(wzmin, wz)
                wxmax = max(wxmax, wx); wymax = max(wymax, wy); wzmax = max(wzmax, wz)
                if pad_scale > Float32(0):
                    var ox = wx - pivot[0]; var oy = wy - pivot[1]; var oz = wz - pivot[2]
                    pad = max(pad, sqrt(ox * ox + oy * oy + oz * oz) * pad_scale)
        if pad > Float32(0):
            wxmin -= pad; wymin -= pad; wzmin -= pad; wxmax += pad; wymax += pad; wzmax += pad
        var ib = (Int(total_tris) + Int(total_curve_groups) + kk) * 6
        prim_bounds[unsafe_offset=ib+0] = wxmin; prim_bounds[unsafe_offset=ib+1] = wymin; prim_bounds[unsafe_offset=ib+2] = wzmin
        prim_bounds[unsafe_offset=ib+3] = wxmax; prim_bounds[unsafe_offset=ib+4] = wymax; prim_bounds[unsafe_offset=ib+5] = wzmax

    # ---- The instances' own BVH ----
    # Instances are stored in its leaf order, so a leaf is an instance range and no record an instance is
    # needed; its nodes sit after the templates' in blas_nodes_arr, and the top level reaches it through one
    # PrimId of type 8 bounded by its root (bvh._traverse_instances).
    tmpl_bounds.unsafe_free()
    blas_nodes_arr[unsafe_offset=n_templates] = unsafe_alloc[BVH2Node](1)
    blas_primids_arr[unsafe_offset=n_templates] = unsafe_alloc[PrimId](1)
    blas_node_counts[unsafe_offset=n_templates] = Int32(0)
    blas_primid_counts[unsafe_offset=n_templates] = Int32(0)
    inst_src.unsafe_free()
    if n_ci > 0:
        blas_nodes_arr[unsafe_offset=n_templates].unsafe_free(); blas_primids_arr[unsafe_offset=n_templates].unsafe_free()
        var inst_slot = Int(total_prims_gpu) * 6
        var inst_nodes = unsafe_alloc[BVH2Node](n_ci * 2 + 4)
        var inst_order = unsafe_alloc[Int32](n_ci)
        # Eight instances a leaf by default: a node costs half an instance record, smaller leaves cull better.
        var inst_leaf = 8
        try:
            inst_leaf = env_int["GONZALES_INST_LEAF"](8)
        except:
            pass
        var inst_node_count = build_bvh2(prim_bounds.unsafe_offset(inst_slot), Int32(n_ci), inst_nodes, inst_order, min_leaf=inst_leaf, max_leaf=inst_leaf)
        var inst_tmp = unsafe_alloc[Instance](n_ci)
        for k in range(n_ci): inst_tmp[unsafe_offset=k] = instances_c[unsafe_offset=Int(inst_order[unsafe_offset=k])]
        for k in range(n_ci): instances_c[unsafe_offset=k] = inst_tmp[unsafe_offset=k]
        if n_motion > 0:
            var motion_tmp = unsafe_alloc[Int32](n_ci)
            for k in range(n_ci): motion_tmp[unsafe_offset=k] = inst_motion[unsafe_offset=Int(inst_order[unsafe_offset=k])]
            for k in range(n_ci): inst_motion[unsafe_offset=k] = motion_tmp[unsafe_offset=k]
            motion_tmp.unsafe_free()
        inst_tmp.unsafe_free(); inst_order.unsafe_free()
        var iroot = inst_nodes[unsafe_offset=0]
        prim_bounds[unsafe_offset=inst_slot + 0] = iroot.min.x; prim_bounds[unsafe_offset=inst_slot + 1] = iroot.min.y
        prim_bounds[unsafe_offset=inst_slot + 2] = iroot.min.z; prim_bounds[unsafe_offset=inst_slot + 3] = iroot.max.x
        prim_bounds[unsafe_offset=inst_slot + 4] = iroot.max.y; prim_bounds[unsafe_offset=inst_slot + 5] = iroot.max.z
        if wide_bvh:
            var iw = collapse_bvh_wide(inst_nodes, Int(inst_node_count))
            if iw[1] > Int32(0):
                inst_nodes.unsafe_free()
                inst_nodes = iw[0]; inst_node_count = iw[1]
                inst_wide = Int8(1)
        var inst_prim = unsafe_alloc[PrimId](1)
        inst_prim[unsafe_offset=0] = PrimId(Int64(n_templates), Int64(0), Int64(0), Int32(-1), Int8(8), inst_wide, Int8(0), Int8(0))
        blas_nodes_arr[unsafe_offset=n_templates] = inst_nodes
        blas_primids_arr[unsafe_offset=n_templates] = inst_prim
        blas_node_counts[unsafe_offset=n_templates] = inst_node_count
        blas_primid_counts[unsafe_offset=n_templates] = Int32(1)

    # ---- GPU-safe TLAS: tris + curves only ----
    # GPU's own device-side scene upload (gpu_upload_scene, via
    # _gpu_upload_scene in pipeline.mojo) reads psc[0].bvh_nodes/prim_ids
    # directly and has no BLAS/instance buffers at all. Build it over just
    # the first `total_prims_gpu` entries of `prim_bounds` (the instance AABBs
    # live in the tail, past this count, and are simply never read here) so
    # no PrimId.type==6 leaf can ever appear in GPU's uploaded arrays.
    #
    # This used to be the ONLY top-level BVH build, shared by CPU and GPU —
    # splitting it in two was necessary after testing showed GPU crashing
    # (CUDA_ERROR_ILLEGAL_ADDRESS) on a scene with real instances, even with a
    # defensive dangling-pointer guard in the shared traversal code guarding
    # the type==6 branch (bisected: removing that branch entirely made the
    # crash disappear, so some GPU-codegen quirk with the guard's own pointer
    # comparison was still letting a dangling dereference through — not worth
    # chasing further when structurally preventing GPU from ever seeing one
    # of these leaves is the clean fix anyway).
    # Pruned: no separate one; the single top level (below) is over the curve groups and the instance leaf.
    var n_gpu = Int32(0) if prune_top else total_prims_gpu
    var tl_first = Int(total_tris) if prune_top else 0
    var tl_prims = total_prims
    if prune_top:
        tl_prims = total_curve_groups + (Int32(1) if n_ci > 0 else Int32(0))
    var apart = curves_apart and total_instances == Int32(0) and total_curve_groups > Int32(0) and not prune_top
    var max_bvh_nodes_gpu = Int(total_tris if apart else n_gpu) * 2 + 4
    var bvh_nodes_gpu = unsafe_alloc[BVH2Node](max_bvh_nodes_gpu)
    var bvh_order_gpu = unsafe_alloc[Int32](max(Int(n_gpu), 1))
    var split_gpu = build_bvh2_split(prim_bounds, total_tris if apart else n_gpu, total_tris, bvh_nodes_gpu, bvh_order_gpu)
    if apart:
        for k in range(Int(total_tris), Int(n_gpu)):
            bvh_order_gpu[unsafe_offset=k] = Int32(k)
    var node_count_gpu = split_gpu[0]

    # ---- CPU-inclusive TLAS: tris + curves + instances ----
    # Without instances this covers exactly the primitives above, in the same
    # order, so a second build would reproduce that tree node for node (and its
    # PrimIds entry for entry). Share those arrays instead; free_parsed_scene
    # frees shared arrays once.
    var shared_tlas = total_instances == 0
    var bvh_nodes = bvh_nodes_gpu
    var bvh_order = bvh_order_gpu
    var node_count = node_count_gpu
    if not shared_tlas:
        bvh_nodes = unsafe_alloc[BVH2Node](Int(tl_prims) * 2 + 4)
        bvh_order = unsafe_alloc[Int32](max(Int(tl_prims), 1))
        node_count = build_bvh2(prim_bounds.unsafe_offset(tl_first * 6), tl_prims, bvh_nodes, bvh_order)
    # Nothing to build (the scene's only shapes are analytic spheres, say): the all-zero root is what the
    # traversals recognise as an empty BVH (bvh._bvh_has_nodes). build_bvh2 writes nothing in that case.
    var no_node = BVH2Node(Point3f(Float32(0)), Point3f(Float32(0)), Int32(0), Int32(0))
    if node_count_gpu == Int32(0):
        bvh_nodes_gpu[unsafe_offset=0] = no_node
    if node_count == Int32(0):
        bvh_nodes[unsafe_offset=0] = no_node

    prim_bounds.unsafe_free()

    # Pruned triangles leave the host passes (_build_mesh_light_info) no record of their mesh's material: one per mesh follows
    # the primitives, referenced by no BVH leaf.
    var n_extra = n_meshes if (rt_prune or prune_top) else 0
    var prim_ids_gpu = unsafe_alloc[PrimId](max(Int(n_gpu), 1))
    var prim_ids = prim_ids_gpu
    if not shared_tlas:
        prim_ids = unsafe_alloc[PrimId](max(Int(tl_prims) + n_extra, 1))

    var mesh_al_idx = unsafe_alloc[Int32](max(n_meshes, 1))
    var running_al = Int32(0)
    for mi in range(n_meshes):
        if s[unsafe_offset=0].meshes[mi].is_area_light:
            mesh_al_idx[unsafe_offset=mi] = running_al
            running_al += 1
        else:
            mesh_al_idx[unsafe_offset=mi] = Int32(-1)

    # GPU-safe PrimId assignment — tris + curves only (no instance branch;
    # `orig` here is always < total_tris + total_curve_groups). Same
    # tri/curve logic as the CPU-inclusive loop below.
    comptime PRIM_CHUNK = 65536                      # PrimIds a parallel task fills
    def fill_chunk(chunk: Int) {imm}:
        for k in range(chunk * PRIM_CHUNK, min(chunk * PRIM_CHUNK + PRIM_CHUNK, Int(n_gpu))):
            var orig = Int(bvh_order_gpu[unsafe_offset=k])
            if orig < Int(total_tris):
                var mi = Int(tri_mesh[unsafe_offset=orig])
                var ti = Int(tri_local[unsafe_offset=orig])
                if s[unsafe_offset=0].meshes[mi].is_area_light:
                    var al_idx = Int(mesh_al_idx[unsafe_offset=mi])
                    prim_ids_gpu[unsafe_offset=k].type          = PrimKind.emitter
                    prim_ids_gpu[unsafe_offset=k].id1           = Int64(al_idx)
                    prim_ids_gpu[unsafe_offset=k].id2           = (Int64(mi) << 32) | Int64(ti)
                    prim_ids_gpu[unsafe_offset=k].materialIndex = Int64(al_mat_base + al_idx)
                else:
                    var mat_idx = Int(s[unsafe_offset=0].meshes[mi].mat_idx)
                    prim_ids_gpu[unsafe_offset=k].type          = _tri_kind(s, mi, ti)
                    prim_ids_gpu[unsafe_offset=k].id1           = Int64(mi)
                    prim_ids_gpu[unsafe_offset=k].id2           = Int64(ti * 3)
                    prim_ids_gpu[unsafe_offset=k].materialIndex = Int64(mat_idx) if mat_idx >= 0 else Int64(default_mat_idx)
            else:
                var gidx = orig - Int(total_tris)
                var ci = Int(group_curve_idx[unsafe_offset=gidx])
                var curve_mat_idx = Int(s[unsafe_offset=0].curves_mat[ci])
                prim_ids_gpu[unsafe_offset=k].type          = PrimKind.curve
                prim_ids_gpu[unsafe_offset=k].id1           = Int64(ci)
                prim_ids_gpu[unsafe_offset=k].id2           = Int64(group_id2[unsafe_offset=gidx])
                prim_ids_gpu[unsafe_offset=k].materialIndex = Int64(curve_al_mat_idx[unsafe_offset=ci]) if s[unsafe_offset=0].curves_al[ci] else (Int64(curve_mat_idx) if curve_mat_idx >= 0 else Int64(default_mat_idx))
            prim_ids_gpu[unsafe_offset=k].instanceIdx = Int32(-1)
            prim_ids_gpu[unsafe_offset=k]._pad0 = Int8(0); prim_ids_gpu[unsafe_offset=k]._pad1 = Int8(0); prim_ids_gpu[unsafe_offset=k]._pad2 = Int8(0)

    parallelize(fill_chunk, (Int(n_gpu) + PRIM_CHUNK - 1) // PRIM_CHUNK)

    for k in range(0 if shared_tlas else Int(tl_prims)):   # shared: filled above
        var orig = Int(bvh_order[unsafe_offset=k]) + tl_first
        if orig < Int(total_tris):
            var mi   = Int(tri_mesh[unsafe_offset=orig])
            var ti   = Int(tri_local[unsafe_offset=orig])
            if s[unsafe_offset=0].meshes[mi].is_area_light:
                var al_idx = Int(mesh_al_idx[unsafe_offset=mi])
                prim_ids[unsafe_offset=k].type          = PrimKind.emitter
                prim_ids[unsafe_offset=k].id1           = Int64(al_idx)
                prim_ids[unsafe_offset=k].id2           = (Int64(mi) << 32) | Int64(ti)
                prim_ids[unsafe_offset=k].materialIndex = Int64(al_mat_base + al_idx)
            else:
                var mat_idx = Int(s[unsafe_offset=0].meshes[mi].mat_idx)
                prim_ids[unsafe_offset=k].type          = _tri_kind(s, mi, ti)
                prim_ids[unsafe_offset=k].id1           = Int64(mi)
                prim_ids[unsafe_offset=k].id2           = Int64(ti * 3)
                prim_ids[unsafe_offset=k].materialIndex = Int64(mat_idx) if mat_idx >= 0 else Int64(default_mat_idx)
        elif orig < Int(total_tris) + Int(total_curve_groups):
            var gidx = orig - Int(total_tris)
            var ci = Int(group_curve_idx[unsafe_offset=gidx])
            var curve_mat_idx = Int(s[unsafe_offset=0].curves_mat[ci])
            prim_ids[unsafe_offset=k].type          = PrimKind.curve
            prim_ids[unsafe_offset=k].id1           = Int64(ci)
            prim_ids[unsafe_offset=k].id2           = Int64(group_id2[unsafe_offset=gidx])
            prim_ids[unsafe_offset=k].materialIndex = Int64(curve_al_mat_idx[unsafe_offset=ci]) if s[unsafe_offset=0].curves_al[ci] else (Int64(curve_mat_idx) if curve_mat_idx >= 0 else Int64(default_mat_idx))
        else:
            prim_ids[unsafe_offset=k].type          = PrimKind.instances
            prim_ids[unsafe_offset=k].id1           = Int64(n_templates)
            prim_ids[unsafe_offset=k].id2           = Int64(0)
            prim_ids[unsafe_offset=k].materialIndex = Int64(0)
        # instanceIdx is only meaningful on a *resolved* triangle hit (set by
        # traverse_bvh2_core's type==6 branch when it recurses into a BLAS) —
        # every ordinary top-level entry here, instance leaves included,
        # starts at -1.
        prim_ids[unsafe_offset=k].instanceIdx = Int32(-1)
        prim_ids[unsafe_offset=k]._pad0 = Int8(0); prim_ids[unsafe_offset=k]._pad1 = Int8(0)
        prim_ids[unsafe_offset=k]._pad2 = Int8(0)
        if prim_ids[unsafe_offset=k].type == PrimKind.instances:
            prim_ids[unsafe_offset=k]._pad0 = inst_wide

    for mi in range(n_extra):
        var k = Int(tl_prims) + mi
        var merged_mesh = _is_real_ptr(meshes[unsafe_offset=mi].materials)
        prim_ids[unsafe_offset=k].instanceIdx = Int32(-1)
        prim_ids[unsafe_offset=k]._pad0 = Int8(0); prim_ids[unsafe_offset=k]._pad1 = Int8(0); prim_ids[unsafe_offset=k]._pad2 = Int8(0)
        if s[unsafe_offset=0].meshes[mi].is_area_light:
            var al_idx = Int(mesh_al_idx[unsafe_offset=mi])
            prim_ids[unsafe_offset=k].type = PrimKind.emitter
            prim_ids[unsafe_offset=k].id1 = Int64(al_idx)
            prim_ids[unsafe_offset=k].id2 = Int64(mi) << 32
            prim_ids[unsafe_offset=k].materialIndex = Int64(al_mat_base + al_idx)
        else:
            var mat_idx = Int(s[unsafe_offset=0].meshes[mi].mat_idx)
            prim_ids[unsafe_offset=k].type = PrimKind.triangle
            prim_ids[unsafe_offset=k].id1 = Int64(-1 if merged_mesh else mi)
            prim_ids[unsafe_offset=k].id2 = Int64(0)
            prim_ids[unsafe_offset=k].materialIndex = Int64(mat_idx) if mat_idx >= 0 else Int64(default_mat_idx)
    if not shared_tlas:
        bvh_order.unsafe_free()
    tri_mesh.unsafe_free(); tri_local.unsafe_free(); bvh_order_gpu.unsafe_free(); mesh_al_idx.unsafe_free()
    curve_al_mat_idx.unsafe_free()
    curve_group_base.unsafe_free(); group_curve_idx.unsafe_free(); group_id2.unsafe_free()

    # ---- Sampler params ----
    var spp = s[unsafe_offset=0].samples_per_pixel
    var log2_spp = Int32(0)
    var tmp_spp = spp
    while tmp_spp > Int32(1):
        tmp_spp >>= 1
        log2_spp += 1
    var log4_spp = (log2_spp + Int32(1)) / Int32(2)
    var dim = max(s[unsafe_offset=0].film_w, s[unsafe_offset=0].film_h)
    var log2_dim = Int32(0)
    var tmp_dim = dim
    while tmp_dim > Int32(1):
        tmp_dim >>= 1
        log2_dim += 1
    var n_base4 = log2_dim + log4_spp

    # ---- Filter norms ----
    var norm_x = gaussian_norm(s[unsafe_offset=0].filter_support_x, s[unsafe_offset=0].filter_sigma)
    var norm_y = gaussian_norm(s[unsafe_offset=0].filter_support_y, s[unsafe_offset=0].filter_sigma)
    var fweight = Float32(1.0)

    # ---- RNG seed from time ----
    var rng_seed = UInt64(perf_counter_ns())

    # ---- Film filename copy ----
    var fname = unsafe_alloc[UInt8](PSC_FILE_MAX)
    var fnstr = s[unsafe_offset=0].film_filename
    var fnlen = min(fnstr.byte_length(), PSC_FILE_MAX - 1)
    for fi in range(fnlen): fname[unsafe_offset=fi] = fnstr.unsafe_ptr()[unsafe_offset=fi]
    if env_on["GONZALES_FILM_EXR"]() and fnlen < PSC_FILE_MAX - 5:   # an HDR film whatever the scene asks (training data)
        var dot = fnlen
        for fi in range(fnlen):
            if fname[unsafe_offset=fi] == UInt8(46): dot = fi
        var ext = String(".exr")
        for k in range(4): fname[unsafe_offset=dot + k] = ext.unsafe_ptr()[unsafe_offset=k]
        fnlen = dot + 4
    fname[unsafe_offset=fnlen] = UInt8(0)

    # ---- Texture filename table ----
    var n_tex = len(s[unsafe_offset=0].tex_names)
    var tex_ptrs = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(n_tex, 1))
    for ti in range(n_tex):
        var fstr = s[unsafe_offset=0].tex_files[ti]
        var slen = fstr.byte_length()
        var copy = unsafe_alloc[UInt8](slen + 1)
        for ci in range(slen): copy[unsafe_offset=ci] = fstr.unsafe_ptr()[unsafe_offset=ci]
        copy[unsafe_offset=slen] = UInt8(0)
        tex_ptrs[unsafe_offset=ti] = copy
    var tex_map = unsafe_alloc[Float32](16 * max(n_tex, 1))
    for ti in range(n_tex):
        for c in range(16): tex_map[unsafe_offset=16 * ti + c] = GpuTexture.UV_IDENTITY[c]
    for k in range(len(s[unsafe_offset=0].map_tex_idx)):
        for c in range(16):
            tex_map[unsafe_offset=16 * s[unsafe_offset=0].map_tex_idx[k] + c] = s[unsafe_offset=0].map_tex_map[16 * k + c]

    # ---- Fill output struct ----
    psc[unsafe_offset=0].materials        = mats
    psc[unsafe_offset=0].material_count   = Int32(n_mats)
    psc[unsafe_offset=0].area_lights      = al_list
    psc[unsafe_offset=0].area_light_count = al_count
    psc[unsafe_offset=0].meshes           = meshes
    psc[unsafe_offset=0].mesh_pts         = out_pts
    psc[unsafe_offset=0].mesh_vis         = out_vis
    psc[unsafe_offset=0].mesh_fis         = out_fis
    psc[unsafe_offset=0].mesh_n_verts     = out_nv
    psc[unsafe_offset=0].mesh_n_tris      = out_nt
    psc[unsafe_offset=0].mesh_uv_n_verts  = out_uv_nv
    psc[unsafe_offset=0].mesh_nrm_n_verts = out_nrm_nv
    psc[unsafe_offset=0].mesh_count       = Int32(n_meshes)
    # One top level for everyone: the host passes that read bvh_nodes/prim_ids (normal and depth layers, guiding
    # bounds, the empty-scene test) must see the instances too, as the renderers reading the *_cpu names do.
    if not shared_tlas:
        bvh_nodes_gpu.unsafe_free(); prim_ids_gpu.unsafe_free()
    psc[unsafe_offset=0].bvh_nodes        = bvh_nodes
    psc[unsafe_offset=0].prim_ids         = prim_ids
    psc[unsafe_offset=0].bvh_node_count   = node_count
    psc[unsafe_offset=0].prim_count       = tl_prims + Int32(n_extra)
    psc[unsafe_offset=0].bvh_nodes_cpu      = bvh_nodes
    psc[unsafe_offset=0].prim_ids_cpu       = prim_ids
    psc[unsafe_offset=0].bvh_node_count_cpu = node_count
    psc[unsafe_offset=0].curve_root         = split_gpu[1] if shared_tlas and not apart else Int32(-1)
    psc[unsafe_offset=0].curve_first        = total_tris if apart else Int32(-1)
    psc[unsafe_offset=0].bvh4               = BVH4.none()
    psc[unsafe_offset=0].prim_count_cpu     = tl_prims + Int32(n_extra)
    psc[unsafe_offset=0].blas_nodes_arr   = blas_nodes_arr
    psc[unsafe_offset=0].blas_primids_arr = blas_primids_arr
    psc[unsafe_offset=0].blas_node_counts   = blas_node_counts
    psc[unsafe_offset=0].blas_primid_counts = blas_primid_counts
    psc[unsafe_offset=0].blas_count       = Int32(n_templates)
    psc[unsafe_offset=0].blas_total       = Int32(blas_total)
    psc[unsafe_offset=0].instances        = instances_c
    psc[unsafe_offset=0].instance_count   = total_instances
    psc[unsafe_offset=0].instance_prefix  = Int32(n_ci) if prune_inst else Int32(0)
    psc[unsafe_offset=0].instance_motion  = inst_motion
    var n_moving = 0
    for k in range(Int(total_instances)):
        if inst_motion[unsafe_offset=k] >= Int32(0): n_moving += 1
    var moving = unsafe_alloc[Int32](max(n_moving, 1))
    n_moving = 0
    for k in range(Int(total_instances)):
        if inst_motion[unsafe_offset=k] >= Int32(0):
            moving[unsafe_offset=n_moving] = Int32(k)
            n_moving += 1
    psc[unsafe_offset=0].moving_instances = moving
    psc[unsafe_offset=0].moving_count     = Int32(n_moving)
    psc[unsafe_offset=0].motions          = motions
    psc[unsafe_offset=0].motion_count     = Int32(n_motion)
    psc[unsafe_offset=0].camera_motion    = s[unsafe_offset=0].camera_motion
    psc[unsafe_offset=0].transform_times  = s[unsafe_offset=0].transform_times
    psc[unsafe_offset=0].shutter          = s[unsafe_offset=0].shutter
    psc[unsafe_offset=0].template_mesh_start = template_mesh_start
    psc[unsafe_offset=0].template_mesh_end   = template_mesh_end
    psc[unsafe_offset=0].film_w           = s[unsafe_offset=0].film_w
    psc[unsafe_offset=0].film_h           = s[unsafe_offset=0].film_h
    psc[unsafe_offset=0].crop_x0          = s[unsafe_offset=0].crop_x0
    psc[unsafe_offset=0].crop_x1          = s[unsafe_offset=0].crop_x1
    psc[unsafe_offset=0].crop_y0          = s[unsafe_offset=0].crop_y0
    psc[unsafe_offset=0].crop_y1          = s[unsafe_offset=0].crop_y1
    psc[unsafe_offset=0].camera_fov       = s[unsafe_offset=0].camera_fov
    psc[unsafe_offset=0].camera_lens_radius    = s[unsafe_offset=0].lens_radius
    psc[unsafe_offset=0].camera_focal_distance = s[unsafe_offset=0].focal_distance
    psc[unsafe_offset=0].camera_medium         = s[unsafe_offset=0].camera_medium
    psc[unsafe_offset=0].film_iso         = s[unsafe_offset=0].film_iso
    psc[unsafe_offset=0].film_exposuretime = s[unsafe_offset=0].film_exposuretime
    var film_wb = _film_white_balance_matrix(s[unsafe_offset=0].film_whitebalance)
    if named_sensor_is_supported(s[unsafe_offset=0].film_sensor):
        var sensor_fit = named_sensor_srgb_matrix(s[unsafe_offset=0].film_sensor, s[unsafe_offset=0].film_whitebalance)
        if sensor_fit[0]:
            film_wb = sensor_fit[1]
    psc[unsafe_offset=0].film_wb          = film_wb
    psc[unsafe_offset=0].film_max_comp    = s[unsafe_offset=0].film_max_comp
    psc[unsafe_offset=0].film_filename    = fname
    psc[unsafe_offset=0].filter_sigma     = s[unsafe_offset=0].filter_sigma
    psc[unsafe_offset=0].filter_support_x = s[unsafe_offset=0].filter_support_x
    psc[unsafe_offset=0].filter_support_y = s[unsafe_offset=0].filter_support_y
    psc[unsafe_offset=0].filter_type      = s[unsafe_offset=0].filter_type
    psc[unsafe_offset=0].filter_norm_x    = norm_x
    psc[unsafe_offset=0].filter_norm_y    = norm_y
    psc[unsafe_offset=0].filter_weight    = fweight
    psc[unsafe_offset=0].camera_fov       = s[unsafe_offset=0].camera_fov
    psc[unsafe_offset=0].samples_per_pixel = spp
    psc[unsafe_offset=0].log2_spp         = log2_spp
    psc[unsafe_offset=0].n_base4_digits   = n_base4
    psc[unsafe_offset=0].max_depth        = s[unsafe_offset=0].max_depth
    psc[unsafe_offset=0].rng_seed         = rng_seed
    psc[unsafe_offset=0].sppm_radius           = s[unsafe_offset=0].sppm_radius
    psc[unsafe_offset=0].sppm_photons_per_iter = s[unsafe_offset=0].sppm_photons_per_iter
    psc[unsafe_offset=0].tex_filenames    = tex_ptrs
    psc[unsafe_offset=0].tex_count        = Int32(n_tex)
    psc[unsafe_offset=0].tex_map          = tex_map
    psc[unsafe_offset=0].host_textures    = Pointer[GpuTexture, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].tex_prefetch     = Pointer[TexPrefetch, MutUntrackedOrigin].unsafe_dangling()

    # ---- Normal maps, converted once into LEAN slope space ----
    # Only the SMS/MNEE manifold walk reads these; ordinary shading samples
    # the same file through the usual texture path. The walk additionally
    # needs the normal's analytic derivatives, which bilinear interpolation
    # of the raw RGB does not give consistently with the reference -- see
    # geometry.mojo's NormalSlopeMap for the representation and
    # sms.mojo's nmap_eval/nmap_eval_derivs for the evaluation.
    psc[unsafe_offset=0].nmaps = Pointer[NormalSlopeMap, MutUntrackedOrigin].unsafe_dangling()
    if n_tex > 0:
        var nmaps = unsafe_alloc[NormalSlopeMap](n_tex)
        for ti in range(n_tex):
            nmaps[unsafe_offset=ti] = normal_slope_map_none()
        # Each map is decoded and converted independently, and a scene can have
        # many (Bistro: 132, ~15 s of startup serially), so convert them on all
        # cores. First collect the distinct texture indices, in material order.
        var is_nmap = unsafe_alloc[Bool](n_tex)
        for ti in range(n_tex):
            is_nmap[unsafe_offset=ti] = False
        var nm_idx = unsafe_alloc[Int](n_tex)
        var n_nm = 0
        for mi in range(n_mats):
            var nti = Int(mats[unsafe_offset=mi].normal_tex_idx)
            if nti >= 0 and nti < n_tex and not is_nmap[unsafe_offset=nti]:
                is_nmap[unsafe_offset=nti] = True
                nm_idx[unsafe_offset=n_nm] = nti
                n_nm += 1
        # (w, h) of each map skipped for not being square, reported below in order.
        var nonsquare = unsafe_alloc[Int32](max(n_nm, 1) * 2)
        var next_nm = unsafe_alloc[Int32](1)
        next_nm[unsafe_offset=0] = Int32(0)

        def nmap_worker(_worker_idx: Int) {imm}:
            while True:
                var k = Int(Atomic.fetch_add(next_nm, Int32(1)))
                if k >= n_nm:
                    break
                var nti = nm_idx[unsafe_offset=k]
                nonsquare[unsafe_offset=k * 2] = Int32(0); nonsquare[unsafe_offset=k * 2 + 1] = Int32(0)
                var np_ptr = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](1)
                var nw_out = unsafe_alloc[Int32](1); var nh_out = unsafe_alloc[Int32](1)
                nw_out[unsafe_offset=0] = Int32(0); nh_out[unsafe_offset=0] = Int32(0)
                var nm_ok = external_call["load_texture_rgb", Int32,
                    Pointer[UInt8, MutUntrackedOrigin],
                    Pointer[Pointer[Float32, MutUntrackedOrigin], MutUntrackedOrigin],
                    Pointer[Int32, MutUntrackedOrigin], Pointer[Int32, MutUntrackedOrigin],
                    Int32](
                    tex_ptrs[unsafe_offset=nti], np_ptr, nw_out, nh_out, Int32(1))   # raw=1: no sRGB decode
                var nw = Int(nw_out[unsafe_offset=0]); var nh = Int(nh_out[unsafe_offset=0])
                nw_out.unsafe_free(); nh_out.unsafe_free()
                if nm_ok != Int32(0) and nw > 0 and nw == nh:
                    var src = np_ptr[unsafe_offset=0]
                    var slopes = unsafe_alloc[Float32](2 * nw * nh)
                    for i in range(nw * nh):
                        var nx = Float32(2.0)*src[unsafe_offset=i*3+0] - Float32(1.0)
                        var ny = Float32(2.0)*src[unsafe_offset=i*3+1] - Float32(1.0)
                        var nz = Float32(2.0)*src[unsafe_offset=i*3+2] - Float32(1.0)
                        var ln = sqrt(nx*nx + ny*ny + nz*nz)
                        if ln > Float32(1e-8) and abs(nz) > Float32(1e-6):
                            slopes[unsafe_offset=i*2+0] = -nx / nz
                            slopes[unsafe_offset=i*2+1] = -ny / nz
                        else:
                            slopes[unsafe_offset=i*2+0] = Float32(0.0)
                            slopes[unsafe_offset=i*2+1] = Float32(0.0)
                    nmaps[unsafe_offset=nti] = NormalSlopeMap(slopes, Int32(nw))
                    _ = external_call["free_texture_rgb", Int32,
                        Pointer[Float32, MutUntrackedOrigin]](src)
                elif nm_ok != Int32(0) and nw > 0:
                    # Non-square: the slope-map addressing (and the reference it
                    # mirrors) assumes square, power-of-two maps. Leave res == 0
                    # so the walk falls back to the smooth surface rather than
                    # reading the map with the wrong stride.
                    nonsquare[unsafe_offset=k * 2] = Int32(nw); nonsquare[unsafe_offset=k * 2 + 1] = Int32(nh)
                    _ = external_call["free_texture_rgb", Int32,
                        Pointer[Float32, MutUntrackedOrigin]](np_ptr[unsafe_offset=0])
                np_ptr.unsafe_free()

        if n_nm > 0:
            parallelize(nmap_worker, min(num_performance_cores(), n_nm))
        for k in range(n_nm):
            if nonsquare[unsafe_offset=k * 2] > Int32(0):
                print("warning: normal map is not square (", Int(nonsquare[unsafe_offset=k * 2]), "x", Int(nonsquare[unsafe_offset=k * 2 + 1]),
                      "), SMS manifold walk will treat this surface as smooth")
        is_nmap.unsafe_free(); nm_idx.unsafe_free(); nonsquare.unsafe_free(); next_nm.unsafe_free()
        psc[unsafe_offset=0].nmaps = nmaps

    # ---- Non-area lights ----
    var nd = len(s[unsafe_offset=0].distant_dirs) // 3
    if nd > 0:
        var dl_buf = unsafe_alloc[DistantLight](nd)
        for i in range(nd):
            dl_buf[unsafe_offset=i] = DistantLight(
                Vec3f(s[unsafe_offset=0].distant_dirs[i*3+0], s[unsafe_offset=0].distant_dirs[i*3+1], s[unsafe_offset=0].distant_dirs[i*3+2]),
                Float32(0),
                RGB(s[unsafe_offset=0].distant_rgbs[i*3+0], s[unsafe_offset=0].distant_rgbs[i*3+1], s[unsafe_offset=0].distant_rgbs[i*3+2]),
                Float32(0))
        psc[unsafe_offset=0].distant_lights = dl_buf
    else:
        psc[unsafe_offset=0].distant_lights = Pointer[DistantLight, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].distant_count = Int32(nd)

    var np2 = len(s[unsafe_offset=0].point_pos) // 3
    if np2 > 0:
        var pl_buf = unsafe_alloc[PointLight](np2)
        for i in range(np2):
            pl_buf[unsafe_offset=i] = PointLight(
                Point3f(s[unsafe_offset=0].point_pos[i*3+0], s[unsafe_offset=0].point_pos[i*3+1], s[unsafe_offset=0].point_pos[i*3+2]),
                s[unsafe_offset=0].point_spot[i*5+3],
                RGB(s[unsafe_offset=0].point_rgbs[i*3+0], s[unsafe_offset=0].point_rgbs[i*3+1], s[unsafe_offset=0].point_rgbs[i*3+2]),
                s[unsafe_offset=0].point_spot[i*5+4],
                Vec3f(s[unsafe_offset=0].point_spot[i*5+0], s[unsafe_offset=0].point_spot[i*5+1], s[unsafe_offset=0].point_spot[i*5+2]),
                Float32(0))
        psc[unsafe_offset=0].point_lights = pl_buf
    else:
        psc[unsafe_offset=0].point_lights = Pointer[PointLight, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].point_count = Int32(np2)
    psc[unsafe_offset=0].point_motion = _motion_index(s[unsafe_offset=0].point_motion_pairs, np2)
    psc[unsafe_offset=0].distant_motion = _motion_index(s[unsafe_offset=0].distant_motion_pairs, nd)

    var ni = len(s[unsafe_offset=0].inf_tex_idx)
    if ni > 0:
        var il_buf = unsafe_alloc[InfiniteLight](ni)
        for i in range(ni):
            var tidx = s[unsafe_offset=0].inf_tex_idx[i]
            var sc = RGB(s[unsafe_offset=0].inf_rgb[i*3+0], s[unsafe_offset=0].inf_rgb[i*3+1], s[unsafe_offset=0].inf_rgb[i*3+2])
            var cdf_w = Int32(0); var cdf_h = Int32(0)
            var cdf_ptr = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            var raw_pixels = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            if tidx >= Int32(0):
                var fname2 = psc[unsafe_offset=0].tex_filenames[unsafe_offset=Int(tidx)]
                var pixels_ptr = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](1)
                var iw_out = unsafe_alloc[Int32](1); var ih_out = unsafe_alloc[Int32](1)
                iw_out[unsafe_offset=0] = Int32(0); ih_out[unsafe_offset=0] = Int32(0)
                var load_ok = external_call["load_texture_rgb", Int32,
                    Pointer[UInt8, MutUntrackedOrigin],
                    Pointer[Pointer[Float32, MutUntrackedOrigin], MutUntrackedOrigin],
                    Pointer[Int32, MutUntrackedOrigin], Pointer[Int32, MutUntrackedOrigin],
                    Int32](
                    fname2, pixels_ptr, iw_out, ih_out, Int32(0))
                var iw = Int(iw_out[unsafe_offset=0]); var ih = Int(ih_out[unsafe_offset=0])
                iw_out.unsafe_free(); ih_out.unsafe_free()
                if load_ok != Int32(0) and iw > 0 and ih > 0:
                    var pixels = pixels_ptr[unsafe_offset=0]
                    # Do NOT vertically flip here (removed a flip added in
                    # 73f368fd "fix upside-down environment"): in this equal-area
                    # octahedral mapping, row-flip (v -> 1-v) mirrors the decoded
                    # direction's Y axis, not Z/elevation, so it wasn't a valid
                    # "upside-down" fix. Confirmed wrong via cast-shadow direction
                    # (bunny-fur) vs env map luminance centroid; see
                    # project_infinite_light_shadows memory.
                    raw_pixels = pixels
                    var cdf_buf = env_build_cdf(pixels, iw, ih)
                    cdf_ptr = cdf_buf
                    cdf_w = Int32(iw); cdf_h = Int32(ih)
                pixels_ptr.unsafe_free()
            var w2l = unsafe_alloc[Float32](16)
            var light_ctm_base = i * 16
            var is_identity = True
            for ci in range(16):
                var expected = Float32(1) if (ci == 0 or ci == 5 or ci == 10 or ci == 15) else Float32(0)
                if s[unsafe_offset=0].inf_ctm[light_ctm_base + ci] != expected:
                    is_identity = False
                    break
            if is_identity:
                _psc_identity(w2l)
            else:
                var light_ctm_tmp = unsafe_alloc[Float32](16)
                for ci in range(16): light_ctm_tmp[unsafe_offset=ci] = s[unsafe_offset=0].inf_ctm[light_ctm_base + ci]
                _ = matrix_invert(light_ctm_tmp, w2l)
                light_ctm_tmp.unsafe_free()
            var has_portal = s[unsafe_offset=0].inf_has_portal[i]
            var portal_base = i * 12
            var pp0 = Point3f(s[unsafe_offset=0].inf_portal[portal_base],     s[unsafe_offset=0].inf_portal[portal_base + 1],  s[unsafe_offset=0].inf_portal[portal_base + 2])
            var pp1 = Point3f(s[unsafe_offset=0].inf_portal[portal_base + 3], s[unsafe_offset=0].inf_portal[portal_base + 4],  s[unsafe_offset=0].inf_portal[portal_base + 5])
            var pp2 = Point3f(s[unsafe_offset=0].inf_portal[portal_base + 6], s[unsafe_offset=0].inf_portal[portal_base + 7],  s[unsafe_offset=0].inf_portal[portal_base + 8])
            var pp3 = Point3f(s[unsafe_offset=0].inf_portal[portal_base + 9], s[unsafe_offset=0].inf_portal[portal_base + 10], s[unsafe_offset=0].inf_portal[portal_base + 11])
            il_buf[unsafe_offset=i] = InfiniteLight(sc, tidx, cdf_w, cdf_h, cdf_ptr, raw_pixels, w2l,
                                                     has_portal, pp0, pp1, pp2, pp3, Int32(0))
        psc[unsafe_offset=0].infinite_lights = il_buf
    else:
        psc[unsafe_offset=0].infinite_lights = Pointer[InfiniteLight, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].infinite_count = Int32(ni)

    # ---- Analytical spheres ----
    var ns = len(s[unsafe_offset=0].spheres_cx)
    if ns > 0:
        var sph_buf = unsafe_alloc[Sphere](ns)
        for i in range(ns):
            var em = RGB(s[unsafe_offset=0].spheres_rgb[i].r, s[unsafe_offset=0].spheres_rgb[i].g, s[unsafe_offset=0].spheres_rgb[i].b)
            var al_flag = Int8(1) if s[unsafe_offset=0].spheres_al[i] else Int8(0)
            var sph_mat_idx = s[unsafe_offset=0].spheres_mat[i]
            if sph_mat_idx == Int32(-1) and not s[unsafe_offset=0].spheres_al[i]:
                sph_mat_idx = default_mat_idx
            sph_buf[unsafe_offset=i] = Sphere(
                Point3f(s[unsafe_offset=0].spheres_cx[i], s[unsafe_offset=0].spheres_cy[i], s[unsafe_offset=0].spheres_cz[i]),
                s[unsafe_offset=0].spheres_r[i],
                sph_mat_idx,
                al_flag,
                Int8(0), Int8(0), Int8(0),
                em)
        psc[unsafe_offset=0].spheres = sph_buf
    else:
        psc[unsafe_offset=0].spheres = Pointer[Sphere, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].sphere_count = Int32(ns)
    var sph_motion = unsafe_alloc[Int32](max(ns, 1))
    for i in range(ns):
        sph_motion[unsafe_offset=i] = s[unsafe_offset=0].spheres_motion[i]
    psc[unsafe_offset=0].sphere_motion = sph_motion

    # ---- Native curves (hair/fur) ----
    # n_pieces per curve (flatness-adaptive) was already computed above for
    # the per-piece BVH leaf construction — reuse it here instead of
    # recomputing.
    var nc = len(s[unsafe_offset=0].curves_mat)
    if nc > 0:
        var curve_buf = unsafe_alloc[Curve](nc)

        def curve_chunk(chunk: Int) {imm}:
            for i in range(chunk * CURVE_CHUNK, min(chunk * CURVE_CHUNK + CURVE_CHUNK, nc)):
                var cb = i * 12
                curve_buf[unsafe_offset=i] = Curve(
                    Point3f(s[unsafe_offset=0].curves_cp[cb+0], s[unsafe_offset=0].curves_cp[cb+1], s[unsafe_offset=0].curves_cp[cb+2]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+3], s[unsafe_offset=0].curves_cp[cb+4], s[unsafe_offset=0].curves_cp[cb+5]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+6], s[unsafe_offset=0].curves_cp[cb+7], s[unsafe_offset=0].curves_cp[cb+8]),
                    Point3f(s[unsafe_offset=0].curves_cp[cb+9], s[unsafe_offset=0].curves_cp[cb+10], s[unsafe_offset=0].curves_cp[cb+11]),
                    s[unsafe_offset=0].curves_w0[i], s[unsafe_offset=0].curves_w1[i], s[unsafe_offset=0].curves_mat[i], curve_n_pieces[unsafe_offset=i], s[unsafe_offset=0].curves_flat[i])

        parallelize(curve_chunk, n_curve_chunks)
        psc[unsafe_offset=0].curves = curve_buf
    else:
        psc[unsafe_offset=0].curves = Pointer[Curve, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].curve_count = Int32(nc)
    curve_n_pieces.unsafe_free()

    # ---- Curve area light NEE entries (al_list[n_al_mesh:]) ----
    # Mirrors the mesh area-light loop above, but needs curve_buf/n_pieces
    # (curve_light_tube_area), which only exist from this point on.
    var cl_running = Int32(0)
    for i in range(nc):
        if s[unsafe_offset=0].curves_al[i]:
            var idx = n_al_mesh + Int(cl_running)
            al_list[unsafe_offset=idx].meshIdx    = Int32(i)
            al_list[unsafe_offset=idx].n_tris     = Int32(0)
            al_list[unsafe_offset=idx].tri_cdf    = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            al_list[unsafe_offset=idx].emission   = s[unsafe_offset=0].curves_al_rgb[i]
            al_list[unsafe_offset=idx].total_area = curve_light_tube_area(psc[unsafe_offset=0].curves[unsafe_offset=i])
            al_list[unsafe_offset=idx].kind       = Int8(1)
            var crv = psc[unsafe_offset=0].curves[unsafe_offset=i]
            var cmin = Vec3f(Float32(3.0e38))
            var cmax = Vec3f(Float32(-3.0e38))
            for piece in range(max(Int(crv.n_pieces), 1)):
                var (q0, q1, r0, r1) = curve_piece_endpoints(crv, piece)
                var r = max(r0, r1)
                cmin = Vec3f(min(cmin.x, min(q0.x, q1.x) - r), min(cmin.y, min(q0.y, q1.y) - r), min(cmin.z, min(q0.z, q1.z) - r))
                cmax = Vec3f(max(cmax.x, max(q0.x, q1.x) + r), max(cmax.y, max(q0.y, q1.y) + r), max(cmax.z, max(q0.z, q1.z) + r))
            var cem = s[unsafe_offset=0].curves_al_rgb[i]
            lt_base.append(len(lt_bounds))
            lt_bounds.append(LightBounds(cmin, cmax, Vec3f(Float32(0), Float32(0), Float32(1)),
                                         max(cem.r, max(cem.g, cem.b)) * PI * al_list[unsafe_offset=idx].total_area,
                                         Float32(-1), Float32(0), True))
            cl_running += 1
    psc[unsafe_offset=0].area_light_count = Int32(n_al_mesh) + cl_running

    # ---- Heterogeneous density grids ("uniformgrid" media) ----
    var ng = len(s[unsafe_offset=0].grid_nx)
    if ng > 0:
        var grid_buf = unsafe_alloc[Grid](ng)
        for i in range(ng):
            var nx = s[unsafe_offset=0].grid_nx[i]; var ny = s[unsafe_offset=0].grid_ny[i]; var nz = s[unsafe_offset=0].grid_nz[i]
            var n_voxels = Int(nx) * Int(ny) * Int(nz)
            var density_buf = unsafe_alloc[Float32](max(n_voxels, 1))
            var base = Int(s[unsafe_offset=0].grid_density_base[i])
            var max_d = Float32(0.0)
            for vi in range(n_voxels):
                var dv = s[unsafe_offset=0].grid_density[base + vi]
                density_buf[unsafe_offset=vi] = dv
                if dv > max_d: max_d = dv
            var ctm_tmp = unsafe_alloc[Float32](16)
            var w2m = unsafe_alloc[Float32](16)
            for ci in range(16):
                ctm_tmp[unsafe_offset=ci] = s[unsafe_offset=0].grid_ctm[i*16 + ci]
            _ = matrix_invert(ctm_tmp, w2m)
            var w2m_simd = SIMD[DType.float32, 16](
                w2m[unsafe_offset=0], w2m[unsafe_offset=1], w2m[unsafe_offset=2], w2m[unsafe_offset=3], w2m[unsafe_offset=4], w2m[unsafe_offset=5], w2m[unsafe_offset=6], w2m[unsafe_offset=7],
                w2m[unsafe_offset=8], w2m[unsafe_offset=9], w2m[unsafe_offset=10], w2m[unsafe_offset=11], w2m[unsafe_offset=12], w2m[unsafe_offset=13], w2m[unsafe_offset=14], w2m[unsafe_offset=15])
            grid_buf[unsafe_offset=i] = Grid(
                density_buf, nx, ny, nz,
                Point3f(s[unsafe_offset=0].grid_p0[i*3], s[unsafe_offset=0].grid_p0[i*3+1], s[unsafe_offset=0].grid_p0[i*3+2]),
                Point3f(s[unsafe_offset=0].grid_p1[i*3], s[unsafe_offset=0].grid_p1[i*3+1], s[unsafe_offset=0].grid_p1[i*3+2]),
                w2m_simd, max_d)
            ctm_tmp.unsafe_free(); w2m.unsafe_free()
        psc[unsafe_offset=0].grids = grid_buf
    else:
        psc[unsafe_offset=0].grids = Pointer[Grid, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].grid_count = Int32(ng)

    # ---- Sparse density grids ("nanovdb" media) ----
    # The .nvdb files themselves are loaded HERE, not at parse time (see
    # SceneParseState.nvdb_filenames's own comment) -- one C-bridge call per
    # grid, decompressing the whole blob (ZIP, for every real asset this
    # project has seen: bunny_cloud packs 146.6MB of grid into 76MB on
    # disk). A failed load (bad path, unsupported grid type -- the bridge
    # already refuses non-Float grids) leaves that medium with an empty
    # blob and a zero majorant, which nvdb_sample_density's index-bounds
    # check turns into "always returns background" rather than a crash --
    # silently wrong-looking (a missing cloud renders as empty air) but
    # never unsafe, and `print`ed so it isn't silent in the log.
    var nvg = len(s[unsafe_offset=0].nvdb_filenames)
    if nvg > 0:
        var nvdb_buf = unsafe_alloc[NvdbGrid](nvg)
        for i in range(nvg):
            var path_str = s[unsafe_offset=0].nvdb_filenames[i]
            var plen = path_str.byte_length()
            var cpath = unsafe_alloc[UInt8](plen + 1)
            for ci in range(plen):
                cpath[unsafe_offset=ci] = path_str.unsafe_ptr()[unsafe_offset=ci]
            cpath[unsafe_offset=plen] = UInt8(0)
            var gname = s[unsafe_offset=0].nvdb_gridnames[i]
            var glen = gname.byte_length()
            var cname = unsafe_alloc[UInt8](glen + 1)
            for ci in range(glen):
                cname[unsafe_offset=ci] = gname.unsafe_ptr()[unsafe_offset=ci]
            cname[unsafe_offset=glen] = UInt8(0)
            var handle = nvdb_load_named(cpath, cname) if glen > 0 else nvdb_load(cpath, Int32(0))
            # A named lookup that misses is normal for the density grid too:
            # some .nvdb files carry a single UNNAMED grid, so fall back to
            # "first grid by index" rather than failing the whole medium.
            if Int(handle) == 0 and glen > 0 and gname == "density":
                handle = nvdb_load(cpath, Int32(0))
            cname.unsafe_free()
            cpath.unsafe_free()

            var blob: Pointer[UInt8, MutUntrackedOrigin]
            var blob_size_v = Int64(0)
            var idx_min = Point3f(Float32(0), Float32(0), Float32(0))
            var idx_max = Point3f(Float32(-1), Float32(-1), Float32(-1))  # empty range: min > max
            var max_d = Float32(0.0)
            var imat = SIMD[DType.float32, 16](0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            var mvec = Vec3f(Float32(0), Float32(0), Float32(0))
            if Int(handle) == 0:
                # Expected and silent for a "temperature" grid the file does
                # not contain (a non-emissive volume); only a missing DENSITY
                # grid is worth warning about.
                if s[unsafe_offset=0].nvdb_gridnames[i] != "temperature":
                    print("Warning: could not load nanovdb grid '" + s[unsafe_offset=0].nvdb_gridnames[i] + "' from:", path_str)
                blob = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            else:
                var blob_size = Int(nvdb_size(handle))
                blob_size_v = Int64(blob_size)
                blob = unsafe_alloc[UInt8](max(blob_size, 1))
                var src = nvdb_data(handle)
                # memcpy, not a per-byte Mojo loop: bunny_cloud alone is
                # 146.6MB decompressed, and a scalar byte-index loop over
                # that is orders of magnitude slower than a real memcpy --
                # slow enough it looked like a hang/crash during bring-up.
                unsafe_memcpy(dest=blob, src=src, count=blob_size)
                var ibbmin = unsafe_alloc[Int32](3); var ibbmax = unsafe_alloc[Int32](3)
                nvdb_index_bbox(handle, ibbmin, ibbmax)
                idx_min = Point3f(Float32(ibbmin[unsafe_offset=0]), Float32(ibbmin[unsafe_offset=1]), Float32(ibbmin[unsafe_offset=2]))
                idx_max = Point3f(Float32(ibbmax[unsafe_offset=0]), Float32(ibbmax[unsafe_offset=1]), Float32(ibbmax[unsafe_offset=2]))
                ibbmin.unsafe_free(); ibbmax.unsafe_free()
                var lo = unsafe_alloc[Float32](1); var hi = unsafe_alloc[Float32](1)
                lo[unsafe_offset=0] = Float32(0); hi[unsafe_offset=0] = Float32(0)
                nvdb_value_range(handle, lo, hi)
                max_d = hi[unsafe_offset=0]
                lo.unsafe_free(); hi.unsafe_free()
                var im9 = unsafe_alloc[Float32](9); var v3 = unsafe_alloc[Float32](3)
                nvdb_map_invmatf(handle, im9); nvdb_map_vecf(handle, v3)
                imat = SIMD[DType.float32, 16](
                    im9[unsafe_offset=0], im9[unsafe_offset=1], im9[unsafe_offset=2], im9[unsafe_offset=3], im9[unsafe_offset=4], im9[unsafe_offset=5], im9[unsafe_offset=6], im9[unsafe_offset=7], im9[unsafe_offset=8],
                    Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0))
                mvec = Vec3f(v3[unsafe_offset=0], v3[unsafe_offset=1], v3[unsafe_offset=2])
                im9.unsafe_free(); v3.unsafe_free()
                nvdb_free(handle)

            var ctm_tmp2 = unsafe_alloc[Float32](16)
            var w2m2 = unsafe_alloc[Float32](16)
            for ci in range(16):
                ctm_tmp2[unsafe_offset=ci] = s[unsafe_offset=0].nvdb_ctm[i*16 + ci]
            _ = matrix_invert(ctm_tmp2, w2m2)
            var w2m2_simd = SIMD[DType.float32, 16](
                w2m2[unsafe_offset=0], w2m2[unsafe_offset=1], w2m2[unsafe_offset=2], w2m2[unsafe_offset=3], w2m2[unsafe_offset=4], w2m2[unsafe_offset=5], w2m2[unsafe_offset=6], w2m2[unsafe_offset=7],
                w2m2[unsafe_offset=8], w2m2[unsafe_offset=9], w2m2[unsafe_offset=10], w2m2[unsafe_offset=11], w2m2[unsafe_offset=12], w2m2[unsafe_offset=13], w2m2[unsafe_offset=14], w2m2[unsafe_offset=15])
            ctm_tmp2.unsafe_free(); w2m2.unsafe_free()

            nvdb_buf[unsafe_offset=i] = NvdbGrid(blob, blob_size_v, w2m2_simd, imat, mvec, idx_min, idx_max, max_d)
        psc[unsafe_offset=0].nvdb_grids = nvdb_buf
    else:
        psc[unsafe_offset=0].nvdb_grids = Pointer[NvdbGrid, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].nvdb_grid_count = Int32(nvg)

    # ---- Media ----
    var nm = len(s[unsafe_offset=0].med_g)
    if nm > 0:
        var med_buf = unsafe_alloc[Medium](nm)
        for i in range(nm):
            var sa = RGB(s[unsafe_offset=0].med_sa[i*3], s[unsafe_offset=0].med_sa[i*3+1], s[unsafe_offset=0].med_sa[i*3+2])
            var ss = RGB(s[unsafe_offset=0].med_ss[i*3], s[unsafe_offset=0].med_ss[i*3+1], s[unsafe_offset=0].med_ss[i*3+2])
            med_buf[unsafe_offset=i] = Medium(sa, ss, s[unsafe_offset=0].med_g[i],
                                  s[unsafe_offset=0].med_grid_idx[i], s[unsafe_offset=0].med_nvdb_idx[i],
                                  s[unsafe_offset=0].med_nvdb_temp_idx[i], s[unsafe_offset=0].med_le_scale[i],
                                  s[unsafe_offset=0].med_temp_offset[i], s[unsafe_offset=0].med_temp_scale[i],
                                  s[unsafe_offset=0].med_is_sss[i])
        psc[unsafe_offset=0].mediums = med_buf
    else:
        psc[unsafe_offset=0].mediums = Pointer[Medium, MutUntrackedOrigin].unsafe_dangling()
    psc[unsafe_offset=0].medium_count = Int32(nm)

    # ---- Area light picker: power/uniform CDF, and pbrt's light tree for the pick at a point ----
    var ls_n = Int(psc[unsafe_offset=0].area_light_count)
    var ls_cdf = unsafe_alloc[Float32](max(ls_n + 1, 2))
    ls_cdf[unsafe_offset=0] = Float32(0.0)
    var ls_total_power = Float32(0.0)
    for i in range(ls_n):
        var al = psc[unsafe_offset=0].area_lights[unsafe_offset=i]
        ls_total_power += al.emission.luma() * al.total_area
    # Half power, half uniform: a pure power pick gave small lights near the ground ~1e-7 probability.
    for i in range(ls_n):
        var al = psc[unsafe_offset=0].area_lights[unsafe_offset=i]
        var share = Float32(1.0) / Float32(max(ls_n, 1))
        if ls_total_power > Float32(0.0):
            share = Float32(0.5) * share + Float32(0.5) * al.emission.luma() * al.total_area / ls_total_power
        ls_cdf[unsafe_offset=i + 1] = ls_cdf[unsafe_offset=i] + share
    lt_base.append(len(lt_bounds))
    var tree_words = List[UInt32](length=LT_HEADER, fill=0)
    if ls_n > 0 and len(lt_base) == ls_n + 1 and env_str["GONZALES_LIGHT_TREE"]() != "0":
        try:
            tree_words = build_light_tree(lt_bounds, lt_base)
        except e:
            print("Warning: no light tree (", e, "), area lights picked by power")
    var tree = unsafe_alloc[UInt32](len(tree_words))
    for w in range(len(tree_words)):
        tree[unsafe_offset=w] = tree_words[w]
    psc[unsafe_offset=0].light_sampler = LightSampler(ls_cdf, Int32(ls_n), tree)
    var (lp_cdf, lp_n) = _light_pick_cdf(psc[unsafe_offset=0])   # after the BVH: needs its root
    psc[unsafe_offset=0].light_pick_cdf = lp_cdf
    psc[unsafe_offset=0].light_pick_n = Int32(lp_n)

def _light_pick_cdf(ref s: ParsedScene_Mojo) -> Tuple[Pointer[Float32, MutUntrackedOrigin], Int]:
    """VCM's and SPPM's light-path light pick: a CDF over EVERY light,
    proportional to its emitted power (pbrt's PowerLightSampler, Light::Phi)
    mixed half-and-half with uniform (see the end), in the pick order area,
    emitting sphere, distant, infinite, point. Returns the host
    CDF (n+1 entries, at least 2) and n.

    A uniform pick sent as many light paths to a dim light as to one 100x
    brighter, and every photon of the bright one then carried 100x the
    flux of the dim one's. Weighing by power gives every light path about
    the same flux. The bounding radius of distant/infinite lights is the
    TLAS root's, as _scene_bounding_sphere computes it on the device."""
    var n_area = Int(s.area_light_count)
    var n_sph = 0
    for i in range(Int(s.sphere_count)):
        if s.spheres[unsafe_offset=i].isAreaLight != Int8(0):
            n_sph += 1
    var nd = Int(s.distant_count)
    var ni = Int(s.infinite_count)
    var np_ = Int(s.point_count)
    var n = n_area + n_sph + nd + ni + np_
    var cdf = unsafe_alloc[Float32](max(n + 1, 2))
    cdf[unsafe_offset=0] = Float32(0)
    cdf[unsafe_offset=1] = Float32(0)
    var r = Float32(1)
    if s.bvh_node_count > Int32(0):
        var root = s.bvh_nodes[unsafe_offset=0]
        r = (root.max - root.min).length() * Float32(0.5)
        if r < Float32(1e-4):
            r = Float32(1)
    var disk = PI * r * r
    var k = 0
    var total = Float32(0)
    for i in range(n_area):
        var al = s.area_lights[unsafe_offset=i]
        total += max(al.emission.luma(), Float32(0)) * al.total_area * PI
        k += 1; cdf[unsafe_offset=k] = total
    for i in range(Int(s.sphere_count)):
        var sph = s.spheres[unsafe_offset=i]
        if sph.isAreaLight != Int8(0):
            total += max(sph.emission.luma(), Float32(0)) * Float32(4) * PI * sph.radius * sph.radius * PI
            k += 1; cdf[unsafe_offset=k] = total
    for i in range(nd):
        total += max(s.distant_lights[unsafe_offset=i].emission.luma(), Float32(0)) * disk
        k += 1; cdf[unsafe_offset=k] = total
    for i in range(ni):
        # Mean radiance over the sphere: the plain pixel mean, the map being
        # equal-area (_equal_area_sphere_to_square), times the scale.
        var il = s.infinite_lights[unsafe_offset=i]
        var mean = max(il.scale.luma(), Float32(0))
        if il.cdf_w > Int32(0) and _is_real_ptr(il.pixels_ptr):
            var npx = Int(il.cdf_w) * Int(il.cdf_h)
            var acc = Float64(0)
            for p in range(npx):
                acc += Float64(RGB(il.pixels_ptr[unsafe_offset=p*3], il.pixels_ptr[unsafe_offset=p*3+1],
                                   il.pixels_ptr[unsafe_offset=p*3+2]).luma())
            mean = Float32(acc / Float64(max(npx, 1))) * max(il.scale.luma(), Float32(0))
        total += Float32(4) * PI * disk * mean
        k += 1; cdf[unsafe_offset=k] = total
    for i in range(np_):
        total += max(s.point_lights[unsafe_offset=i].intensity.luma(), Float32(0)) * s.point_lights[unsafe_offset=i].solid_angle()
        k += 1; cdf[unsafe_offset=k] = total
    # A DEFENSIVE mixture, half uniform: p_i = 0.5/n + 0.5 P_i/sum P. Pure
    # power trusts Phi, and an environment's Phi counts all the flux through
    # the bounding disk -- on the lantern scene (a 200 m ground plane) the dim
    # night sky outweighed the lamp 1600:1, left it 0.06% of the light paths
    # and read 0.87 of pbrt at 16 spp. Mixed, no light gets less than half
    # its uniform share (at most 2x the uniform pick's variance anywhere),
    # and a light that dominates by power still gets most of the paths.
    var inv_n = Float32(1) / Float32(max(n, 1))
    var prev = Float32(0)
    for i in range(1, n + 1):
        var p_pow = (cdf[unsafe_offset=i] - prev) / total if total > Float32(0) else inv_n
        prev = cdf[unsafe_offset=i]
        cdf[unsafe_offset=i] = cdf[unsafe_offset=i - 1] + _LIGHT_PICK_UNIFORM_SHARE * inv_n + (Float32(1) - _LIGHT_PICK_UNIFORM_SHARE) * p_pow
    if n > 0:
        cdf[unsafe_offset=n] = Float32(1)
    return (cdf, n)


comptime _LIGHT_PICK_UNIFORM_SHARE = Float32(0.5)


# ── Exported API ──────────────────────────────────────────────────────────────

def resize_film(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
               res: Resolution):
    var new_w = Int32(res.width)
    var new_h = Int32(res.height)
    psc[unsafe_offset=0].film_w = new_w
    psc[unsafe_offset=0].film_h = new_h

    var frame = Float32(new_w) / Float32(new_h)
    var smin_x: Float32; var smax_x: Float32
    var smin_y: Float32; var smax_y: Float32
    if frame >= Float32(1):
        smin_x = -frame; smax_x = frame; smin_y = Float32(-1); smax_y = Float32(1)
    else:
        smin_x = Float32(-1); smax_x = Float32(1)
        smin_y = -Float32(1)/frame; smax_y = Float32(1)/frame

    var str_mat = unsafe_alloc[Float32](16)
    make_screen_to_raster(new_w, new_h, smin_x, smax_x, smin_y, smax_y, str_mat)
    var rts = unsafe_alloc[Float32](16)
    _ = matrix_invert(str_mat, rts)
    var cts = unsafe_alloc[Float32](16)
    make_perspective_matrix(psc[unsafe_offset=0].camera_fov, Float32(0.01), cts)
    var cts_inv = unsafe_alloc[Float32](16)
    _ = matrix_invert(cts, cts_inv)
    if Int(psc[unsafe_offset=0].raster_to_camera) > 1:
        psc[unsafe_offset=0].raster_to_camera.unsafe_free()
    var r2c = unsafe_alloc[Float32](16)
    matrix_multiply(cts_inv, rts, r2c)
    psc[unsafe_offset=0].raster_to_camera = r2c
    cts.unsafe_free(); str_mat.unsafe_free(); rts.unsafe_free(); cts_inv.unsafe_free()

def mojo_parse_scene(path: Pointer[UInt8, MutUntrackedOrigin],
                     verbose: Bool = False,
                     plys: Pointer[PlyPrefetch, MutUntrackedOrigin] = Pointer[PlyPrefetch, MutUntrackedOrigin].unsafe_dangling(),
                    ) -> Pointer[ParsedScene_Mojo, MutUntrackedOrigin]:
    external_call["createTextureSystem", NoneType]()
    var handle = scanner_open(path)
    if handle[unsafe_offset=0].is_at_end != Int32(0):
        print("Error: cannot open scene file:", String(unsafe_from_utf8_ptr=path.as_imm()))
        scanner_free(handle)
        return Pointer[ParsedScene_Mojo, MutUntrackedOrigin].unsafe_dangling()

    var s_ptr = unsafe_alloc[SceneParseState](1)
    s_ptr.unsafe_write(SceneParseState())
    var pi = 0
    while path[unsafe_offset=pi] != UInt8(0):
        pi += 1
    var last_slash = -1
    for ki in range(pi):
        if path[unsafe_offset=ki] == UInt8(47):
            last_slash = ki
    if last_slash >= 0:
        var dir_tmp = unsafe_alloc[UInt8](last_slash + 2)
        for ki in range(last_slash + 1):
            dir_tmp[unsafe_offset=ki] = path[unsafe_offset=ki]
        dir_tmp[unsafe_offset=last_slash + 1] = UInt8(0)
        s_ptr[unsafe_offset=0].scene_dir = String(unsafe_from_utf8_ptr=dir_tmp.as_imm())
        dir_tmp.unsafe_free()
    # Meshes preloaded by the caller (PlyPrefetch, who frees them); without one, scan and load them here.
    var own_plys = not _is_real_ptr(plys)
    var ply_ptr = plys
    if own_plys:
        ply_ptr = unsafe_alloc[PlyPrefetch](1)
        ply_ptr.unsafe_write(scan_plys(handle[unsafe_offset=0].buffer, Int(handle[unsafe_offset=0].total_bytes), s_ptr[unsafe_offset=0].scene_dir))
        load_all_plys(ply_ptr[unsafe_offset=0])
    s_ptr[unsafe_offset=0].ply_cache = ply_ptr
    parse_scene_file(handle, s_ptr)
    scanner_free(handle)

    # Decode the image textures on a few threads of their own while finalize_scene builds the BVH.
    var tex_names = List[String]()
    var tex_raws = List[Bool]()
    var n_state_tex = len(s_ptr[unsafe_offset=0].tex_files)
    for ti in range(n_state_tex):
        var is_raw = False
        for ni in range(len(s_ptr[unsafe_offset=0].named_materials)):
            if Int(s_ptr[unsafe_offset=0].named_materials[ni].normal_tex_idx) == ti:
                is_raw = True
        var dup = False
        for k in range(len(tex_names)):
            if tex_names[k] == s_ptr[unsafe_offset=0].tex_files[ti] and tex_raws[k] == is_raw:
                dup = True
        if not dup:
            tex_names.append(s_ptr[unsafe_offset=0].tex_files[ti])
            tex_raws.append(is_raw)
    _plan_ptex_budget(tex_names)
    var tex_pf = unsafe_alloc[TexPrefetch](1)
    tex_pf.unsafe_write(TexPrefetch())
    tex_pf[unsafe_offset=0].start(tex_names, tex_raws, min(6, num_performance_cores()))

    var psc = unsafe_alloc[ParsedScene_Mojo](1)
    finalize_scene(s_ptr, psc, verbose)
    tex_pf[unsafe_offset=0].join()
    psc[unsafe_offset=0].tex_prefetch = tex_pf
    if own_plys:
        ply_ptr[unsafe_offset=0].free_all()
        _ = ply_ptr.unsafe_take_pointee()
        ply_ptr.unsafe_free()
    _ = s_ptr.unsafe_take_pointee()
    s_ptr.unsafe_free()
    return psc

def mojo_parsed_free(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]):
    if Int(psc) == 0:
        return
    var n = Int(psc[unsafe_offset=0].mesh_count)
    for i in range(n):
        psc[unsafe_offset=0].mesh_pts[unsafe_offset=i].unsafe_free()
        psc[unsafe_offset=0].mesh_vis[unsafe_offset=i].unsafe_free()
        psc[unsafe_offset=0].mesh_fis[unsafe_offset=i].unsafe_free()
        if psc[unsafe_offset=0].mesh_uv_n_verts[unsafe_offset=i] > Int32(0):
            psc[unsafe_offset=0].meshes[unsafe_offset=i].uvs.unsafe_free()
        if psc[unsafe_offset=0].mesh_nrm_n_verts[unsafe_offset=i] > Int32(0):
            psc[unsafe_offset=0].meshes[unsafe_offset=i].normals.unsafe_free()
    if psc[unsafe_offset=0].mesh_count > 0:
        psc[unsafe_offset=0].mesh_pts.unsafe_free()
        psc[unsafe_offset=0].mesh_vis.unsafe_free()
        psc[unsafe_offset=0].mesh_fis.unsafe_free()
        psc[unsafe_offset=0].mesh_n_verts.unsafe_free()
        psc[unsafe_offset=0].mesh_n_tris.unsafe_free()
        psc[unsafe_offset=0].mesh_uv_n_verts.unsafe_free()
        psc[unsafe_offset=0].mesh_nrm_n_verts.unsafe_free()
        psc[unsafe_offset=0].meshes.unsafe_free()
    if psc[unsafe_offset=0].material_count > 0:
        psc[unsafe_offset=0].materials.unsafe_free()
    if psc[unsafe_offset=0].area_light_count > 0:
        psc[unsafe_offset=0].area_lights.unsafe_free()
    if psc[unsafe_offset=0].bvh_node_count > 0:
        psc[unsafe_offset=0].bvh_nodes.unsafe_free()
    if psc[unsafe_offset=0].prim_count > 0:
        psc[unsafe_offset=0].prim_ids.unsafe_free()
    # Without instances the CPU TLAS shares the GPU one's arrays (freed above).
    if psc[unsafe_offset=0].bvh_node_count_cpu > 0 and Int(psc[unsafe_offset=0].bvh_nodes_cpu) != Int(psc[unsafe_offset=0].bvh_nodes):
        psc[unsafe_offset=0].bvh_nodes_cpu.unsafe_free()
    if psc[unsafe_offset=0].prim_count_cpu > 0 and Int(psc[unsafe_offset=0].prim_ids_cpu) != Int(psc[unsafe_offset=0].prim_ids):
        psc[unsafe_offset=0].prim_ids_cpu.unsafe_free()
    free_bvh4(psc[unsafe_offset=0].bvh4)
    if Int(psc[unsafe_offset=0].raster_to_camera) > 4:
        psc[unsafe_offset=0].raster_to_camera.unsafe_free()
    if Int(psc[unsafe_offset=0].camera_to_world) > 4:
        psc[unsafe_offset=0].camera_to_world.unsafe_free()
    if Int(psc[unsafe_offset=0].film_filename) > 1:
        psc[unsafe_offset=0].film_filename.unsafe_free()
    if _is_real_ptr(psc[unsafe_offset=0].tex_prefetch):
        psc[unsafe_offset=0].tex_prefetch[unsafe_offset=0].free_rest()
        _ = psc[unsafe_offset=0].tex_prefetch.unsafe_take_pointee()
        psc[unsafe_offset=0].tex_prefetch.unsafe_free()
    if psc[unsafe_offset=0].tex_count > 0:
        var nt = Int(psc[unsafe_offset=0].tex_count)
        for ti in range(nt):
            psc[unsafe_offset=0].tex_filenames[unsafe_offset=ti].unsafe_free()
        for ti in range(nt):
            if psc[unsafe_offset=0].nmaps[unsafe_offset=ti].res > Int32(0):
                psc[unsafe_offset=0].nmaps[unsafe_offset=ti].slopes.unsafe_free()
        psc[unsafe_offset=0].nmaps.unsafe_free()
        psc[unsafe_offset=0].tex_filenames.unsafe_free()
        psc[unsafe_offset=0].tex_map.unsafe_free()
        if _is_real_ptr(psc[unsafe_offset=0].host_textures):
            psc[unsafe_offset=0].host_textures.unsafe_free()
            psc[unsafe_offset=0].host_tex_pixels.free_pixels()
            psc[unsafe_offset=0].host_tex_pixels.free_tables()
    if psc[unsafe_offset=0].distant_count > 0:
        psc[unsafe_offset=0].distant_lights.unsafe_free()
    if psc[unsafe_offset=0].point_count > 0:
        psc[unsafe_offset=0].point_lights.unsafe_free()
    if psc[unsafe_offset=0].infinite_count > 0:
        var ni = Int(psc[unsafe_offset=0].infinite_count)
        for ii in range(ni):
            var il = psc[unsafe_offset=0].infinite_lights[unsafe_offset=ii]
            if _is_real_ptr(il.cdf_ptr):
                il.cdf_ptr.unsafe_free()
            if _is_real_ptr(il.pixels_ptr):
                _ = external_call["free_texture_rgb", Int32,
                    Pointer[Float32, MutUntrackedOrigin]](il.pixels_ptr)
            il.world_to_light.unsafe_free()
        psc[unsafe_offset=0].infinite_lights.unsafe_free()
    if psc[unsafe_offset=0].sphere_count > 0:
        psc[unsafe_offset=0].spheres.unsafe_free()
    if psc[unsafe_offset=0].curve_count > 0:
        psc[unsafe_offset=0].curves.unsafe_free()
    if psc[unsafe_offset=0].measured_count > 0:
        # Per-pointer sentinel-address guards (matches light_sampler.cdf's
        # convention above): a MeasuredBRDF for a file that FAILED to load
        # has every pointer field set via unsafe_dangling() (see
        # measured_bsdf.mojo's _fail()), which must never be passed to
        # .unsafe_free() directly.
        for mi in range(Int(psc[unsafe_offset=0].measured_count)):
            var mb = psc[unsafe_offset=0].measured_brdfs[unsafe_offset=mi]
            if _is_real_ptr(mb.theta_i): mb.theta_i.unsafe_free()
            if _is_real_ptr(mb.phi_i): mb.phi_i.unsafe_free()
            if _is_real_ptr(mb.wavelengths): mb.wavelengths.unsafe_free()
            if _is_real_ptr(mb.ndf_data): mb.ndf_data.unsafe_free()
            if _is_real_ptr(mb.sigma_data): mb.sigma_data.unsafe_free()
            if _is_real_ptr(mb.vndf_data): mb.vndf_data.unsafe_free()
            if _is_real_ptr(mb.vndf_marg): mb.vndf_marg.unsafe_free()
            if _is_real_ptr(mb.vndf_cond): mb.vndf_cond.unsafe_free()
            if _is_real_ptr(mb.lum_data): mb.lum_data.unsafe_free()
            if _is_real_ptr(mb.lum_marg): mb.lum_marg.unsafe_free()
            if _is_real_ptr(mb.lum_cond): mb.lum_cond.unsafe_free()
            if _is_real_ptr(mb.spectra_data): mb.spectra_data.unsafe_free()
        psc[unsafe_offset=0].measured_brdfs.unsafe_free()
    if psc[unsafe_offset=0].grid_count > 0:
        for gi in range(Int(psc[unsafe_offset=0].grid_count)):
            psc[unsafe_offset=0].grids[unsafe_offset=gi].density.unsafe_free()
        psc[unsafe_offset=0].grids.unsafe_free()
    if psc[unsafe_offset=0].nvdb_grid_count > 0:
        for gi in range(Int(psc[unsafe_offset=0].nvdb_grid_count)):
            if Int(psc[unsafe_offset=0].nvdb_grids[unsafe_offset=gi].blob) > 4:
                psc[unsafe_offset=0].nvdb_grids[unsafe_offset=gi].blob.unsafe_free()
        psc[unsafe_offset=0].nvdb_grids.unsafe_free()
    if Int(psc[unsafe_offset=0].light_sampler.cdf) > 4:
        psc[unsafe_offset=0].light_sampler.cdf.unsafe_free()
    if Int(psc[unsafe_offset=0].light_pick_cdf) > 4:
        psc[unsafe_offset=0].light_pick_cdf.unsafe_free()
    # blas_nodes_arr/blas_primids_arr/instances are always real allocations
    # (min size 1, see finalize_scene) regardless of blas_count/instance_count.
    # The instances' BVH and the templates' curve BVHs follow the templates' in these arrays.
    for bi in range(Int(psc[unsafe_offset=0].blas_total)):
        psc[unsafe_offset=0].blas_nodes_arr[unsafe_offset=bi].unsafe_free()
        psc[unsafe_offset=0].blas_primids_arr[unsafe_offset=bi].unsafe_free()
    psc[unsafe_offset=0].blas_nodes_arr.unsafe_free()
    psc[unsafe_offset=0].blas_primids_arr.unsafe_free()
    psc[unsafe_offset=0].blas_node_counts.unsafe_free()
    psc[unsafe_offset=0].blas_primid_counts.unsafe_free()
    psc[unsafe_offset=0].instances.unsafe_free()
    psc[unsafe_offset=0].instance_motion.unsafe_free()
    psc[unsafe_offset=0].moving_instances.unsafe_free()
    psc[unsafe_offset=0].sphere_motion.unsafe_free()
    psc[unsafe_offset=0].point_motion.unsafe_free()
    psc[unsafe_offset=0].distant_motion.unsafe_free()
    psc[unsafe_offset=0].motions.unsafe_free()
    psc[unsafe_offset=0].template_mesh_start.unsafe_free()
    psc[unsafe_offset=0].template_mesh_end.unsafe_free()
    psc.unsafe_free()

def mojo_apply_overrides(
    psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
    spp_override: Int32,
    w_override: Int32,
    h_override: Int32,
    seed_override: Int64 = Int64(-1),
):
    # The RNG seed is taken from the clock (see finalize_scene), so two runs
    # of the same build never produce the same image. That is the right
    # default for interactive/progressive rendering, but it makes A/B
    # measurement impossible: on a scene with a heavy-tailed estimator -- an
    # SMS caustic, say -- the whole-image mean swings by ~20% run to run, so
    # any comparison of two builds is measuring noise unless the seed is
    # pinned. `--seed` pins it.
    if seed_override >= Int64(0):
        # Hashed (splitmix64), not used raw. Every consumer builds its PCG
        # state by XOR-ing this seed with small counters, all on shared
        # streams, so a small raw seed made the RNGs structurally related:
        # seeded VCM runs were not distributed like unseeded ones (exact
        # flat-mirror glint: 20.2 seeded vs 22.6 unseeded vs 22.15 exact).
        var z = UInt64(seed_override) + UInt64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        psc[unsafe_offset=0].rng_seed = z ^ (z >> 31)
    if spp_override > Int32(0):
        var spp = spp_override
        var log2_spp = Int32(0)
        var tmp = spp
        while tmp > Int32(1):
            tmp >>= 1
            log2_spp += 1
        var log4_spp = (log2_spp + Int32(1)) / Int32(2)
        var dim = max(psc[unsafe_offset=0].film_w, psc[unsafe_offset=0].film_h)
        var log2_dim = Int32(0)
        var tmp_dim = dim
        while tmp_dim > Int32(1):
            tmp_dim >>= 1
            log2_dim += 1
        psc[unsafe_offset=0].samples_per_pixel = spp
        psc[unsafe_offset=0].log2_spp          = log2_spp
        psc[unsafe_offset=0].n_base4_digits    = log2_dim + log4_spp

    if w_override > Int32(0) and h_override > Int32(0):
        psc[unsafe_offset=0].film_w = w_override
        psc[unsafe_offset=0].film_h = h_override
        var cts = unsafe_alloc[Float32](16)
        make_perspective_matrix(psc[unsafe_offset=0].camera_fov, Float32(0.01), cts)
        var frame = Float32(w_override) / Float32(h_override)
        var smin_x: Float32; var smax_x: Float32
        var smin_y: Float32; var smax_y: Float32
        if frame >= Float32(1):
            smin_x = -frame; smax_x = frame; smin_y = Float32(-1); smax_y = Float32(1)
        else:
            smin_x = Float32(-1); smax_x = Float32(1)
            smin_y = -Float32(1)/frame; smax_y = Float32(1)/frame
        var str_mat = unsafe_alloc[Float32](16)
        make_screen_to_raster(w_override, h_override,
                              smin_x, smax_x, smin_y, smax_y, str_mat)
        var rts = unsafe_alloc[Float32](16)
        _ = matrix_invert(str_mat, rts)
        var cts_inv = unsafe_alloc[Float32](16)
        _ = matrix_invert(cts, cts_inv)
        matrix_multiply(cts_inv, rts, psc[unsafe_offset=0].raster_to_camera)
        cts.unsafe_free(); str_mat.unsafe_free(); rts.unsafe_free(); cts_inv.unsafe_free()

        var log2_spp = psc[unsafe_offset=0].log2_spp
        var log4_spp = (log2_spp + Int32(1)) / Int32(2)
        var dim = max(w_override, h_override)
        var log2_dim = Int32(0)
        var tmp_dim = dim
        while tmp_dim > Int32(1):
            tmp_dim >>= 1
            log2_dim += 1
        psc[unsafe_offset=0].n_base4_digits = log2_dim + log4_spp

def mojo_parsed_scene_descriptor(
    psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
    spectral: SpectralHandle,
    host_textures: Bool = False,
) -> Pointer[SceneView, MutUntrackedOrigin]:
    var sd = unsafe_alloc[SceneView](1)
    if host_textures and not psc[unsafe_offset=0].bvh4.is_real():
        psc[unsafe_offset=0].bvh4 = build_bvh4(psc[unsafe_offset=0].bvh_nodes_cpu, Int(psc[unsafe_offset=0].bvh_node_count_cpu),
                                               psc[unsafe_offset=0].prim_ids_cpu, Int(psc[unsafe_offset=0].prim_count_cpu),
                                               psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].materials)[0]
    sd[unsafe_offset=0].bvh2Nodes        = psc[unsafe_offset=0].bvh_nodes_cpu
    sd[unsafe_offset=0].bvh4             = psc[unsafe_offset=0].bvh4
    sd[unsafe_offset=0].primIds          = psc[unsafe_offset=0].prim_ids_cpu
    sd[unsafe_offset=0].meshes           = psc[unsafe_offset=0].meshes
    sd[unsafe_offset=0].meshCount        = Int64(psc[unsafe_offset=0].mesh_count)
    sd[unsafe_offset=0].materials        = psc[unsafe_offset=0].materials
    sd[unsafe_offset=0].materialCount    = Int64(psc[unsafe_offset=0].material_count)
    sd[unsafe_offset=0].areaLights       = psc[unsafe_offset=0].area_lights
    sd[unsafe_offset=0].areaLightCount   = Int64(psc[unsafe_offset=0].area_light_count)
    sd[unsafe_offset=0].textures         = psc[unsafe_offset=0].tex_filenames
    sd[unsafe_offset=0].textureCount     = Int64(psc[unsafe_offset=0].tex_count)
    sd[unsafe_offset=0].normalSlopeMaps  = psc[unsafe_offset=0].nmaps
    sd[unsafe_offset=0].vcmKeepCounts    = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].vcmKeepInvCell   = Float32(0)
    sd[unsafe_offset=0].vcmKeepScale     = Float32(1)
    sd[unsafe_offset=0].vcmMaxDepth      = psc[unsafe_offset=0].max_depth
    sd[unsafe_offset=0].vcmCamX = Float32(0); sd[unsafe_offset=0].vcmCamY = Float32(0); sd[unsafe_offset=0].vcmCamZ = Float32(0)
    sd[unsafe_offset=0].vcmFootprint     = Float32(0)   # CPU VCM: one global radius
    sd[unsafe_offset=0].vcmMergeR        = Float32(0)
    sd[unsafe_offset=0].camFp            = camera_footprint(psc[unsafe_offset=0].camera(), psc[unsafe_offset=0].resolution(),
        Int(psc[unsafe_offset=0].samples_per_pixel))
    sd[unsafe_offset=0].distantLights    = psc[unsafe_offset=0].distant_lights
    sd[unsafe_offset=0].distantLightCount = Int64(psc[unsafe_offset=0].distant_count)
    sd[unsafe_offset=0].pointLights      = psc[unsafe_offset=0].point_lights
    sd[unsafe_offset=0].pointLightCount  = Int64(psc[unsafe_offset=0].point_count)
    sd[unsafe_offset=0].infiniteLights   = psc[unsafe_offset=0].infinite_lights
    sd[unsafe_offset=0].infiniteLightCount = Int64(psc[unsafe_offset=0].infinite_count)
    sd[unsafe_offset=0].spheres          = psc[unsafe_offset=0].spheres
    sd[unsafe_offset=0].sphereCount      = Int64(psc[unsafe_offset=0].sphere_count)
    sd[unsafe_offset=0].curves           = psc[unsafe_offset=0].curves
    sd[unsafe_offset=0].curveCount       = Int64(psc[unsafe_offset=0].curve_count)
    sd[unsafe_offset=0].mediums          = psc[unsafe_offset=0].mediums
    sd[unsafe_offset=0].mediumCount      = Int64(psc[unsafe_offset=0].medium_count)
    sd[unsafe_offset=0].mediumInterfaces = psc[unsafe_offset=0].medium_ifaces
    sd[unsafe_offset=0].mediumIfaceCount = Int64(psc[unsafe_offset=0].medium_iface_count)
    sd[unsafe_offset=0].grids            = psc[unsafe_offset=0].grids
    sd[unsafe_offset=0].gridCount        = Int64(psc[unsafe_offset=0].grid_count)
    sd[unsafe_offset=0].nvdbGrids        = psc[unsafe_offset=0].nvdb_grids
    sd[unsafe_offset=0].nvdbGridCount    = Int64(psc[unsafe_offset=0].nvdb_grid_count)
    sd[unsafe_offset=0].lightSampler    = psc[unsafe_offset=0].light_sampler
    var n_sph_l = 0
    for i in range(Int(psc[unsafe_offset=0].sphere_count)):
        if psc[unsafe_offset=0].spheres[unsafe_offset=i].isAreaLight != Int8(0):
            n_sph_l += 1
    sd[unsafe_offset=0].sphereLightCount = Int64(n_sph_l)
    sd[unsafe_offset=0].lightPickCdf    = psc[unsafe_offset=0].light_pick_cdf
    sd[unsafe_offset=0].vcmStatIn       = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].vcmStatOut      = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].vcmLambda       = Float32(0)
    sd[unsafe_offset=0].vcmShrink       = Float32(1)
    sd[unsafe_offset=0].vcmBucketCap    = Int32(0)
    var any_glass = False
    for mi in range(Int(psc[unsafe_offset=0].material_count)):
        if psc[unsafe_offset=0].materials[unsafe_offset=mi].is_specular_glass():
            any_glass = True
    sd[unsafe_offset=0].hasGlass        = Int32(3) if any_glass else Int32(0)   # bit 0: MNEE, bit 1: glossy SMS
    sd[unsafe_offset=0].dbg             = DebugSwitches.from_env()
    sd[unsafe_offset=0].lens            = psc[unsafe_offset=0].camera_lens()
    sd[unsafe_offset=0].filterGlossy    = Float32(0)
    sd[unsafe_offset=0].clamp           = SIMD[DType.float32, 2](0)
    sd[unsafe_offset=0].cycles          = SIMD[DType.int32, 4](0)
    sd[unsafe_offset=0].walkNodesArr    = Pointer[Pointer[BVH2Node, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].walkPrimsArr    = Pointer[Pointer[PrimId, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].walkBvhOfMesh   = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].blasNodesArr    = psc[unsafe_offset=0].blas_nodes_arr
    sd[unsafe_offset=0].blasPrimIdsArr  = psc[unsafe_offset=0].blas_primids_arr
    sd[unsafe_offset=0].blasCount       = Int64(psc[unsafe_offset=0].blas_count)
    sd[unsafe_offset=0].instances       = psc[unsafe_offset=0].instances
    sd[unsafe_offset=0].instanceCount   = Int64(psc[unsafe_offset=0].instance_count)
    sd[unsafe_offset=0].motion          = psc[unsafe_offset=0].motion_table()
    sd[unsafe_offset=0].measuredBrdfs      = psc[unsafe_offset=0].measured_brdfs
    sd[unsafe_offset=0].measuredBrdfCount  = Int64(psc[unsafe_offset=0].measured_count)
    sd[unsafe_offset=0].spectral        = spectral
    # host_textures=True (CPU renders): decode the image textures once into
    # the same in-memory table the GPU samples, so shading never calls OIIO
    # per lookup. Otherwise dangling/0 and _tex_lookup[False] falls back to
    # OIIO by filename (sd.textures above).
    sd[unsafe_offset=0].gpuTextures      = Pointer[GpuTexture, MutUntrackedOrigin].unsafe_dangling()
    sd[unsafe_offset=0].gpuTextureCount  = Int64(0)
    var n_tex = Int(psc[unsafe_offset=0].tex_count)
    if host_textures and n_tex > 0:
        if not _is_real_ptr(psc[unsafe_offset=0].host_textures):
            var decoded = decode_host_textures(psc[unsafe_offset=0].tex_filenames, n_tex,
                                               psc[unsafe_offset=0].materials, Int(psc[unsafe_offset=0].material_count),
                                               psc[unsafe_offset=0].tex_prefetch)
            psc[unsafe_offset=0].host_tex_pixels = decoded
            psc[unsafe_offset=0].host_textures = host_texture_table(decoded, psc[unsafe_offset=0].tex_map)
        sd[unsafe_offset=0].gpuTextures      = psc[unsafe_offset=0].host_textures
        sd[unsafe_offset=0].gpuTextureCount  = Int64(n_tex)
    return sd
