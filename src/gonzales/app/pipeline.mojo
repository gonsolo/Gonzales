from gonzales.core.os_thread import OsThread, ThreadArg
from std.os import setenv
from std.memory.alloc import unsafe_alloc
from std.memory import OwnedPointer, unsafe_memcpy
from std.collections import List, Array
from std.math import sqrt, ceil, pow
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from gonzales.scene.appearance.footprint import camera_footprint
from gonzales.scene.description.pbrt_parser import ParsedScene_Mojo, mojo_parsed_free, mojo_parsed_scene_descriptor, resize_film, mojo_apply_overrides
from gonzales.scene.description.scene_loader import mojo_parse_scene_any
from gonzales.cpu.pt import render_all_tiles
from gonzales.integrators.film import normalize_film, apply_film_sensor
from gonzales.core.progress import Progress, fmt_time
from gonzales.integrators.outputs import write_partial_image, write_render_outputs
from std.time import perf_counter_ns
from std.sys import has_accelerator
from gonzales.app.kernel_list import compile_kernels
from gonzales.core.geometry import RGB, Point3f, Vec3f, Bounds3f, _is_real_ptr
from gonzales.transport.render_state import TileResult, FilmDims
from gonzales.scene.shapes.primitives import PrimId, TriangleMesh, Instance, mesh_vi, mesh_pos
from gonzales.scene.shapes.motion import MotionTable
from gonzales.core.geometry import Ray
from gonzales.scene.shapes.curves import CurveBvh, curve_at, curve_piece_bounds
from gonzales.scene.shapes.patches import patch_bounds
from gonzales.integrators.postprocess import denoise, write_image, write_image_cropped
from gonzales.core.transform import Mat4, matrix_invert
from gonzales.core.sampling import TileSamplerParams, ThinLens, camera_ray_from_film_xy
from gonzales.core.rng import mix_bits_u64
from gonzales.scene.accel.bvh import SceneView, render_aux_buffers, _scene_bounding_sphere
from gonzales.cpu.sppm import sppm_render
from gonzales.gpu.sppm.driver import sppm_render_gpu
from gonzales.gpu.checkpoint import Checkpoint, CheckpointConfig, checkpoint_adopt_seed
from gonzales.cpu.vcm import vcm_render
from gonzales.gpu.vcm.driver import vcm_render_gpu, VcmGpu
from gonzales.gpu.vcm.rt import VcmRt
from gonzales.paths.vcm.vertex import _BDPT_MAX_VERTS
from gonzales.transport.guide import GuideGrid, GuidedRenderer, null_guide, train_guided
from gonzales.gpu.pt.guide import gpu_guide_begin, gpu_guide_end
from gonzales.transport.restir_di import DIReservoir, di_reservoir_init, ReservoirIO, reservoir_io_null
from gonzales.transport.restir_gi import GIReservoir, gi_reservoir_init, GIReservoirIO, gi_reservoir_io_null
from gonzales.integrators.pt.restir_sms import SMSReservoir, sms_reservoir_init, SMSReservoirIO, sms_reservoir_io_null
from gonzales.integrators.pt.restir_vol import VolReservoir, vol_reservoir_init, vol_reservoir_io_null
from gonzales.gpu.pt.driver import gpu_render_sample, gpu_render_wavefront, gpu_adaptive_update, gpu_download_albedo, gpu_clear_film, gpu_clear_restir, gpu_clear_restir_vol
from gonzales.scene.accel.dev_buf import dev_buf
from gonzales.gpu.scene import _gpu_free_log, gpu_tiles_size_pool, gpu_ptex_loading, gpu_ptex_ready, gpu_ptex_denied, GpuSceneHandle, XertPieces, heat_fill, mesh_host_bytes, xert_heat, xert_mesh_blas, WAVEFRONT_BATCH, gpu_available, gpu_upload_scene, gpu_alloc_pixel_buffers, gpu_free_scene, gpu_ptex_begin, gpu_ptex_finish, gpu_ptex_withhold, gpu_ptex_withheld, gpu_ptex_redo_upload, gpu_ptex_stream_start, gpu_ptex_poll, gpu_ptex_stream_finish, gpu_ptex_make_room, gpu_set_curve_bvh_dev, typed_ptr
from gonzales.gpu.denoise import gpu_atrous_denoise
from gonzales.gpu.pt.wavefront import gpu_gen_aux_buffers
from gonzales.app.viewer import CameraState, viewer_create, viewer_update_framebuffer, viewer_should_close, viewer_poll_events, viewer_get_camera_state, viewer_set_camera_state, viewer_destroy, viewer_denoise_enabled, viewer_monitor_size, build_camera_to_world
from gonzales.core.spectrum import SpectralHandle, null_spectral_handle
from gonzales.scene.accel.vulkanrt import vulkanrt_build_scene, vulkanrt_destroy_scene
from gonzales.scene.accel.curve_bvh import CurveBvhDev, gpu_build_curve_bvh, _leaf_range
from gonzales.scene.accel.optixcurves import gpu_build_optix_curves, oxc_active, oxc_bytes, oxc_destroy, oxc_set_active
from gonzales.scene.accel.rt_build import rt_build_blas, rt_build_tlas, rt_patch_ids, RtTlas, _fbits
from gonzales.scene.accel.xert import xert_alignment, xert_instance_bytes, xert_build_blas_geoms, xert_build_tlas, xert_proc_table, xert_set_subdiv, xert_free, xert_heat_path, xert_heat_save, xert_stats_print, xert_sd_header, XERT_SD_HEADER, xert_set_procs, xert_set_heat, xert_set_pieces, xert_set_scene
from gonzales.scene.description.rt_cache import rt_cache_load, rt_cache_save, RtCacheTlas
from gonzales.scene.description.scene_cache import scene_cache_variant
from max.algorithm import parallelize
from gonzales.scene.shapes.displaced_patches import sub_box, sub_relief_px, sub_square_corners, LEVELS
from std.sys import exit
from std.atomic import Atomic
from std.sys.info import num_performance_cores
from gonzales.scene.accel.rtcore import rtcore_set_gid_compact, rtcore_create_own_scene, rtcore_create_own, rtcore_set_shadow, rtcore_set_alpha, rtcore_create_scene, rtcore_set_domains, rtcore_set_instance_decode, rtcore_instance_records, RtCoreHandle, rtcore_create, rtcore_set_meshes, rtcore_set_active, rtcore_active, rtcore_destroy
from gonzales.core.env import env_str, env_on, env_int
from gonzales.scene.appearance.tile_cache import TILE_WITHHOLD_ALL, TILE_WITHHOLD_LOADING, TILE_WITHHOLD_LOADING2, TILE_WITHHOLD_CAMERA
from std.os.path import exists, getsize
from std.ffi import external_call
from gonzales.integrators.outputs import _cstr
from gonzales.scene.accel.vulkaninterop import (
    VulkanInteropRtSceneHandle, vulkaninterop_rt_create_scene,
    vulkaninterop_rt_get_rays_ptr, vulkaninterop_rt_get_results_ptr,
    vulkaninterop_rt_destroy_scene, vulkaninterop_rt_debug_read_as,
    vulkaninterop_rt_set_merge_ordinary, vulkaninterop_rt_chunk_info,
)
from gonzales.scene.shapes.primitives import PrimKind

# Fraction of the scene's bounding-sphere radius used as SPPM's initial gather
# radius when nothing explicit is given. Calibrated on classroom, whose black
# fraction falls 79.3% -> 43.4% -> 2.7% -> 0.0% as the radius goes
# 0.05 -> 0.3 -> 1.0 -> 3.0, i.e. it wants ~1-3 units where the old fixed
# default handed it 0.05. Too small loses all indirect light (black pixels);
# too large over-blurs and slows the gather, so this deliberately sits at the
# low end of the working range and SPPM's own per-pass radius reduction takes
# it down from there.
comptime SPPM_DEFAULT_RADIUS_FRACTION = Float32(0.012)

# Resolve effective SPPM radius/photons-per-pass: an explicit CLI flag
# (sentinel -1 = not passed) wins; otherwise fall back to what the scene's
# own `Integrator "sppm"` directive specifies; otherwise a default derived
# from the SCENE'S OWN SIZE (photons: film_w*film_h, matching pbrt-v4's SPPM
# default of one photon per pixel when photonsperiteration is unspecified).
#
# The radius default used to be a hard-coded 0.05 WORLD UNITS, which is a
# quantity with a scale but no reference -- fine in a unit-sized test scene
# and hopeless in a room. A gather radius far below the photon spacing finds
# nothing, so the visible point contributes nothing and the pixel comes out
# EXACTLY BLACK; since direct light still lands, what is lost is precisely the
# dim, indirect-only regions. That is what it looked like across the corpus:
# 14 scenes blacker than the reference, worst in the big ones -- classroom
# 64% black, sanmiguel 51%, spaceship 44% -- and measured on classroom the
# black fraction runs 79.3% at r=0.05, 43.4% at 0.3, 2.7% at 1.0 and 0.0% at
# 3.0. (pbrt-v4's own default is a fixed 1.0, which has the same flaw and
# merely picks a luckier constant for metre-scale scenes.)
#
# Scaling by the scene's bounding sphere makes the default mean the same thing
# at every scale. An explicit CLI or scene-file radius still wins outright.

@always_inline
def _resolve_sppm_params(
    psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
    ref sd: SceneView,
    sppm_photons_cli: Int32,
    sppm_radius_cli: Float32,
) -> Tuple[Int32, Float32]:
    var radius = sppm_radius_cli
    if radius <= Float32(0):
        if psc[unsafe_offset=0].sppm_radius > Float32(0):
            radius = psc[unsafe_offset=0].sppm_radius
        else:
            var (_, scene_radius) = _scene_bounding_sphere(sd)
            radius = scene_radius * SPPM_DEFAULT_RADIUS_FRACTION
    var photons = sppm_photons_cli
    if photons <= Int32(0):
        if psc[unsafe_offset=0].sppm_photons_per_iter > Int32(0):
            photons = psc[unsafe_offset=0].sppm_photons_per_iter
        else:
            # pbrt uses one photon per pixel; on small images that leaves chromatic blotches
            photons = psc[unsafe_offset=0].film_w * psc[unsafe_offset=0].film_h
            if Int(sd.mediumCount) == 0:   # media (SSS especially) need many photon slots per path
                photons = max(photons, Int32(2_000_000))
    return (photons, radius)

# Resolve the VCM merge side's light-path budget for the current pass
# (task #152's fix): an explicit `--vcm-photons` CLI value (sentinel <=0 =
# not passed) wins if it's at least n_pix; otherwise falls back to n_pix,
# today's default (one light path per pixel, deterministically paired with
# that pixel's own camera subpath for CONNECTION -- see bdpt_*.mojo's VCM
# module comment). A value below n_pix would starve the per-pixel
# connect pairing of a light path to pair with, so it's clamped up, not
# silently accepted -- unlike SPPM's photon count, which has no such
# lower bound because SPPM has no per-pixel light-path pairing at all.
def _resolve_vcm_photons(vcm_photons_cli: Int32, n_pix: Int) -> Int:
    if vcm_photons_cli > Int32(0):
        if Int(vcm_photons_cli) < n_pix:
            # Said out loud: a silently raised count made a light-path sweep
            # below n_pix look like "the light pass costs nothing".
            print("Warning: --vcm-photons " + String(vcm_photons_cli) + " is below one light path per pixel; using "
                  + String(n_pix) + " (connections pair every pixel with its own light path)")
        return max(Int(vcm_photons_cli), n_pix)
    return n_pix

def _resolve_vcm_spp(vcm_spp_cli: Int32, scene_spp: Int32) -> Int:
    """--vcm-spp not passed on CLI (sentinel -1) falls back to the scene's
    own Sampler "pixelsamples" (psc[0].samples_per_pixel) -- same pattern
    _resolve_vcm_photons/_resolve_sppm_params already use for their own
    CLI-vs-scene-default fallbacks."""
    if vcm_spp_cli > Int32(0):
        return Int(vcm_spp_cli)
    return Int(scene_spp)

# Generate Sobol matrices from the Joe-Kuo data file.
# Returns a heap-allocated pointer to 21201*52 UInt32 values, or null on error.
def _generate_sobol_matrices(path: String) -> Optional[Pointer[UInt32, MutUntrackedOrigin]]:
    var file_buf: Pointer[UInt8, MutUntrackedOrigin]
    var file_size: Int
    try:
        var bytes = open(path, "r").read_bytes()
        file_size = len(bytes)
        file_buf = unsafe_alloc[UInt8](file_size + 1)
        unsafe_memcpy(dest=file_buf, src=bytes.unsafe_ptr(), count=file_size)
        file_buf[unsafe_offset=file_size] = UInt8(0)
    except:
        print("Error: cannot open Sobol data file: " + path)
        return None

    # Allocate matrices: 21201 dimensions × 52 bits
    comptime N_DIMS = 21201
    comptime N_BITS = 52
    var matrices = unsafe_alloc[UInt32](N_DIMS * N_BITS)
    # Zero-initialize
    for i in range(N_DIMS * N_BITS):
        matrices[unsafe_offset=i] = UInt32(0)

    # Dimension 0: all ones (standard Sobol)
    for j in range(N_BITS):
        matrices[unsafe_offset=j] = UInt32(1) << UInt32(31 - j)

    # Parse remaining dimensions from file
    var pos = 0
    var flen = Int(file_size)
    var dim = 1

    # Helper: skip whitespace (spaces and tabs, but not newlines)
    # Read one line at a time and parse
    while pos < flen and dim < N_DIMS:
        # Skip leading whitespace including newlines
        while pos < flen and (file_buf[unsafe_offset=pos] == UInt8(32) or file_buf[unsafe_offset=pos] == UInt8(9) or file_buf[unsafe_offset=pos] == UInt8(10) or file_buf[unsafe_offset=pos] == UInt8(13)):
            pos += 1
        if pos >= flen:
            break
        # Skip comment lines starting with '#'
        if file_buf[unsafe_offset=pos] == UInt8(35):  # '#'
            while pos < flen and file_buf[unsafe_offset=pos] != UInt8(10):
                pos += 1
            continue

        # The new-joe-kuo file opens with a COLUMN-NAME HEADER line
        # ("d s a m_i"). It isn't a '#' comment, so it used to fall through
        # to the number parser below, which read s=0/a=0 from the letters,
        # wrote no direction numbers, ran the recurrence over zeros -- and
        # then still did `dim += 1`. That silently consumed dimension 1 and
        # left its whole 52-entry matrix zero, so sobol_sample(.., 1, ..)
        # returned exactly 0.0 for EVERY sample: the y pixel-filter offset
        # was pinned at -yradius, shifting every path-traced image down by
        # the filter's y radius (5px on cornell-box) with zero vertical
        # antialiasing, and shifting every higher dimension by one as well.
        # Skip any line that doesn't start with a digit, WITHOUT consuming
        # a dimension.
        if not (file_buf[unsafe_offset=pos] >= UInt8(48) and file_buf[unsafe_offset=pos] <= UInt8(57)):
            while pos < flen and file_buf[unsafe_offset=pos] != UInt8(10):
                pos += 1
            continue

        # Each data line is "d s a m1 m2 ... ms" -- FOUR leading columns, not
        # three. The `d` (dimension) column was previously not read at all,
        # so every field landed one column to the left: d was taken as s, s
        # as a, and a as the first m value. Read d explicitly and index by
        # it (file d=2 is 0-indexed dimension 1, matching dimension 0's
        # hardcoded identity matrix above).
        var d_col = Int32(0)
        while pos < flen and file_buf[unsafe_offset=pos] >= UInt8(48) and file_buf[unsafe_offset=pos] <= UInt8(57):
            d_col = d_col * Int32(10) + Int32(file_buf[unsafe_offset=pos]) - Int32(48)
            pos += 1
        while pos < flen and (file_buf[unsafe_offset=pos] == UInt8(32) or file_buf[unsafe_offset=pos] == UInt8(9)):
            pos += 1

        # s = number of direction numbers
        var s = Int32(0)
        while pos < flen and file_buf[unsafe_offset=pos] >= UInt8(48) and file_buf[unsafe_offset=pos] <= UInt8(57):
            s = s * Int32(10) + Int32(file_buf[unsafe_offset=pos]) - Int32(48)
            pos += 1
        # skip whitespace
        while pos < flen and (file_buf[unsafe_offset=pos] == UInt8(32) or file_buf[unsafe_offset=pos] == UInt8(9)):
            pos += 1

        # a = polynomial
        var a = UInt32(0)
        while pos < flen and file_buf[unsafe_offset=pos] >= UInt8(48) and file_buf[unsafe_offset=pos] <= UInt8(57):
            a = a * UInt32(10) + UInt32(file_buf[unsafe_offset=pos]) - UInt32(48)
            pos += 1
        # skip whitespace
        while pos < flen and (file_buf[unsafe_offset=pos] == UInt8(32) or file_buf[unsafe_offset=pos] == UInt8(9)):
            pos += 1

        # m values
        var m = Array[UInt32, 52](fill=UInt32(0))
        var num_m = Int(s)
        if num_m > N_BITS:
            num_m = N_BITS
        for i in range(num_m):
            var v = UInt32(0)
            while pos < flen and file_buf[unsafe_offset=pos] >= UInt8(48) and file_buf[unsafe_offset=pos] <= UInt8(57):
                v = v * UInt32(10) + UInt32(file_buf[unsafe_offset=pos]) - UInt32(48)
                pos += 1
            m[i] = v
            while pos < flen and (file_buf[unsafe_offset=pos] == UInt8(32) or file_buf[unsafe_offset=pos] == UInt8(9)):
                pos += 1

        # Skip to end of line
        while pos < flen and file_buf[unsafe_offset=pos] != UInt8(10):
            pos += 1

        # Compute direction numbers v[i] = m[i] << (32 - i - 1)
        dim = Int(d_col) - 1
        if dim < 1 or dim >= N_DIMS:
            continue
        var base = dim * N_BITS
        for i in range(Int(s)):
            if i >= N_BITS:
                break
            matrices[unsafe_offset=base + i] = m[i] << UInt32(31 - i)

        # Recurrence for i >= s
        for i in range(Int(s), N_BITS):
            var v_prev = matrices[unsafe_offset=base + i - Int(s)]
            var vi = v_prev ^ (v_prev >> UInt32(s))
            var j = 1
            var poly = a
            while j <= Int(s) - 1:
                if (poly & UInt32(1)) != UInt32(0):
                    vi ^= matrices[unsafe_offset=base + i - j]
                poly >>= 1
                j += 1
            matrices[unsafe_offset=base + i] = vi

        dim += 1

    file_buf.unsafe_free()

    if dim < 2:
        print("Warning: Sobol file had fewer dimensions than expected")
    return Optional(matrices)


def _dbg_vlen(x: Float32, y: Float32, z: Float32) -> Float32:
    return sqrt(x*x + y*y + z*z)

# --rt-hardware: the scene's meshes merged into ONE triangle geometry (global triangle index -> (mesh, triangle) through
# prefix sums). The interop scene is built from this single geometry, and the very same Vulkan-built bottom-level
# acceleration structure is then handed to librtcore, which traces it on the RT cores from a CUDA kernel
# (docs/rtcore/NOTES.md). One structure, one build.
struct _RtMerged(Movable):
    var valid: Bool
    var meshes: Pointer[TriangleMesh, MutUntrackedOrigin]
    var point_counts: Pointer[Int64, MutUntrackedOrigin]
    var idx_counts: Pointer[Int64, MutUntrackedOrigin]
    var prefix: Pointer[Int32, MutUntrackedOrigin]
    var pts: Pointer[Float32, MutUntrackedOrigin]
    var idx: Pointer[Int32, MutUntrackedOrigin]
    var n_meshes: Int
    var n_tris: Int

    def __init__(out self):
        self.valid = False
        self.meshes = Pointer[TriangleMesh, MutUntrackedOrigin].unsafe_dangling()
        self.point_counts = Pointer[Int64, MutUntrackedOrigin].unsafe_dangling()
        self.idx_counts = Pointer[Int64, MutUntrackedOrigin].unsafe_dangling()
        self.prefix = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        self.pts = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
        self.idx = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        self.n_meshes = 0
        self.n_tris = 0

    def release(mut self):
        if self.valid:
            self.meshes.unsafe_free(); self.point_counts.unsafe_free(); self.idx_counts.unsafe_free()
            self.prefix.unsafe_free(); self.pts.unsafe_free(); self.idx.unsafe_free()
            self.valid = False


# Not eligible (curves, spheres, instancing, no meshes) or not requested: returns an invalid bundle and the caller keeps
# the Vulkan/CUDA path.
def _rtcore_merge(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> _RtMerged:
    var m = _RtMerged()
    if not env_on["GONZALES_RTCORE"]():
        return m^
    if psc[unsafe_offset=0].instance_count > Int32(0):
        return m^                       # instanced scenes keep their top-level structure: see _rtcore_native_wanted
    var nm = Int(psc[unsafe_offset=0].mesh_count)
    if nm <= 0:
        return m^
    var nv_total = 0
    var nt_total = 0
    var vstart = unsafe_alloc[Int](nm + 1)
    var tstart = unsafe_alloc[Int](nm + 1)
    for i in range(nm):
        vstart[unsafe_offset=i] = nv_total
        tstart[unsafe_offset=i] = nt_total
        nv_total += Int(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=i])
        nt_total += Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])
    vstart[unsafe_offset=nm] = nv_total
    tstart[unsafe_offset=nm] = nt_total
    var pts = unsafe_alloc[Float32](4 * max(nv_total, 1))
    var idx = unsafe_alloc[Int32](3 * max(nt_total, 1))
    var prefix = unsafe_alloc[Int32](nm + 1)
    for i in range(nm + 1):
        prefix[unsafe_offset=i] = Int32(tstart[unsafe_offset=i])
    for i in range(nm):
        var nt = Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])
        var nv = Int(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=i])
        var vo = vstart[unsafe_offset=i]
        var to = tstart[unsafe_offset=i]
        var src = psc[unsafe_offset=0].meshes[unsafe_offset=i].points
        for k in range(4 * nv):
            pts[unsafe_offset=4 * vo + k] = src[unsafe_offset=k]
        var vi = psc[unsafe_offset=0].meshes[unsafe_offset=i].vertexIndices
        for k in range(3 * nt):
            idx[unsafe_offset=3 * to + k] = vi[unsafe_offset=k] + Int32(vo)
    vstart.unsafe_free(); tstart.unsafe_free()

    m.meshes = unsafe_alloc[TriangleMesh](1)
    m.meshes[unsafe_offset=0] = TriangleMesh(
        pts, Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), idx,
        Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
        Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    )
    m.point_counts = unsafe_alloc[Int64](1)
    m.point_counts[unsafe_offset=0] = Int64(nv_total)
    m.idx_counts = unsafe_alloc[Int64](1)
    m.idx_counts[unsafe_offset=0] = Int64(3 * nt_total)
    m.prefix = prefix
    m.pts = pts
    m.idx = idx
    m.n_meshes = nm
    m.n_tris = nt_total
    m.valid = True
    return m^


# The trace cubin sits next to the executable (make rt-cubin writes build/rt_trace.cubin, and the binary is build/gonzales).
# A path relative to the working directory silently fell back to the Vulkan ray-query path whenever a scene was rendered
# from its own directory. GONZALES_RTCORE_CUBIN overrides.
def _rtcore_cubin_path() -> String:
    var env = env_str["GONZALES_RTCORE_CUBIN"]()
    if env != "":
        return env
    var buf = unsafe_alloc[UInt8](4096)
    var link = _cstr(String("/proc/self/exe"))
    var n = external_call["readlink", Int, Pointer[UInt8, MutUntrackedOrigin], Pointer[UInt8, MutUntrackedOrigin], Int](
        link, buf, 4095)
    link.unsafe_free()
    var path = String("build/rt_trace.cubin")
    if n > 0:
        var slash = -1
        for i in range(n):
            if buf[unsafe_offset=i] == UInt8(ord("/")):
                slash = i
        if slash >= 0:
            path = String()
            for i in range(slash + 1):
                path += chr(Int(buf[unsafe_offset=i]))
            path += "rt_trace.cubin"
    buf.unsafe_free()
    return path


def _motion_unsupported(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]):
    """Motion blur needs the software BVH and is not in Jensen-Buhler: elsewhere everything stays at its start."""
    if psc[unsafe_offset=0].motion_count > Int32(0):
        print("Warning: motion blur needs the software BVH and is not in --jb; everything stays at its start.")
        psc[unsafe_offset=0].motion_count = Int32(0)


def _motion_off_rt(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], rt_wanted: Bool) -> Bool:
    """Whether a scene with motion turns the RT hardware off. Intel leaves the moving instances out of its structures
    and traces them in software after each hardware trace (hw_motion_pass); the other backends do not yet."""
    if rt_wanted and psc[unsafe_offset=0].motion_count > Int32(0) and xert_alignment() == 0:
        print("Warning: motion blur traces on the software BVH; the RT hardware is off for this scene.")
        return True
    return False


# Instanced scenes are traced through the Vulkan-built top-level structure as it is: the hardware reports the
# hit instance, and per-instance decode tables map (instance, triangle) back to (mesh, template geometry).
def _rtcore_native_wanted(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> Bool:
    return env_on["GONZALES_RTCORE"]() and psc[unsafe_offset=0].instance_count > Int32(0)

# Alpha cutouts need the any-hit test the hardware trace does not run: shadow rays then stay on the software BVH.
def _scene_has_alpha(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> Bool:
    for i in range(Int(psc[unsafe_offset=0].mesh_count)):
        if psc[unsafe_offset=0].meshes[unsafe_offset=i].alpha_const < Float32(1.0) or _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=i].alpha):
            return True
    return False

# Reads TLAS + every BLAS back from the interop scene, hands them to librtcore and builds the decode tables. The TLAS's
# instances are the ordinary (non-template) meshes in index order, then the object instances (vulkaninterop_rt_create_scene).
def _rtcore_attach_native(interop_scene: VulkanInteropRtSceneHandle, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> RtCoreHandle:
    var none = rtcore_active()
    var nm = Int(psc[unsafe_offset=0].mesh_count)
    var nt = Int(psc[unsafe_offset=0].blas_count)
    var ni = Int(psc[unsafe_offset=0].instance_count)
    var chunk_of = unsafe_alloc[Int64](max(nm, 1))
    var n_chunks = Int(vulkaninterop_rt_chunk_info(interop_scene, chunk_of, Int64(nm)))
    var is_template = unsafe_alloc[Bool](max(nm, 1))
    for i in range(nm):
        is_template[unsafe_offset=i] = False
    for t in range(nt):
        for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
            is_template[unsafe_offset=i] = True
    var n_ord = 0
    for i in range(nm):
        if not is_template[unsafe_offset=i]:
            n_ord += 1
    # Acceleration structures: 0 = TLAS, then the ordinary meshes' chunk BLASes, then the templates'.
    var n_as = 1 + n_chunks + nt
    var as_bytes = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](n_as)
    var as_sizes = unsafe_alloc[Int64](n_as)
    var as_addr = unsafe_alloc[UInt64](n_as)
    var ok = True
    for q in range(n_as):
        var kind = 1
        var index = 0
        if q > 0 and q <= n_chunks:
            kind = 0
            index = q - 1
        elif q > n_chunks:
            kind = 2
            index = q - 1 - n_chunks
        var addr1 = unsafe_alloc[UInt64](1)
        var sz = vulkaninterop_rt_debug_read_as(interop_scene, Int32(kind), Int32(index), Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Int64(0), addr1)
        if sz <= 0:
            ok = False
            as_sizes[unsafe_offset=q] = 0
            as_bytes[unsafe_offset=q] = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
        else:
            var buf = unsafe_alloc[UInt8](Int(sz))
            _ = vulkaninterop_rt_debug_read_as(interop_scene, Int32(kind), Int32(index), buf, sz, addr1)
            as_bytes[unsafe_offset=q] = buf
            as_sizes[unsafe_offset=q] = sz
            as_addr[unsafe_offset=q] = addr1[unsafe_offset=0]
        addr1.unsafe_free()
    var result = none
    if ok:
        # Decode tables: one domain per TLAS instance.
        var n_dom = n_chunks + ni
        # Each template's prefix sums of triangle counts over its meshes, for hit words that carry one running
        # triangle number (rt_convert.cu); they follow the per-domain entries.
        var tpre_n = 0
        for t in range(nt):
            tpre_n += Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t]) - Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]) + 1
        var entries = n_ord + ni + tpre_n
        var tpre_off = unsafe_alloc[Int32](max(nt, 1))
        var dom_base = unsafe_alloc[Int32](n_dom)
        var dom_n = unsafe_alloc[Int32](n_dom)
        var pre = unsafe_alloc[Int32](entries)
        var rawv = unsafe_alloc[Int32](entries)
        var geom = unsafe_alloc[Int32](entries)
        # One domain per chunk: its meshes in index order with the running triangle number of the chunk's single geometry.
        var fill = unsafe_alloc[Int32](max(n_chunks, 1))
        var run_tri = unsafe_alloc[Int32](max(n_chunks, 1))
        for c in range(n_chunks):
            dom_n[unsafe_offset=c] = Int32(0); fill[unsafe_offset=c] = Int32(0); run_tri[unsafe_offset=c] = Int32(0)
        for i in range(nm):
            if not is_template[unsafe_offset=i]:
                dom_n[unsafe_offset=Int(chunk_of[unsafe_offset=i])] += Int32(1)
        var e = 0
        for c in range(n_chunks):
            dom_base[unsafe_offset=c] = Int32(e)
            e += Int(dom_n[unsafe_offset=c])
        for i in range(nm):
            if is_template[unsafe_offset=i]:
                continue
            var c = Int(chunk_of[unsafe_offset=i])
            var pos = Int(dom_base[unsafe_offset=c]) + Int(fill[unsafe_offset=c])
            pre[unsafe_offset=pos] = run_tri[unsafe_offset=c]; rawv[unsafe_offset=pos] = Int32(i); geom[unsafe_offset=pos] = Int32(0)
            run_tri[unsafe_offset=c] += psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]
            fill[unsafe_offset=c] += Int32(1)
        fill.unsafe_free(); run_tri.unsafe_free()
        var d = n_chunks
        var te = n_ord + ni
        for t in range(nt):
            tpre_off[unsafe_offset=t] = Int32(te)
            var run = Int32(0)
            for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
                pre[unsafe_offset=te] = run; rawv[unsafe_offset=te] = Int32(0); geom[unsafe_offset=te] = Int32(0)
                run += psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]
                te += 1
            pre[unsafe_offset=te] = run; rawv[unsafe_offset=te] = Int32(0); geom[unsafe_offset=te] = Int32(0)
            te += 1
        for k in range(ni):
            # Template instance: one direct domain; unpack turns raw mesh nm + k and the hardware's geometry index into the
            # template's mesh (vulkaninterop_unpack_results_kernel).
            dom_base[unsafe_offset=d] = Int32(e); dom_n[unsafe_offset=d] = Int32(-1)
            var tk = Int(psc[unsafe_offset=0].instances[unsafe_offset=k].blasIdx)
            pre[unsafe_offset=e] = tpre_off[unsafe_offset=tk]; rawv[unsafe_offset=e] = Int32(nm + k)
            geom[unsafe_offset=e] = Int32(Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=tk]) - Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=tk]))
            e += 1
            d += 1
        tpre_off.unsafe_free()
        var cubin = _rtcore_cubin_path()
        var cubin_c = unsafe_alloc[UInt8](cubin.byte_length() + 1)   # the String's buffer is not guaranteed NUL-terminated
        for k in range(cubin.byte_length()):
            cubin_c[unsafe_offset=k] = cubin.unsafe_ptr()[unsafe_offset=k]
        cubin_c[unsafe_offset=cubin.byte_length()] = UInt8(0)
        var h = rtcore_create_scene(cubin_c, Int32(n_as), as_bytes, as_sizes, as_addr)
        cubin_c.unsafe_free()
        if Int(h) != 0 and Int(rtcore_set_domains(h, Int32(n_dom), dom_base, dom_n, pre, rawv, geom, Int32(entries))) == 1:
            result = h
            print("RT hardware: tracing", ni, "instances of", nt, "templates and", n_ord, "meshes on the RT cores (top-level structure, shared with the Vulkan scene)")
        elif Int(h) != 0:
            rtcore_destroy(h)
        else:
            print("Note: --rt-hardware could not load", cubin, "(run make rt-cubin, or set GONZALES_RTCORE_CUBIN) -- using the Vulkan ray-query path")
        dom_base.unsafe_free(); dom_n.unsafe_free(); pre.unsafe_free(); rawv.unsafe_free(); geom.unsafe_free()
    for q in range(n_as):
        if as_sizes[unsafe_offset=q] > 0:
            as_bytes[unsafe_offset=q].unsafe_free()
    as_bytes.unsafe_free(); as_sizes.unsafe_free(); as_addr.unsafe_free(); is_template.unsafe_free(); chunk_of.unsafe_free()
    return result


# --rt-hardware on an instanced scene without Vulkan: one BLAS per template, one for all ordinary meshes together, and a TLAS
# over the placements (plus one identity instance for the ordinary meshes), all built by rt_build.mojo. The decode tables are
# those of _rtcore_attach_native; the hit's primitive id is mapped to the triangle number in its BLAS by the gid table.
# A fully pruned scene shades from the RT-core TLAS records instead of its own instance array (the software structures only
# reach the first instance_prefix instances, whose places do not change): the instances are reordered into record order.
# The context (made if need be) with every kernel compiled, before the scene takes the card's memory.
# Opt-in: on the B580 the full set makes the U-Net denoiser fault.
def _kernels_ready(ctx: Optional[DeviceContext[]], verbose: Bool = False, part: Int = 0, parts: Int = 1,
                   always: Bool = False) -> Optional[DeviceContext[]]:
    if not always and not env_on["GONZALES_COMPILE_KERNELS"]():
        return ctx.copy()
    var kpart = part
    var kparts = parts
    var sel = env_str["GONZALES_COMPILE_KERNELS"]()
    if not always and "/" in sel:   # i/N: every Nth kernel from i, as --compile-kernels=i/N
        var ip = sel.split("/")
        try:
            kpart = Int(ip[0]); kparts = Int(ip[1])
        except:
            pass
    comptime if has_accelerator():
        try:
            var c = ctx.value().copy() if ctx else DeviceContext()
            var t0 = perf_counter_ns()
            var failed = compile_kernels(c, verbose, kpart, kparts)
            print("GPU: kernels compiled in", Float64(perf_counter_ns() - t0) / 1.0e9, "s" + ("" if failed == 0 else ", " + String(failed) + " failed"))
            return Optional[DeviceContext[]](c^)
        except e:
            print("GPU: kernel compile skipped:", e)
    return ctx.copy()


def _instances_in_tlas(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> Bool:
    return env_str["GONZALES_RT_PRUNE"]() == "1" and not env_on["GONZALES_RTCORE_VULKAN"]() and _rtcore_native_wanted(psc) \
        and xert_alignment() == 0   # Intel's structures hold no records shading can read

def _share_instances(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], rt_hw: RtCoreHandle, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]):
    if _instances_in_tlas(psc) and Int(rt_hw) != 0:
        handle[].instances_ext = Int(rtcore_instance_records(rt_hw))
        handle[].n_instances = Int(psc[unsafe_offset=0].instance_count)

# Everything the RT structures are built from: triangle counts per structure and every instance's matrix and template.
def _rt_cache_key(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], blas_ntri: Pointer[Int, MutUntrackedOrigin], n_blas: Int) -> Int:
    var h = UInt64(0xcbf29ce484222325) ^ UInt64(scene_cache_variant())
    for b in range(n_blas):
        h = (h ^ UInt64(blas_ntri[unsafe_offset=b])) * UInt64(0x100000001b3)
    for k in range(Int(psc[unsafe_offset=0].instance_count)):
        var ins = psc[unsafe_offset=0].instances[unsafe_offset=k]
        h = (h ^ UInt64(_fbits(ins.c0x)) ^ (UInt64(_fbits(ins.c1y)) << 21) ^ (UInt64(_fbits(ins.c2z)) << 42)) * UInt64(0x100000001b3)
        h = (h ^ UInt64(_fbits(ins.c3x)) ^ (UInt64(_fbits(ins.c3y)) << 21) ^ (UInt64(_fbits(ins.c3z)) << 42) ^ (UInt64(ins.blasIdx) << 53)) * UInt64(0x100000001b3)
    return Int(h)


def _dump_file(path: String, p: Pointer[UInt8, MutUntrackedOrigin], n: Int):
    var c = unsafe_alloc[UInt8](path.byte_length() + 3)
    for k in range(path.byte_length()): c[unsafe_offset=k] = path.unsafe_ptr()[unsafe_offset=k]
    c[unsafe_offset=path.byte_length()] = UInt8(0)
    c[unsafe_offset=path.byte_length() + 1] = UInt8(119); c[unsafe_offset=path.byte_length() + 2] = UInt8(0)
    var f = external_call["fopen", Int, Pointer[UInt8, MutUntrackedOrigin], Pointer[UInt8, MutUntrackedOrigin]](c, c.unsafe_offset(path.byte_length() + 1))
    if f != 0:
        _ = external_call["fwrite", Int, Pointer[UInt8, MutUntrackedOrigin], Int, Int, Int](p, 1, n, f)
        _ = external_call["fclose", Int32, Int](f)
    c.unsafe_free()

# GONZALES_GEOM_DUMP=<dir>: the triangles of every bottom-level structure (9 floats each) and the instances (12 floats world-to-
# object by columns, then the structure index), for building the same scene with another builder.
def _dump_geometry(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], dir: String, nt: Int, n_blas: Int,
                   is_template: Pointer[Bool, MutUntrackedOrigin], blas_ntri: Pointer[Int, MutUntrackedOrigin], has_ord: Bool):
    var nm = Int(psc[unsafe_offset=0].mesh_count)
    var ni = Int(psc[unsafe_offset=0].instance_count)
    for b in range(n_blas):
        var ordinary = b >= nt
        var first = 0
        var last = nm
        if not ordinary:
            first = Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=b]); last = Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=b])
        var n_tris = blas_ntri[unsafe_offset=b]
        var tv = unsafe_alloc[Float32](9 * max(n_tris, 1))
        var w = 0
        for i in range(first, last):
            if ordinary and is_template[unsafe_offset=i]:
                continue
            var mesh = psc[unsafe_offset=0].meshes[unsafe_offset=i]
            for t in range(Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])):
                for k in range(3):
                    var p = mesh_pos(mesh, mesh_vi(mesh, t * 3 + k))
                    tv[unsafe_offset=w] = p.x; tv[unsafe_offset=w + 1] = p.y; tv[unsafe_offset=w + 2] = p.z
                    w += 3
        _dump_file(dir + "/blas" + String(b) + ".f32", tv.unsafe_bitcast[UInt8](), 36 * n_tris)
        tv.unsafe_free()
    var n_inst = ni + (1 if has_ord else 0)
    var rec = unsafe_alloc[Float32](13 * max(n_inst, 1))
    for k in range(ni):
        var ins = psc[unsafe_offset=0].instances[unsafe_offset=k]
        rec[unsafe_offset=k * 13 + 0] = ins.c0x; rec[unsafe_offset=k * 13 + 1] = ins.c0y; rec[unsafe_offset=k * 13 + 2] = ins.c0z
        rec[unsafe_offset=k * 13 + 3] = ins.c1x; rec[unsafe_offset=k * 13 + 4] = ins.c1y; rec[unsafe_offset=k * 13 + 5] = ins.c1z
        rec[unsafe_offset=k * 13 + 6] = ins.c2x; rec[unsafe_offset=k * 13 + 7] = ins.c2y; rec[unsafe_offset=k * 13 + 8] = ins.c2z
        rec[unsafe_offset=k * 13 + 9] = ins.c3x; rec[unsafe_offset=k * 13 + 10] = ins.c3y; rec[unsafe_offset=k * 13 + 11] = ins.c3z
        rec.unsafe_bitcast[Int32]()[unsafe_offset=k * 13 + 12] = ins.blasIdx
    if has_ord:
        for q in range(12): rec[unsafe_offset=ni * 13 + q] = Float32(0)
        rec[unsafe_offset=ni * 13 + 0] = Float32(1); rec[unsafe_offset=ni * 13 + 4] = Float32(1); rec[unsafe_offset=ni * 13 + 8] = Float32(1)
        rec.unsafe_bitcast[Int32]()[unsafe_offset=ni * 13 + 12] = Int32(nt)
    _dump_file(dir + "/instances.bin", rec.unsafe_bitcast[UInt8](), 52 * n_inst)
    rec.unsafe_free()
    print("geometry written to", dir, ":", n_blas, "structures,", n_inst, "instances")

def _rtcore_attach_own_native(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], bake_only: Bool = False) -> RtCoreHandle:
    var none = rtcore_active()
    var nm = Int(psc[unsafe_offset=0].mesh_count)
    var nt = Int(psc[unsafe_offset=0].blas_count)
    var ni = Int(psc[unsafe_offset=0].instance_count)
    var is_template = unsafe_alloc[Bool](max(nm, 1))
    for i in range(nm): is_template[unsafe_offset=i] = False
    for t in range(nt):
        for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
            is_template[unsafe_offset=i] = True
    var n_ord = 0
    var ord_tris = 0
    for i in range(nm):
        if not is_template[unsafe_offset=i]:
            n_ord += 1
            ord_tris += Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])
    var has_ord = ord_tris > 0 and not env_on["GONZALES_RT_NO_ORD"]()
    var n_blas = nt + (1 if has_ord else 0)
    var blas_bytes = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(n_blas, 1))
    var blas_sizes = unsafe_alloc[Int64](max(n_blas, 1))
    var blas_box = unsafe_alloc[Float64](6 * max(n_blas, 1))
    var blas_gid = unsafe_alloc[Pointer[Int32, MutUntrackedOrigin]](max(n_blas, 1))
    var blas_ngid = unsafe_alloc[Int](max(n_blas, 1))
    var blas_nn = unsafe_alloc[Int](max(n_blas, 1))
    var blas_nblk = unsafe_alloc[Int](max(n_blas, 1))
    var blas_ntri = unsafe_alloc[Int](max(n_blas, 1))
    for b in range(n_blas):
        var first = 0
        var last = nm
        if b < nt:
            first = Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=b]); last = Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=b])
        var n_tris = 0
        for i in range(first, last):
            if b >= nt and is_template[unsafe_offset=i]:
                continue
            n_tris += Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])
        blas_ntri[unsafe_offset=b] = n_tris
    if env_on["GONZALES_GEOM_DUMP"]():
        _dump_geometry(psc, env_str["GONZALES_GEOM_DUMP"](), nt, n_blas, is_template, blas_ntri, has_ord)
    var cache_path = env_str["GONZALES_RT_CACHE"]()
    if cache_path == "" and env_on["GONZALES_SCENE_CACHE"]():
        cache_path = env_str["GONZALES_SCENE_CACHE"]() + ".rt"
    var key = _rt_cache_key(psc, blas_ntri, n_blas)
    var loaded = False
    var cached = RtCacheTlas(unsafe_alloc[UInt8](1), 0, 0, 0, unsafe_alloc[Int32](1))
    if cache_path != "":
        cached = rt_cache_load(cache_path, key, n_blas, blas_bytes, blas_sizes, blas_box, blas_gid, blas_ngid)
        loaded = cached.size > 0
        if loaded:
            print("RT structures read from", cache_path)
    # Largest first, so the biggest builds start at once and the small ones fill the gaps.
    var by_size = unsafe_alloc[Int32](max(n_blas, 1))
    for b in range(n_blas): by_size[unsafe_offset=b] = Int32(b)
    for i in range(1, n_blas):
        var v = by_size[unsafe_offset=i]
        var j = i - 1
        while j >= 0 and blas_ntri[unsafe_offset=Int(by_size[unsafe_offset=j])] < blas_ntri[unsafe_offset=Int(v)]:
            by_size[unsafe_offset=j + 1] = by_size[unsafe_offset=j]
            j -= 1
        by_size[unsafe_offset=j + 1] = v
    var next_blas = unsafe_alloc[Int32](1)
    next_blas[unsafe_offset=0] = Int32(0)

    def build_worker(_worker_idx: Int) {imm}:
        while True:
            var q = Int(Atomic.fetch_add(next_blas, Int32(1)))
            if q >= n_blas:
                break
            var b = Int(by_size[unsafe_offset=q])
            var ordinary = b >= nt
            var first = 0
            var last = nm
            if not ordinary:
                first = Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=b]); last = Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=b])
            var n_tris = blas_ntri[unsafe_offset=b]
            var tv = unsafe_alloc[Float32](9 * max(n_tris, 1))
            var pair_ok = unsafe_alloc[UInt8](max(n_tris, 1))
            var w = 0
            var wt = 0
            for i in range(first, last):
                if ordinary and is_template[unsafe_offset=i]:
                    continue
                var mesh = psc[unsafe_offset=0].meshes[unsafe_offset=i]
                var is_quads = psc[unsafe_offset=0].meshes[unsafe_offset=i].quads != Int32(0)
                for t in range(Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i])):
                    pair_ok[unsafe_offset=wt] = UInt8(1 if is_quads and (t & 1) == 0 else 0); wt += 1
                    for k in range(3):
                        var p = mesh_pos(mesh, mesh_vi(mesh, t * 3 + k))
                        tv[unsafe_offset=w] = p.x; tv[unsafe_offset=w + 1] = p.y; tv[unsafe_offset=w + 2] = p.z
                        w += 3
            var r = rt_build_blas(tv, n_tris, True, True, "noquads" not in env_str["GONZALES_RT_ABLATE"](), 0, pair_ok)
            tv.unsafe_free(); pair_ok.unsafe_free()
            blas_bytes[unsafe_offset=b] = r.bytes; blas_sizes[unsafe_offset=b] = Int64(r.size)
            for q6 in range(6): blas_box[unsafe_offset=b * 6 + q6] = r.box[unsafe_offset=q6]
            blas_gid[unsafe_offset=b] = r.gid_to_tri; blas_ngid[unsafe_offset=b] = r.n_gid
            blas_nn[unsafe_offset=b] = r.n_nodes; blas_nblk[unsafe_offset=b] = r.n_blocks
            r.box.unsafe_free()

    if not loaded:
        parallelize(build_worker, max(min(min(num_performance_cores(), 12), n_blas), 1))
    next_blas.unsafe_free(); by_size.unsafe_free(); blas_ntri.unsafe_free()
    var id_base = 0
    var total_bytes = 0
    for b in range(n_blas):
        if not loaded:
            rt_patch_ids(blas_bytes[unsafe_offset=b], blas_nn[unsafe_offset=b], blas_nblk[unsafe_offset=b], id_base)
        id_base += blas_ngid[unsafe_offset=b]
        total_bytes += Int(blas_sizes[unsafe_offset=b])
    blas_nn.unsafe_free(); blas_nblk.unsafe_free()
    # the TLAS: the placements, then the identity instance of the ordinary meshes
    var n_inst = ni + (1 if has_ord else 0)
    var shared = _instances_in_tlas(psc)
    var tlas: RtTlas
    if loaded:
        tlas = RtTlas(cached.bytes, cached.size, cached.rec_off, cached.n_records, cached.inst_of_record)
    else:
        var w2o = unsafe_alloc[Float32](12 * max(n_inst, 1))
        var binst = unsafe_alloc[Int32](max(n_inst, 1))
        for k in range(ni):
            var ins = psc[unsafe_offset=0].instances[unsafe_offset=k]
            w2o[unsafe_offset=k * 12 + 0] = ins.c0x; w2o[unsafe_offset=k * 12 + 1] = ins.c0y; w2o[unsafe_offset=k * 12 + 2] = ins.c0z
            w2o[unsafe_offset=k * 12 + 3] = ins.c1x; w2o[unsafe_offset=k * 12 + 4] = ins.c1y; w2o[unsafe_offset=k * 12 + 5] = ins.c1z
            w2o[unsafe_offset=k * 12 + 6] = ins.c2x; w2o[unsafe_offset=k * 12 + 7] = ins.c2y; w2o[unsafe_offset=k * 12 + 8] = ins.c2z
            w2o[unsafe_offset=k * 12 + 9] = ins.c3x; w2o[unsafe_offset=k * 12 + 10] = ins.c3y; w2o[unsafe_offset=k * 12 + 11] = ins.c3z
            binst[unsafe_offset=k] = ins.blasIdx
        if has_ord:
            for q in range(12): w2o[unsafe_offset=ni * 12 + q] = Float32(0)
            w2o[unsafe_offset=ni * 12 + 0] = Float32(1); w2o[unsafe_offset=ni * 12 + 4] = Float32(1); w2o[unsafe_offset=ni * 12 + 8] = Float32(1)
            binst[unsafe_offset=ni] = Int32(nt)
        tlas = rt_build_tlas(w2o, binst, n_inst, blas_box, n_blas, Int(psc[unsafe_offset=0].instance_prefix) if shared else 0, shared)
        w2o.unsafe_free(); binst.unsafe_free()
        if cache_path != "":
            if rt_cache_save(cache_path, key, n_blas, blas_bytes, blas_sizes, blas_box, blas_gid, blas_ngid, tlas.bytes, tlas.size, tlas.rec_off, tlas.n_records, tlas.inst_of_record):
                print("RT structures written to", cache_path)
    blas_box.unsafe_free()
    if shared:
        # Instance r is the one the TLAS names r + 1: the identity instance of the ordinary meshes (index ni) becomes one of them.
        var reordered = unsafe_alloc[Instance](max(n_inst, 1))
        var ident = SIMD[DType.float32, 16](0.0)
        ident[0] = Float32(1); ident[5] = Float32(1); ident[10] = Float32(1); ident[15] = Float32(1)
        for r in range(n_inst):
            var o = Int(tlas.inst_of_record[unsafe_offset=r])
            reordered[unsafe_offset=r] = psc[unsafe_offset=0].instances[unsafe_offset=o] if o < ni else Instance(ident, Int32(nt))
        psc[unsafe_offset=0].instances.unsafe_free()
        psc[unsafe_offset=0].instances = reordered
        psc[unsafe_offset=0].instance_count = Int32(n_inst)
        psc[unsafe_offset=0].motion_count = Int32(0)   # the motion table indexes the old order
    var gid = unsafe_alloc[Int32](max(id_base, 1))
    var go = 0
    for b in range(n_blas):
        for q in range(blas_ngid[unsafe_offset=b]):
            gid[unsafe_offset=go + q] = blas_gid[unsafe_offset=b][unsafe_offset=q]
        go += blas_ngid[unsafe_offset=b]
        blas_gid[unsafe_offset=b].unsafe_free()
    # compact id table: per group of 8 ids a base plus byte deltas, or (wide) the 8 raw values
    var n_groups = (id_base + 7) // 8
    var g_head = unsafe_alloc[UInt32](max(n_groups, 1))
    var g_del = unsafe_alloc[UInt8](max(n_groups, 1) * 8)
    var n_wide = 0
    for q in range(n_groups):
        var lo = 2147483647
        var hi = -1
        for k in range(8):
            var v = Int(gid[unsafe_offset=q * 8 + k])
            if v >= 0:
                lo = min(lo, v)
                hi = max(hi, v)
        if hi < 0 or hi - lo < 256:
            if hi < 0: lo = 0
            g_head[unsafe_offset=q] = UInt32(lo)
            for k in range(8):
                var v = Int(gid[unsafe_offset=q * 8 + k])
                g_del[unsafe_offset=q * 8 + k] = UInt8(v - lo) if v >= 0 else UInt8(0)
        else:
            g_head[unsafe_offset=q] = UInt32(0x80000000 | n_wide)
            n_wide += 1
    var g_wide = unsafe_alloc[Int32](max(n_wide, 1) * 8)
    if not loaded:
        print("RT structures built (MiB): bottom", total_bytes // 1048576, "top", tlas.size // 1048576, "ids flat", id_base * 4 // 1048576,
              "ids compact", (n_groups * 12 + n_wide * 32) // 1048576, "instance records", n_inst * 64 // 1048576)
    if bake_only:                  # --bake: the structures are on disk (or were already), nothing to put on a GPU
        return none
    var wi = 0
    for q in range(n_groups):
        if (UInt32(g_head[unsafe_offset=q]) & UInt32(0x80000000)) != 0:
            for k in range(8):
                g_wide[unsafe_offset=wi * 8 + k] = gid[unsafe_offset=q * 8 + k]
            wi += 1
    # decode tables: a template instance is decoded from its template's prefix sums (the BLAS of instance d is in inst_blas, the
    # TLAS reports instance + 1); the ordinary meshes are domain 0, pieces of one BLAS
    var tpre_n = 0
    for t in range(nt):
        tpre_n += Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t]) - Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]) + 1
    var n_dom = 1
    var entries = n_ord + tpre_n
    var tpre_off = unsafe_alloc[Int32](max(nt, 1)); var t_cnt = unsafe_alloc[Int32](max(nt, 1))
    var dom_base = unsafe_alloc[Int32](1); var dom_n = unsafe_alloc[Int32](1)
    var pre = unsafe_alloc[Int32](max(entries, 1)); var rawv = unsafe_alloc[Int32](max(entries, 1)); var geom = unsafe_alloc[Int32](max(entries, 1))
    dom_base[unsafe_offset=0] = Int32(0); dom_n[unsafe_offset=0] = Int32(n_ord if has_ord else 0)
    var te = n_ord
    for t in range(nt):
        tpre_off[unsafe_offset=t] = Int32(te)
        t_cnt[unsafe_offset=t] = Int32(Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t]) - Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]))
        var run = Int32(0)
        for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
            pre[unsafe_offset=te] = run; rawv[unsafe_offset=te] = Int32(0); geom[unsafe_offset=te] = Int32(0)
            run += psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]
            te += 1
        pre[unsafe_offset=te] = run; rawv[unsafe_offset=te] = Int32(0); geom[unsafe_offset=te] = Int32(0)
        te += 1
    var inst_blas = unsafe_alloc[Int32](max(n_inst, 1))
    if not shared:
        for k in range(ni):
            inst_blas[unsafe_offset=k] = psc[unsafe_offset=0].instances[unsafe_offset=k].blasIdx
        if has_ord:
            inst_blas[unsafe_offset=ni] = Int32(nt)
    if has_ord:
        var e = 0
        var run = Int32(0)
        for i in range(nm):
            if is_template[unsafe_offset=i]:
                continue
            pre[unsafe_offset=e] = run; rawv[unsafe_offset=e] = Int32(i); geom[unsafe_offset=e] = Int32(0)
            run += psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]
            e += 1
    var dump_dir = env_str["GONZALES_RT_DUMP"]()
    if dump_dir != "":
        try:
            var tl = List[UInt8](length=tlas.size, fill=UInt8(0))
            for q in range(tlas.size): tl[q] = tlas.bytes[unsafe_offset=q]
            with open(dump_dir + "/tlas.bin", "w") as f:
                f.write_bytes(tl)
            var refs = String("")
            for r in range(tlas.n_records):
                refs += hex(tlas.rec_off + r * 64 + 8) + " " + String(Int(tlas.bytes[unsafe_offset=tlas.rec_off + r * 64 + 8]) + Int(tlas.bytes[unsafe_offset=tlas.rec_off + r * 64 + 9]) * 256 + 1) + "\n"
            with open(dump_dir + "/refs.txt", "w") as f:
                f.write(refs)
            for b in range(n_blas):
                var bl = List[UInt8](length=Int(blas_sizes[unsafe_offset=b]), fill=UInt8(0))
                for q in range(Int(blas_sizes[unsafe_offset=b])): bl[q] = blas_bytes[unsafe_offset=b][unsafe_offset=q]
                with open(dump_dir + "/blas" + String(b) + ".bin", "w") as f:
                    f.write_bytes(bl)
            var gl = List[UInt8](length=id_base * 4, fill=UInt8(0))
            for q in range(id_base):
                var v = UInt32(gid[unsafe_offset=q])
                for z in range(4): gl[q * 4 + z] = UInt8((v >> UInt32(8 * z)) & UInt32(0xff))
            with open(dump_dir + "/gid.bin", "w") as f:
                f.write_bytes(gl)
            print("RT structures written to", dump_dir)
        except:
            print("could not write", dump_dir)
    gid.unsafe_free()
    gid = unsafe_alloc[Int32](8)
    for k in range(8): gid[unsafe_offset=k] = Int32(0)
    var cubin = _rtcore_cubin_path()
    var cubin_c = unsafe_alloc[UInt8](cubin.byte_length() + 1)
    for k in range(cubin.byte_length()):
        cubin_c[unsafe_offset=k] = cubin.unsafe_ptr()[unsafe_offset=k]
    cubin_c[unsafe_offset=cubin.byte_length()] = UInt8(0)
    var h = rtcore_create_own_scene(cubin_c, Int32(n_blas), blas_bytes, blas_sizes, tlas.bytes, Int64(tlas.size), Int64(tlas.rec_off), Int64(tlas.n_records), gid, Int64(8))
    cubin_c.unsafe_free()
    var result = none
    if Int(h) != 0 and Int(rtcore_set_gid_compact(h, Int64(n_groups), g_head, g_del, Int64(n_wide), g_wide)) != 1:
        rtcore_destroy(h)
        h = none
    g_head.unsafe_free(); g_del.unsafe_free(); g_wide.unsafe_free()
    if Int(h) != 0 and Int(rtcore_set_domains(h, Int32(n_dom), dom_base, dom_n, pre, rawv, geom, Int32(entries))) == 1 and Int(rtcore_set_instance_decode(h, Int32(n_inst), UInt64(0) if shared else UInt64(Int(inst_blas)), Int32(nt), tpre_off, t_cnt, Int32(nm))) == 1:
        result = h
        print("RT hardware: tracing", ni, "instances of", nt, "templates and", n_ord, "meshes on the RT cores (own structures,", (total_bytes + tlas.size) // (1024 * 1024), "MB, no Vulkan)")
    elif Int(h) != 0:
        rtcore_destroy(h)
    for b in range(n_blas): blas_bytes[unsafe_offset=b].unsafe_free()
    tlas.bytes.unsafe_free(); tlas.inst_of_record.unsafe_free(); gid.unsafe_free()
    blas_bytes.unsafe_free(); blas_sizes.unsafe_free(); blas_gid.unsafe_free(); blas_ngid.unsafe_free(); is_template.unsafe_free()
    tpre_off.unsafe_free(); t_cnt.unsafe_free(); inst_blas.unsafe_free(); dom_base.unsafe_free(); dom_n.unsafe_free(); pre.unsafe_free(); rawv.unsafe_free(); geom.unsafe_free()
    return result


# --rt-hardware on a merged geometry without Vulkan: build the structure ourselves (rt_build.mojo) and hand it to librtcore.
# GONZALES_RTCORE_VULKAN=1 keeps the driver-built structure instead. Returns a null handle on failure.
def _rtcore_attach_own(m: _RtMerged) -> RtCoreHandle:
    var none = rtcore_active()
    var tv = unsafe_alloc[Float32](9 * max(m.n_tris, 1))
    for t in range(m.n_tris):
        for k in range(3):
            var vi = Int(m.idx[unsafe_offset=3 * t + k])
            for a in range(3):
                tv[unsafe_offset=t * 9 + k * 3 + a] = m.pts[unsafe_offset=vi * 4 + a]
    var blas = rt_build_blas(tv, m.n_tris)
    tv.unsafe_free()
    var cubin = _rtcore_cubin_path()
    var cubin_c = unsafe_alloc[UInt8](cubin.byte_length() + 1)
    for k in range(cubin.byte_length()):
        cubin_c[unsafe_offset=k] = cubin.unsafe_ptr()[unsafe_offset=k]
    cubin_c[unsafe_offset=cubin.byte_length()] = UInt8(0)
    var h = rtcore_create_own(cubin_c, blas.bytes, Int64(blas.size), blas.gid_to_tri, Int64(blas.n_gid))
    cubin_c.unsafe_free()
    var result = none
    if Int(h) != 0 and Int(rtcore_set_meshes(h, m.prefix, Int32(m.n_meshes))) == 1:
        result = h
        print("RT hardware: tracing", m.n_tris, "triangles of", m.n_meshes, "meshes on the RT cores (own acceleration structure,", blas.size // 1024, "KB, no Vulkan)")
    elif Int(h) != 0:
        rtcore_destroy(h)
    blas.bytes.unsafe_free(); blas.gid_to_tri.unsafe_free()
    return result


# After the interop scene was built from the merged geometry: read its acceleration structure back and give it to
# librtcore. Returns a null handle (the interop/Vulkan ray-query trace then stays in use) on any failure.
def _rtcore_attach(interop_scene: VulkanInteropRtSceneHandle, m: _RtMerged) -> RtCoreHandle:
    var none = rtcore_active()
    var result = none
    var as_address = unsafe_alloc[UInt64](1)
    var as_size = vulkaninterop_rt_debug_read_as(interop_scene, Int32(0), Int32(0), Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Int64(0), as_address)
    if as_size > 0:
        var as_bytes = unsafe_alloc[UInt8](Int(as_size))
        _ = vulkaninterop_rt_debug_read_as(interop_scene, Int32(0), Int32(0), as_bytes, as_size, as_address)
        var cubin = _rtcore_cubin_path()
        var cubin_c = unsafe_alloc[UInt8](cubin.byte_length() + 1)   # the String's buffer is not guaranteed NUL-terminated
        for k in range(cubin.byte_length()):
            cubin_c[unsafe_offset=k] = cubin.unsafe_ptr()[unsafe_offset=k]
        cubin_c[unsafe_offset=cubin.byte_length()] = UInt8(0)
        var h = rtcore_create(cubin_c, as_bytes, as_size, as_address[unsafe_offset=0])
        cubin_c.unsafe_free()
        if Int(h) != 0 and Int(rtcore_set_meshes(h, m.prefix, Int32(m.n_meshes))) == 1:
            result = h
            print("RT hardware: tracing", m.n_tris, "triangles of", m.n_meshes, "meshes on the RT cores (shared acceleration structure,", Int(as_size) // 1024, "KB)")
        elif Int(h) != 0:
            rtcore_destroy(h)
        else:
            print("Note: --rt-hardware could not load", cubin, "(run make rt-cubin, or set GONZALES_RTCORE_CUBIN) -- using the Vulkan ray-query path")
        as_bytes.unsafe_free()
    as_address.unsafe_free()
    return result


# Task #163: gonzales assigns exactly one material per mesh at parse time
# (see pbrt_parser.mojo's store_mesh/MeshAccum), but that mapping is only
# recorded per-triangle inside PrimId entries, not as a standalone
# per-mesh array -- vulkanrt_traverse_paths_gpu needs the latter (it gets
# a (mesh, triangle) hit back from Vulkan RT, not a PrimId).
#
# Area-light meshes need special handling: finalize_scene (pbrt_parser.mojo)
# encodes their triangles with PrimId.type == 3 (not the ordinary
# type == 0), where id1 is the AREA-LIGHT index (not the mesh index) and
# materialIndex points at a synthetic per-light material -- shade_nee_core's
# direct-emission-credit path (shading.mojo ~2744) keys off exactly this
# type==3/id1==al_idx encoding. Reconstructing type==0 for a light mesh's
# hits (the obvious-looking thing to do) silently loses all direct-hit
# light emission -- caught via a real cornell-box regression (Vulkan render
# ~40% dimmer, light strip rendering as unlit) before this fix.
#
# Recovers both mappings with one pass over the CPU-safe prim_ids array:
# for each mesh index not yet seen, records its first primitive's type,
# materialIndex, and (if type==3) area-light index -- every triangle of a
# given mesh shares the same encoding by construction, so any one is
# representative. Returns (mesh_material_idx, mesh_al_idx); the latter is
# -1 for ordinary (non-light) meshes.
def _build_mesh_light_info(
    psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
) -> Tuple[Pointer[Int64, MutUntrackedOrigin], Pointer[Int32, MutUntrackedOrigin]]:
    var n_meshes = Int(psc[unsafe_offset=0].mesh_count)
    var mat_idx = unsafe_alloc[Int64](max(n_meshes, 1))
    var al_idx = unsafe_alloc[Int32](max(n_meshes, 1))
    var seen = unsafe_alloc[UInt8](max(n_meshes, 1))
    for i in range(max(n_meshes, 1)):
        mat_idx[unsafe_offset=i] = Int64(0)
        al_idx[unsafe_offset=i] = Int32(-1)
        seen[unsafe_offset=i] = UInt8(0)
    var first_curve = Int(psc[unsafe_offset=0].curve_first)
    for i in range(first_curve if first_curve >= 0 else Int(psc[unsafe_offset=0].prim_count)):    # curves apart: none after
        var p = psc[unsafe_offset=0].prim_ids[unsafe_offset=i]
        var mi = p.triangle()[0]
        if mi >= 0 and mi < n_meshes and seen[unsafe_offset=mi] == UInt8(0):
            mat_idx[unsafe_offset=mi] = p.materialIndex
            if p.type == PrimKind.emitter:
                al_idx[unsafe_offset=mi] = Int32(p.id1)
            seen[unsafe_offset=mi] = UInt8(1)
    # Object-instancing templates: their mesh triangles live ONLY in each
    # template's own BLAS (psc[0].prim_ids above is the ordinary top-level
    # TLAS, which explicitly excludes template meshes -- see finalize_scene),
    # so without this second pass every template mesh index would be left at
    # the mat_idx=0/al_idx=-1 default, giving Vulkan RT instance hits the
    # wrong material. AreaLightSource is not supported inside ObjectBegin/
    # ObjectEnd (parser skips it there), so template triangles are always
    # type==0 -- no type==3 case needed here.
    for tmpl in range(Int(psc[unsafe_offset=0].blas_count)):
        var tprims = psc[unsafe_offset=0].blas_primids_arr[unsafe_offset=tmpl]
        for i in range(Int(psc[unsafe_offset=0].blas_primid_counts[unsafe_offset=tmpl])):
            var p = tprims[unsafe_offset=i]
            if p.type == PrimKind.merged_blas:
                continue   # a merged template has a material per triangle; main() keeps them unmerged for Vulkan
            var mi = Int(p.id1)
            if mi >= 0 and mi < n_meshes and seen[unsafe_offset=mi] == UInt8(0):
                mat_idx[unsafe_offset=mi] = p.materialIndex
                seen[unsafe_offset=mi] = UInt8(1)
    seen.unsafe_free()
    return (mat_idx, al_idx)

# The buffers gpu_render_wavefront needs to trace on the RT cores (as parse_and_render sets them up), for render_interactive.
struct _RtBufs(Movable):
    var on: Bool
    var rays: Optional[DeviceBuffer[DType.float32]]
    var results: Optional[DeviceBuffer[DType.float32]]
    var mesh_material_idx: Optional[DeviceBuffer[DType.uint8]]
    var mesh_al_idx: Optional[DeviceBuffer[DType.uint8]]
    var instance_base_mesh: Optional[DeviceBuffer[DType.uint8]]
    var n_meshes: Int
    var xert: List[DeviceBuffer[DType.uint8]]      # Intel Xe2: the structures and the ordinary-mesh table
    var xert_host: List[HostBuffer[DType.uint8]]   # Intel Xe2: structures kept in host memory

    def __init__(out self):
        self.on = False
        self.rays = None
        self.results = None
        self.mesh_material_idx = None
        self.mesh_al_idx = None
        self.instance_base_mesh = None
        self.n_meshes = 0
        self.xert = List[DeviceBuffer[DType.uint8]]()
        self.xert_host = List[HostBuffer[DType.uint8]]()


# The RT cores trace the triangles; the curves are OptiX curves on the RT hardware (optixcurves.mojo) when the curves are
# apart and OptiX takes them, else fiber-aligned clusters in software (curve_bvh.mojo).
def _rt_curve_clusters(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) raises:
    var first = Int(psc[unsafe_offset=0].curve_first)
    if (psc[unsafe_offset=0].curve_root < Int32(0) and first < 0) or env_str["GONZALES_CURVE_BVH"]() == "0":
        return
    var t0 = perf_counter_ns()
    var timing = env_on["GONZALES_TIMING"]()
    if first >= 0:                                   # the device has no curve PrimIds: upload them for the build
        var n = Int(psc[unsafe_offset=0].prim_count) - first
        var ids = dev_buf(handle[].ctx, n * size_of[PrimId]())
        handle[].ctx.enqueue_copy(ids, psc[unsafe_offset=0].prim_ids_cpu.unsafe_offset(first).unsafe_bitcast[UInt8]())
        if env_str["GONZALES_OPTIX_CURVES"]() != "0" and not _scene_has_alpha(psc):   # the alpha retrace walks clusters
            var refs = dev_buf(handle[].ctx, 1)
            var ox = gpu_build_optix_curves(handle[].ctx, typed_ptr[PrimId](ids), handle[].curves.curves_ptr(),
                                            handle[].scene_descriptor().materials, n, refs)
            if ox[1]:
                oxc_set_active(ox[0])
                var bufs = List[DeviceBuffer[DType.uint8]]()
                bufs.append(refs^)
                gpu_set_curve_bvh_dev(handle, CurveBvhDev(CurveBvh.none(), bufs^))
                _ = ids^
                if timing:
                    print("Gonzales:   optix curves", n, oxc_bytes(ox[0]) // (1024 * 1024), "MB in", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
                return
        gpu_set_curve_bvh_dev(handle, gpu_build_curve_bvh(handle[].ctx, typed_ptr[PrimId](ids), handle[].curves.curves_ptr(), 0, n))
        _ = ids^                                     # the build synchronized
    else:
        var r = _leaf_range(psc[unsafe_offset=0].bvh_nodes_cpu, Int(psc[unsafe_offset=0].curve_root))
        gpu_set_curve_bvh_dev(handle, gpu_build_curve_bvh(handle[].ctx, handle[].bvh.prim_ids_ptr(), handle[].curves.curves_ptr(), r[0], r[1] - r[0]))
    if timing:
        print("Gonzales:   curve clusters", handle[].curve_bvh.n_clusters, "in", Float64(perf_counter_ns() - t0) / 1.0e9, "s")


# Which BLASes go to device memory; the rest stay in host memory, which the RT units reach over PCIe. Most hits per byte
# first, by the per-instance counts of xert_heat_path() (written by a run without that file) or else by instance count.
# GONZALES_XERT_VRAM_MB: that many MiB of BLASes. Unset: the BLASes and the host-memory mesh arrays (mesh_host_kb) share
# what the card has free after the instances and GONZALES_XERT_RESERVE_MB (later buffers and kernel stacks); move_mesh
# then marks the meshes to copy to the card.
def _xert_placement(ctx: DeviceContext, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], ref pieces: XertPieces, sizes: List[Int],
                    align: Int, mesh_host_kb: Int, mut move_mesh: List[Bool], sd_of: List[Bool]) raises -> List[Bool]:
    var n_blas = len(sizes)
    var nt = Int(psc[unsafe_offset=0].blas_count)
    var n_inst = Int(psc[unsafe_offset=0].instance_count) + n_blas - len(pieces.tmpl) - nt + len(pieces.entry_rec)
    var heat = List[Float64]()
    var profiled = xert_heat(psc[], pieces, n_blas, heat)
    var bytes = List[Int]()
    var hits = 0.0
    for b in range(n_blas):
        bytes.append((sizes[b] + align - 1) // align * align)
        hits += heat[b]
    var mesh_blas = List[Int]()
    _ = xert_mesh_blas(psc[], pieces, mesh_blas)
    var auto = not env_on["GONZALES_XERT_VRAM_MB"]()
    var budget = 0
    if auto:
        var reserve = env_int["GONZALES_XERT_RESERVE_MB"](2800)
        budget = Int(ctx.get_memory_info()[0]) - xert_instance_bytes() * n_inst - reserve * 1048576
        for b in range(n_blas):     # the mesh arrays of BLAS b are item n_blas + b
            heat.append(heat[b]); bytes.append(0)
        var n_base = n_blas - len(pieces.tmpl)
        for p in range(len(pieces.tmpl)):   # a cut mesh's arrays serve all its pieces
            var p0 = pieces.of_mesh[pieces.mesh[p]] if pieces.mesh[p] >= 0 else p
            if p0 != p:
                heat[n_blas + n_base + p0] += heat[n_blas + n_base + p]; heat[n_blas + n_base + p] = 0
        for i in range(Int(psc[unsafe_offset=0].mesh_count)):
            if mesh_blas[i] >= 0:
                bytes[n_blas + mesh_blas[i]] += mesh_host_bytes(psc[], i, mesh_host_kb)
    else:
        budget = atol(env_str["GONZALES_XERT_VRAM_MB"]()) * 1048576
    # A BLAS hit stands for a whole traversal, a mesh hit for a few vertex reads (unculled island x4 399 ms, x8 243; culled x16 +2%).
    var weighted = heat.copy()
    if auto:
        for b in range(n_blas):
            weighted[b] *= 8.0
    for b in range(n_blas):   # sub-squares restart traversal per candidate: on the card first
        if sd_of[b]:
            weighted[b] = 1e30
    var placed = List[Bool]()
    _ = heat_fill(weighted, bytes, budget, placed)
    var used = 0
    var mesh_used = 0
    var held = 0.0
    var mesh_held = 0.0
    var hot = -1
    for b in range(n_blas):
        if placed[b]:
            used += bytes[b]; held += heat[b]
        elif hot < 0 or heat[b] > heat[hot]:
            hot = b
        if auto and placed[n_blas + b]:
            mesh_used += bytes[n_blas + b]; mesh_held += heat[n_blas + b]
    move_mesh = List[Bool](length=max(Int(psc[unsafe_offset=0].mesh_count), 1), fill=False)
    if auto:
        for i in range(Int(psc[unsafe_offset=0].mesh_count)):
            move_mesh[i] = mesh_blas[i] >= 0 and placed[n_blas + mesh_blas[i]]
        print("RT hardware (Intel):", budget // 1048576, "MiB free for structures and mesh arrays")
    print("RT hardware (Intel):", "hit counts" if profiled else "instance counts", "place", Int(100.0 * held / max(hits, 1.0)), "% in",
          used // 1048576, "MiB of structures,", Int(100.0 * mesh_held / max(hits, 1.0)), "% in", mesh_used // 1048576, "MiB of mesh arrays")
    if hot >= 0:
        print("RT hardware (Intel): hottest in host memory: structure", hot, "of", n_blas, sizes[hot] // 1048576, "MiB,",
              Int(1000.0 * heat[hot] / max(hits, 1.0)), "per mille of the hits")
    var on_dev = List[Bool](length=max(n_blas, 1), fill=False)
    for b in range(n_blas):
        on_dev[b] = placed[b]
    return on_dev^


def _xert_in_piece(ref pieces: XertPieces, p: Int, mesh: Int) -> Bool:
    return pieces.mesh[p] == mesh if pieces.mesh[p] >= 0 else pieces.of_mesh[mesh] == p


# Intel Xe2: the driver builds one BLAS per template, one per ordinary mesh and one over the ordinary curves, a geometry per
# indexed mesh and one of procedural primitives for the curve leaves, and one per piece of a split template (XertPieces);
# then the TLAS over the instances (user id = instance), the identity instances of the ordinary BLASes and, last, the piece
# instances. Returns the TLAS's device address (0 on failure), the first
# ordinary instance and the device table of their meshes; the curve tables go to xert_set_procs.
def _xert_attach(ctx: DeviceContext, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], curves: Int, materials: Int, meshes: Int, mesh_host_kb: Int,
                 mut move_mesh: List[Bool], mut bufs: List[DeviceBuffer[DType.uint8]], mut host_bufs: List[HostBuffer[DType.uint8]]) raises -> Tuple[UInt64, Int64, UInt64]:
    var fail = (UInt64(0), Int64(-1), UInt64(0))
    var align = Int(xert_alignment())
    var nm = Int(psc[unsafe_offset=0].mesh_count)
    var nt = Int(psc[unsafe_offset=0].blas_count)
    var ni = Int(psc[unsafe_offset=0].instance_count)
    var is_template = List[Bool](length=max(nm, 1), fill=False)
    for t in range(nt):
        for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
            is_template[i] = True
    var ord = List[Int32]()
    for i in range(nm):
        if not is_template[i]:
            ord.append(Int32(i))
    var ord_curves = List[PrimId]()
    for j in range(Int(psc[unsafe_offset=0].prim_count)):
        if psc[unsafe_offset=0].prim_ids[unsafe_offset=j].type == PrimKind.curve:
            ord_curves.append(psc[unsafe_offset=0].prim_ids[unsafe_offset=j])
    var n_ord = len(ord) + Int(len(ord_curves) > 0)
    var pieces = XertPieces(psc[])
    var n_base = nt + n_ord
    var n_blas = n_base + len(pieces.tmpl)
    if len(pieces.tmpl) > 0:
        print("RT hardware (Intel):", len(pieces.tmpl), "pieces of large templates,", len(pieces.entry_rec), "piece instances")
    var leaves = List[PrimId]()
    var leaf_base = List[Int32]()
    var sd_starts = List[Int32]()   # per structure its block in sd_blocks: leaf count, then (first id, mesh, geometry, cage
    var sd_blocks = List[Int32]()   # triangles, flat table at) a subdiv mesh
    var sd_flat = List[Int32]()     # per sub-square that went into the geometry as two triangles: its primitive id
    var sd_fix = List[Int]()        # sd_blocks entries holding an sd_flat offset, made table offsets on upload
    var tri_px = Float32(0)         # sub-squares whose relief spans fewer pixels become two hardware triangles
    try:
        if env_str["GONZALES_SUBDIV_TRI_PX"]() != "":
            tri_px = Float32(atof(env_str["GONZALES_SUBDIV_TRI_PX"]()))
    except:
        pass
    var sd_total = 0
    var n_flat_total = 0
    var blas = List[Pointer[UInt8, MutUntrackedOrigin]]()
    var sizes = List[Int]()
    var bounds = unsafe_alloc[Float32](6 * max(n_blas, 1))
    for b in range(n_blas):
        var ms = List[Int]()
        var t = b if b < nt and not pieces.split(b) else (pieces.tmpl[b - n_base] if b >= n_base else -1)
        if t >= 0:
            for i in range(Int(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t]), Int(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])):
                ms.append(i)
        elif b >= nt and b - nt < len(ord):
            ms.append(Int(ord[b - nt]))
        leaf_base.append(Int32(len(leaves)))
        if b < nt:
            var rec = psc[unsafe_offset=0].blas_primids_arr[unsafe_offset=b][unsafe_offset=0]
            if Int(psc[unsafe_offset=0].blas_primid_counts[unsafe_offset=b]) > 0 and rec.type == PrimKind.merged_blas and rec.id2 > Int64(0):
                var cb = Int(rec.id2)
                for j in range(Int(psc[unsafe_offset=0].blas_primid_counts[unsafe_offset=cb])):
                    leaves.append(psc[unsafe_offset=0].blas_primids_arr[unsafe_offset=cb][unsafe_offset=j])
        elif b - nt == len(ord) and b < n_base:
            for c in ord_curves:
                leaves.append(c)
        if b < n_base:   # displaced triangles are boxes the trace loop intersects (scene/accel/xert.mojo)
            for g in range(len(ms)):
                if _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]].disp):
                    for k in range(Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=ms[g]])):
                        if psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]].disp[unsafe_offset=0].tris[unsafe_offset=k].ok():
                            leaves.append(PrimId(Int64(ms[g]), Int64(3 * k), Int64(g), Int32(-1), PrimKind.displaced, Int8(0), Int8(0), Int8(0)))
                elif _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]].patches):   # Bezier patches, likewise
                    for k in range(Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=ms[g]])):
                        leaves.append(PrimId(Int64(ms[g]), Int64(3 * k), Int64(g), Int32(-1), PrimKind.patch, Int8(0), Int8(0), Int8(0)))
        var n_procs = len(leaves) - Int(leaf_base[b])
        sd_starts.append(Int32(len(sd_blocks))); sd_blocks.append(Int32(n_procs))
        var n_sub = 0
        var rec_at = List[Int](length=max(len(ms), 1), fill=-1)
        var flat_v = List[List[Float32]]()
        for _ in range(max(len(ms), 1)):
            flat_v.append(List[Float32]())
        if b < n_base:   # displaced subdivision meshes: their sub-squares follow the leaves (scene/accel/xert.mojo)
            for g in range(len(ms)):
                var sm = psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]]
                if _is_real_ptr(sm.subdiv):
                    rec_at[g] = len(sd_blocks)
                    sd_blocks.append(Int32(n_procs + n_sub)); sd_blocks.append(Int32(ms[g])); sd_blocks.append(Int32(g))
                    sd_blocks.append(Int32(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=ms[g]])); sd_blocks.append(Int32(-1))
                    n_sub += Int(sm.subdiv[unsafe_offset=0].d.lv[].prim[LEVELS])
        sd_total += n_sub
        var proc_bounds = unsafe_alloc[Float32](6 * max(n_procs + n_sub, 1))
        for j in range(n_procs):
            var leaf = leaves[Int(leaf_base[b]) + j]
            var box = SIMD[DType.float32, 8](1e38, 1e38, 1e38, -1e38, -1e38, -1e38, 0, 0)
            if leaf.type == PrimKind.displaced:
                var pb = psc[unsafe_offset=0].meshes[unsafe_offset=Int(leaf.id1)].disp[unsafe_offset=0].tris[unsafe_offset=Int(leaf.id2) // 3].bounds()
                box = SIMD[DType.float32, 8](pb[0].x, pb[0].y, pb[0].z, pb[1].x, pb[1].y, pb[1].z, 0, 0)
            elif leaf.type == PrimKind.patch:
                var pb = patch_bounds(psc[unsafe_offset=0].meshes[unsafe_offset=Int(leaf.id1)].patches[unsafe_offset=Int(leaf.id2) // 3])
                box = SIMD[DType.float32, 8](pb[0].x, pb[0].y, pb[0].z, pb[1].x, pb[1].y, pb[1].z, 0, 0)
            else:
                var curve = curve_at(psc[unsafe_offset=0].curves, Int(leaf.id1))
                for piece in range(Int(leaf.id2) // 8, Int(leaf.id2) // 8 + Int(leaf.id2) % 8):
                    var pb = curve_piece_bounds(curve, piece)
                    box[0] = min(box[0], pb[0]); box[1] = min(box[1], pb[1]); box[2] = min(box[2], pb[2])
                    box[3] = max(box[3], pb[3]); box[4] = max(box[4], pb[4]); box[5] = max(box[5], pb[5])
            for q in range(6):
                proc_bounds[unsafe_offset=6 * j + q] = box[q]
        var sd_at = n_procs
        for g in range(len(ms)):
            if b < n_base and _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]].subdiv):
                var hd = psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]].subdiv[unsafe_offset=0].d
                var cnt = Int(hd.lv[].prim[LEVELS]); var at = sd_at
                def sub_boxes(c: Int) {imm}:
                    for j in range(c * 4096, min(cnt, c * 4096 + 4096)):
                        var sb = sub_box(hd, j)
                        proc_bounds[unsafe_offset=6 * (at + j)] = sb[0].x; proc_bounds[unsafe_offset=6 * (at + j) + 1] = sb[0].y
                        proc_bounds[unsafe_offset=6 * (at + j) + 2] = sb[0].z; proc_bounds[unsafe_offset=6 * (at + j) + 3] = sb[1].x
                        proc_bounds[unsafe_offset=6 * (at + j) + 4] = sb[1].y; proc_bounds[unsafe_offset=6 * (at + j) + 5] = sb[1].z
                parallelize(sub_boxes, (cnt + 4095) // 4096)
                if env_on["GONZALES_SUBDIV_FLATSTAT"]():   # how many sub-squares have sub-pixel relief
                    var nf = List[Int](length=4, fill=0)
                    for j in range(cnt):
                        var o6 = 6 * (at + j)
                        var r = sub_relief_px(hd, j, Vec3f(proc_bounds[unsafe_offset=o6], proc_bounds[unsafe_offset=o6 + 1], proc_bounds[unsafe_offset=o6 + 2]),
                                              Vec3f(proc_bounds[unsafe_offset=o6 + 3], proc_bounds[unsafe_offset=o6 + 4], proc_bounds[unsafe_offset=o6 + 5]))
                        for k in range(4):
                            if r < Float32(0.125) * Float32(1 << k):
                                nf[k] += 1
                    print("sub-square relief: of", cnt, "under 1/8, 1/4, 1/2, 1 px:", nf[0], nf[1], nf[2], nf[3])
                if tri_px > Float32(0):   # flat sub-squares: two triangles through their displaced corners, a point box
                    var flag = List[UInt8](length=cnt, fill=0)
                    var fp = flag.unsafe_ptr()
                    def classify(c: Int) {imm}:
                        for j in range(c * 4096, min(cnt, c * 4096 + 4096)):
                            var o6 = 6 * (at + j)
                            var r = sub_relief_px(hd, j, Vec3f(proc_bounds[unsafe_offset=o6], proc_bounds[unsafe_offset=o6 + 1], proc_bounds[unsafe_offset=o6 + 2]),
                                                  Vec3f(proc_bounds[unsafe_offset=o6 + 3], proc_bounds[unsafe_offset=o6 + 4], proc_bounds[unsafe_offset=o6 + 5]))
                            fp[unsafe_offset=j] = UInt8(1) if r < tri_px else UInt8(0)
                    parallelize(classify, (cnt + 4095) // 4096)
                    var idx = List[Int32](length=cnt, fill=-1)
                    var nfl = 0
                    for j in range(cnt):
                        if flag[j] != 0:
                            idx[j] = Int32(nfl); nfl += 1
                    if nfl > 0:
                        sd_blocks[rec_at[g] + 4] = Int32(len(sd_flat)); sd_fix.append(rec_at[g] + 4)
                        for j in range(cnt):
                            if flag[j] != 0:
                                sd_flat.append(Int32(j))
                        var cv12 = List[Float32](length=12 * nfl, fill=0)
                        var cp = cv12.unsafe_ptr(); var ip = idx.unsafe_ptr()
                        def corners(c: Int) {imm}:
                            for j in range(c * 4096, min(cnt, c * 4096 + 4096)):
                                var k = Int(ip[unsafe_offset=j])
                                if k < 0:
                                    continue
                                var q = sub_square_corners(hd, j)
                                cp[unsafe_offset=12 * k] = q[0].x; cp[unsafe_offset=12 * k + 1] = q[0].y; cp[unsafe_offset=12 * k + 2] = q[0].z
                                cp[unsafe_offset=12 * k + 3] = q[1].x; cp[unsafe_offset=12 * k + 4] = q[1].y; cp[unsafe_offset=12 * k + 5] = q[1].z
                                cp[unsafe_offset=12 * k + 6] = q[2].x; cp[unsafe_offset=12 * k + 7] = q[2].y; cp[unsafe_offset=12 * k + 8] = q[2].z
                                cp[unsafe_offset=12 * k + 9] = q[3].x; cp[unsafe_offset=12 * k + 10] = q[3].y; cp[unsafe_offset=12 * k + 11] = q[3].z
                                var o6 = 6 * (at + j)
                                for a in range(3):
                                    proc_bounds[unsafe_offset=o6 + a] = cp[unsafe_offset=12 * k + a]; proc_bounds[unsafe_offset=o6 + 3 + a] = cp[unsafe_offset=12 * k + a]
                        parallelize(corners, (cnt + 4095) // 4096)
                        flat_v[g] = cv12^
                        n_flat_total += nfl
                sd_at += cnt
        n_procs += n_sub
        if len(ms) == 0 and n_procs == 0:
            proc_bounds.unsafe_free()
            blas.append(Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()); sizes.append(0)
            continue
        var verts = unsafe_alloc[Pointer[Float32, MutUntrackedOrigin]](max(len(ms), 1))
        var tris = unsafe_alloc[Pointer[UInt32, MutUntrackedOrigin]](max(len(ms), 1))
        var n_verts = unsafe_alloc[Int64](max(len(ms), 1))
        var n_tris = unsafe_alloc[Int64](max(len(ms), 1))
        var cut = b >= n_base and pieces.mesh[b - n_base] >= 0
        for g in range(len(ms)):
            if b >= n_base and not _xert_in_piece(pieces, b - n_base, ms[g]):   # another piece's: an empty geometry keeps the ids
                verts[unsafe_offset=g] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
                tris[unsafe_offset=g] = Pointer[UInt32, MutUntrackedOrigin].unsafe_dangling()
                n_verts[unsafe_offset=g] = 0; n_tris[unsafe_offset=g] = 0
                continue
            var mesh = psc[unsafe_offset=0].meshes[unsafe_offset=ms[g]]
            var nv = Int(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=ms[g]])
            var n = Int(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=ms[g]])
            var t0 = pieces.lo[b - n_base] if cut else 0
            if cut:
                n = pieces.hi[b - n_base] - t0
            var nfl = len(flat_v[g]) // 12 if not cut else 0
            var v = unsafe_alloc[Float32](3 * max(nv + 4 * nfl, 1))
            for k in range(nv):
                var p = mesh_pos(mesh, k)
                v[unsafe_offset=3 * k] = p.x; v[unsafe_offset=3 * k + 1] = p.y; v[unsafe_offset=3 * k + 2] = p.z
            for k in range(12 * nfl):
                v[unsafe_offset=3 * nv + k] = flat_v[g][k]
            var t = unsafe_alloc[UInt32](3 * max(n + 2 * nfl, 1))
            for k in range(3 * n):
                t[unsafe_offset=k] = UInt32(mesh_vi(mesh, 3 * t0 + k))
            if _is_real_ptr(mesh.disp):   # a displaced triangle is a point here: its procedural box answers for it
                for k in range(n):
                    if mesh.disp[unsafe_offset=0].tris[unsafe_offset=t0 + k].ok():
                        t[unsafe_offset=3 * k + 1] = t[unsafe_offset=3 * k]; t[unsafe_offset=3 * k + 2] = t[unsafe_offset=3 * k]
            elif _is_real_ptr(mesh.patches) or _is_real_ptr(mesh.subdiv):   # so is a patch's stand-in triangle, and a subdivision cage
                for k in range(n):
                    t[unsafe_offset=3 * k + 1] = t[unsafe_offset=3 * k]; t[unsafe_offset=3 * k + 2] = t[unsafe_offset=3 * k]
            for k in range(nfl):   # (0,0) (1,0) (1,1), then (0,0) (1,1) (0,1) of the sub-square (xert.mojo maps them back)
                var c0 = UInt32(nv + 4 * k)
                t[unsafe_offset=3 * (n + 2 * k)] = c0; t[unsafe_offset=3 * (n + 2 * k) + 1] = c0 + 1; t[unsafe_offset=3 * (n + 2 * k) + 2] = c0 + 2
                t[unsafe_offset=3 * (n + 2 * k) + 3] = c0; t[unsafe_offset=3 * (n + 2 * k) + 4] = c0 + 2; t[unsafe_offset=3 * (n + 2 * k) + 5] = c0 + 3
            verts[unsafe_offset=g] = v; tris[unsafe_offset=g] = t
            n_verts[unsafe_offset=g] = Int64(nv + 4 * nfl); n_tris[unsafe_offset=g] = Int64(n + 2 * nfl)
        var size = Int64(0)
        var r = xert_build_blas_geoms(Int32(len(ms)), verts, n_verts, tris, n_tris, Int64(n_procs), proc_bounds,
                                      Pointer(to=size).unsafe_origin_cast[MutUntrackedOrigin](), bounds.unsafe_offset(6 * b))
        for g in range(len(ms)):
            if b < n_base or _xert_in_piece(pieces, b - n_base, ms[g]):
                verts[unsafe_offset=g].unsafe_free(); tris[unsafe_offset=g].unsafe_free()
        verts.unsafe_free(); tris.unsafe_free(); n_verts.unsafe_free(); n_tris.unsafe_free(); proc_bounds.unsafe_free()
        if Int(r) == 0:
            print("RT hardware: the Intel builder failed on structure", b, "of", n_blas)
            for q in range(len(blas)):
                if sizes[q] > 0: xert_free(blas[q])
            bounds.unsafe_free()
            return fail
        blas.append(r); sizes.append(Int(size))
    var sd_of = List[Bool](length=max(n_blas, 1), fill=False)
    for b in range(n_blas):
        var e = Int(sd_starts[b + 1]) if b + 1 < len(sd_starts) else len(sd_blocks)
        sd_of[b] = e > Int(sd_starts[b]) + 1
    var on_dev = _xert_placement(ctx, psc, pieces, sizes, align, mesh_host_kb, move_mesh, sd_of)
    var offsets = List[Int](length=max(n_blas, 1), fill=0)
    var dev_total = 0
    var host_total = 0
    for b in range(n_blas):
        var aligned = (sizes[b] + align - 1) // align * align
        if on_dev[b]:
            offsets[b] = dev_total; dev_total += aligned
        else:
            offsets[b] = host_total; host_total += aligned
    var blas_buf = dev_buf(ctx, dev_total + align)
    var blas_host = ctx.enqueue_create_host_buffer[DType.uint8](host_total + align)
    ctx.synchronize()
    var base = Int(UInt(Int(blas_buf.unsafe_ptr())) + UInt(align - 1)) & -align
    var host_base = Int(UInt(Int(blas_host.unsafe_ptr())) + UInt(align - 1)) & -align
    var addr = unsafe_alloc[UInt64](max(n_blas, 1))
    for b in range(n_blas):
        addr[unsafe_offset=b] = UInt64(0)
        if sizes[b] > 0:
            if on_dev[b]:
                ctx.enqueue_copy(blas_buf.create_sub_buffer[DType.uint8](base - Int(blas_buf.unsafe_ptr()) + offsets[b], sizes[b]), blas[b])
                addr[unsafe_offset=b] = UInt64(base + offsets[b])
            else:
                unsafe_memcpy(dest=Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=host_base + offsets[b]), src=blas[b], count=sizes[b])
                addr[unsafe_offset=b] = UInt64(host_base + offsets[b])
    ctx.synchronize()
    for b in range(n_blas):
        if sizes[b] > 0: xert_free(blas[b])
    # Instances store world-to-object rows; the builder takes object-to-world columns.
    var n_inst = ni + n_ord + len(pieces.entry_rec)
    var xf = unsafe_alloc[Float32](12 * max(n_inst, 1))
    var blas_of = unsafe_alloc[Int32](max(n_inst, 1))
    for k in range(ni):
        var ins = psc[unsafe_offset=0].instances[unsafe_offset=k]
        var a00 = Float64(ins.c0x); var a01 = Float64(ins.c1x); var a02 = Float64(ins.c2x)
        var a10 = Float64(ins.c0y); var a11 = Float64(ins.c1y); var a12 = Float64(ins.c2y)
        var a20 = Float64(ins.c0z); var a21 = Float64(ins.c1z); var a22 = Float64(ins.c2z)
        var i00 = a11 * a22 - a12 * a21; var i01 = a02 * a21 - a01 * a22; var i02 = a01 * a12 - a02 * a11
        var i10 = a12 * a20 - a10 * a22; var i11 = a00 * a22 - a02 * a20; var i12 = a02 * a10 - a00 * a12
        var i20 = a10 * a21 - a11 * a20; var i21 = a01 * a20 - a00 * a21; var i22 = a00 * a11 - a01 * a10
        var inv_det = 1.0 / (a00 * i00 + a01 * i10 + a02 * i20)
        var tx = Float64(ins.c3x); var ty = Float64(ins.c3y); var tz = Float64(ins.c3z)
        var m: List[Float64] = [i00, i10, i20, i01, i11, i21, i02, i12, i22,
                                -(i00 * tx + i01 * ty + i02 * tz), -(i10 * tx + i11 * ty + i12 * tz), -(i20 * tx + i21 * ty + i22 * tz)]
        for q in range(12):
            xf[unsafe_offset=12 * k + q] = Float32(m[q] * inv_det)
        var bk = Int(ins.blasIdx)
        blas_of[unsafe_offset=k] = Int32(bk) if bk >= 0 and bk < n_blas and sizes[bk] > 0 else Int32(-1)
    for c in range(n_ord):
        for q in range(12):
            xf[unsafe_offset=12 * (ni + c) + q] = Float32(1) if q == 0 or q == 4 or q == 8 else Float32(0)
        blas_of[unsafe_offset=ni + c] = Int32(nt + c) if sizes[nt + c] > 0 else Int32(-1)
    for j in range(len(pieces.entry_rec)):
        var u = ni + n_ord + j
        var p = n_base + pieces.entry_piece[j]
        for q in range(12):
            xf[unsafe_offset=12 * u + q] = xf[unsafe_offset=12 * Int(pieces.entry_rec[j]) + q]
        blas_of[unsafe_offset=u] = Int32(p) if sizes[p] > 0 else Int32(-1)
    var mv = psc[unsafe_offset=0].motion_table()
    for j in range(Int(mv.n_moving)):   # moving instances are traced in software after the hardware (hw_motion_pass)
        blas_of[unsafe_offset=Int(mv.moving[unsafe_offset=j])] = Int32(-1)
    for j in range(len(pieces.entry_rec)):
        var rec = Int(pieces.entry_rec[j])
        if rec < ni and mv.count > Int32(0) and mv.index[unsafe_offset=rec] >= Int32(0):
            blas_of[unsafe_offset=ni + n_ord + j] = Int32(-1)
    var tlas_size = Int64(0)
    var tlas = xert_build_tlas(Int64(n_inst), xf, blas_of, addr, bounds, Pointer(to=tlas_size).unsafe_origin_cast[MutUntrackedOrigin]())
    xf.unsafe_free(); addr.unsafe_free(); bounds.unsafe_free()
    sd_starts.append(Int32(len(sd_blocks)))
    if sd_total > 0:
        var tab = xert_sd_header()
        for b in range(len(sd_starts)):
            tab.append(Int32(len(sd_starts)) + sd_starts[b])
        var flat_at = Int32(len(sd_starts) + len(sd_blocks))
        for i in sd_fix:
            sd_blocks[i] += flat_at
        for x in sd_blocks:
            tab.append(x)
        for x in sd_flat:
            tab.append(x)
        var sd_buf = dev_buf(ctx, 4 * len(tab))
        ctx.enqueue_copy(sd_buf, tab.unsafe_ptr().unsafe_bitcast[UInt8]())
        ctx.synchronize()
        xert_set_subdiv(UInt64(Int(sd_buf.unsafe_ptr()) + 4 * XERT_SD_HEADER))
        print("RT hardware (Intel): displaced subdivision meshes,", sd_total, "sub-squares,", n_flat_total, "of them as triangles")
        bufs.append(sd_buf^)
    else:
        xert_set_subdiv(0)
    if len(leaves) > 0 or sd_total > 0:
        var leaf_buf = dev_buf(ctx, max(len(leaves), 1) * size_of[PrimId]())
        if len(leaves) > 0:
            ctx.enqueue_copy(leaf_buf, leaves.unsafe_ptr().unsafe_bitcast[UInt8]())
        var base_buf = dev_buf(ctx, 4 * len(leaf_base))
        ctx.enqueue_copy(base_buf, leaf_base.unsafe_ptr().unsafe_bitcast[UInt8]())
        var inst_buf = dev_buf(ctx, 4 * max(n_inst, 1))
        ctx.enqueue_copy(inst_buf, blas_of.unsafe_bitcast[UInt8]())
        ctx.synchronize()
        xert_set_procs(UInt64(curves), UInt64(Int(leaf_buf.unsafe_ptr())), UInt64(Int(base_buf.unsafe_ptr())), UInt64(Int(inst_buf.unsafe_ptr())),
                        UInt64(materials), UInt64(meshes))
        print("RT hardware (Intel): procedural primitives in the structures,", len(leaves), "leaves")
        bufs.append(leaf_buf^); bufs.append(base_buf^); bufs.append(inst_buf^)
    else:
        xert_set_procs(0, 0, 0, 0, 0, 0)
    blas_of.unsafe_free()
    var piece_tab = List[Int32]()
    for j in range(len(pieces.entry_rec)):
        piece_tab.append(pieces.entry_rec[j]); piece_tab.append(Int32(pieces.lo[pieces.entry_piece[j]]))
    var piece_buf = dev_buf(ctx, 4 * max(len(piece_tab), 1))
    if len(piece_tab) > 0:
        ctx.enqueue_copy(piece_buf, piece_tab.unsafe_ptr().unsafe_bitcast[UInt8]())
        ctx.synchronize()
    xert_set_pieces(UInt64(Int(piece_buf.unsafe_ptr())), Int64(ni + n_ord))
    bufs.append(piece_buf^)
    if Int(tlas) == 0:
        print("RT hardware: the Intel builder failed on the instances")
        return fail
    var tlas_buf = dev_buf(ctx, Int(tlas_size) + align)
    var tbase = Int(UInt(Int(tlas_buf.unsafe_ptr())) + UInt(align - 1)) & -align
    ctx.enqueue_copy(tlas_buf.create_sub_buffer[DType.uint8](tbase - Int(tlas_buf.unsafe_ptr()), Int(tlas_size)), tlas)
    if len(ord_curves) > 0:
        ord.append(Int32(-1))
    var ord_buf = dev_buf(ctx, 4 * max(n_ord, 1))
    if n_ord > 0:
        ctx.enqueue_copy(ord_buf, ord.unsafe_ptr().unsafe_bitcast[UInt8]())
    ctx.synchronize()
    xert_free(tlas)
    print("RT hardware (Intel): structures", dev_total // 1048576, "MiB on the device,", host_total // 1048576, "MiB in host memory, instances",
          Int(tlas_size) // 1048576, "MiB")
    var heat_path = xert_heat_path()
    if heat_path != "" and (not exists(heat_path) or getsize(heat_path) != 4 * n_inst):    # none yet, or another scene's
        var heat_buf = dev_buf(ctx, 4 * n_inst)
        ctx.enqueue_memset(heat_buf, UInt8(0))
        ctx.synchronize()
        xert_set_heat(UInt64(Int(heat_buf.unsafe_ptr())), Int64(n_inst))
        bufs.append(heat_buf^)
    var ord_addr = UInt64(Int(ord_buf.unsafe_ptr()))
    bufs.append(blas_buf^); bufs.append(tlas_buf^); bufs.append(ord_buf^)
    host_bufs.append(blas_host^)
    return (UInt64(tbase), Int64(ni) if n_ord > 0 else Int64(-1), ord_addr)


def _has_displacement(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]) -> Bool:
    for mi in range(Int(psc[unsafe_offset=0].mesh_count)):
        if _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=mi].disp) or _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=mi].patches) \
                or _is_real_ptr(psc[unsafe_offset=0].meshes[unsafe_offset=mi].subdiv):
            return True
    return False


def _rt_wavefront_setup(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], max_rays: Int) raises -> _RtBufs:
    var b = _RtBufs()
    var xe = xert_alignment() > 0
    if not xe and _has_displacement(psc):   # only the Intel structures hold displaced triangles (as procedural boxes)
        print("RT hardware: off, the scene has displaced shapes or Bezier patches")
        return b^
    var xe_scene = (UInt64(0), Int64(-1), UInt64(0))
    if xe:
        var sd = handle[].scene_descriptor()
        var move_mesh = List[Bool]()
        xe_scene = _xert_attach(handle[].ctx, psc, Int(sd.curves), Int(sd.materials), Int(sd.meshes), handle[].meshes.host_kb, move_mesh, b.xert, b.xert_host)
        if xe_scene[0] == 0:
            return b^
        var moved = handle[].meshes.move_to_device(handle[].ctx, psc[], move_mesh)
        if moved > 0:
            print("RT hardware (Intel): mesh arrays moved to the card,", moved // 1048576, "MiB")
        _gpu_free_log("RT attach")
    else:
        var rt_merged = _rtcore_merge(psc)
        if not (rt_merged.valid or _rtcore_native_wanted(psc)):
            rt_merged.release()
            return b^
        var rt_hw = _rtcore_attach_own(rt_merged) if rt_merged.valid else _rtcore_attach_own_native(psc)
        rt_merged.release()
        if Int(rt_hw) == 0:
            return b^
        _share_instances(handle, rt_hw, psc)
        rtcore_set_active(rt_hw)
    if not (xe and xert_proc_table(1) != UInt64(0)):     # Intel traces the curves in its structures
        _rt_curve_clusters(handle, psc)
    var light_kinds = Int(psc[unsafe_offset=0].area_light_count > Int32(0)) + Int(psc[unsafe_offset=0].infinite_count > Int32(0)) + Int(psc[unsafe_offset=0].distant_count > Int32(0)) + Int(psc[unsafe_offset=0].point_count > Int32(0))
    var rt_pruned = env_on["GONZALES_RT_PRUNE"]() and psc[unsafe_offset=0].instance_count > Int32(0)
    var usable_slots = 2 if (light_kinds >= 2 or rt_pruned) else 1
    var shadow = Int32(0) if env_on["GONZALES_RTCORE_NOSHADOW"]() else Int32(usable_slots)
    var alpha = Int32(1) if _scene_has_alpha(psc) else Int32(0)
    if xe:
        xert_set_scene(xe_scene[0], xe_scene[1], xe_scene[2], Int64(psc[unsafe_offset=0].mesh_count), shadow, alpha)
    else:
        rtcore_set_shadow(shadow)
        rtcore_set_alpha(alpha)
    var n_meshes = Int(psc[unsafe_offset=0].mesh_count)
    b.rays = dev_buf[DType.float32](handle[].ctx, max_rays * 8)
    b.results = dev_buf[DType.float32](handle[].ctx, max_rays * 8)
    var light_info = _build_mesh_light_info(psc)
    var mmi_buf = dev_buf(handle[].ctx, max(n_meshes, 1) * size_of[Int64]())
    handle[].ctx.enqueue_copy(mmi_buf, light_info[0].unsafe_bitcast[UInt8]())
    var mai_buf = dev_buf(handle[].ctx, max(n_meshes, 1) * size_of[Int32]())
    handle[].ctx.enqueue_copy(mai_buf, light_info[1].unsafe_bitcast[UInt8]())
    handle[].ctx.synchronize()
    b.mesh_material_idx = mmi_buf^
    b.mesh_al_idx = mai_buf^
    light_info[0].unsafe_free(); light_info[1].unsafe_free()
    var n_inst = Int(psc[unsafe_offset=0].instance_count)
    if n_inst > 0:
        var ibm_buf = dev_buf(handle[].ctx, n_inst * size_of[Int32]())
        with ibm_buf.map_to_host() as h3:
            var dst3 = h3.unsafe_ptr().unsafe_bitcast[Int32]()
            for k in range(n_inst):
                var tk = Int(psc[unsafe_offset=0].instances[unsafe_offset=k].blasIdx)
                dst3[unsafe_offset=k] = psc[unsafe_offset=0].template_mesh_start[unsafe_offset=tk] if tk < Int(psc[unsafe_offset=0].blas_count) else Int32(0)
        b.instance_base_mesh = ibm_buf^
    b.n_meshes = n_meshes
    b.on = True
    _gpu_free_log("RT wavefront")
    return b^


# --bake: parse the scene (writing GONZALES_SCENE_CACHE) and build the RT structures (writing GONZALES_RT_CACHE or the
# scene cache's .rt) on every core, without a GPU or a window, so that a later start only reads files.
def bake_scene(path: Pointer[UInt8, MutUntrackedOrigin], verbose: Bool):
    if not env_on["GONZALES_SCENE_CACHE"]():
        print("--bake: set GONZALES_SCENE_CACHE=<file> to say where the caches go")
        return
    var t0 = perf_counter_ns()
    var psc = mojo_parse_scene_any(path, verbose)
    if not _is_real_ptr[ParsedScene_Mojo](psc):
        print("--bake: the scene did not parse")
        return
    print("--bake: scene parsed, cached in", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
    if env_on["GONZALES_RTCORE"]() and _rtcore_native_wanted(psc):
        _ = _rtcore_attach_own_native(psc, True)
        print("--bake: done in", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
    else:
        print("--bake: no RT structures to build (use --rt-hardware on a scene with instances)")


def debug_trace_pixel(
    path: Pointer[UInt8, MutUntrackedOrigin],
    px: Int32, py: Int32,
    override_w: Int32 = Int32(0), override_h: Int32 = Int32(0),
):
    """Trace the centre ray of one pixel and print the path bounce-by-bounce
    (hit mesh/material/normal/t, dielectric entering/eta/Fresnel decision,
    envmap lookup). For comparing against `pbrt --pixelmaterial`."""
    from gonzales.scene.accel.bvh import traverse_bvh2_core, test_spheres, any_hit_bvh2_core, _equal_area_sphere_to_square
    from gonzales.core.geometry import cross
    from gonzales.scene.shapes.primitives import Intersection
    from gonzales.transport.bxdf import dielectric_interface
    from gonzales.scene.shapes.geom_normal import _geom_normal

    var psc = mojo_parse_scene_any(path)
    if not _is_real_ptr[ParsedScene_Mojo](psc):
        print("parse failed"); return

    # --pixel used to ALWAYS trace against the scene's native resolution,
    # silently ignoring --width/--height/--resolution -- so a coordinate
    # meant for a downscaled render (e.g. "the pixel at 200,68 in a
    # --width 400 image") actually probed a completely different point in
    # the full-resolution frame, with no warning. Same missing-dimension
    # derivation as parse_and_render/render_interactive.
    if override_w > 0 or override_h > 0:
        var eff_w = override_w
        var eff_h = override_h
        if eff_w <= 0:
            eff_w = Int32(Int(eff_h) * Int(psc[unsafe_offset=0].film_w) / max(Int(psc[unsafe_offset=0].film_h), 1))
        if eff_h <= 0:
            eff_h = Int32(Int(eff_w) * Int(psc[unsafe_offset=0].film_h) / max(Int(psc[unsafe_offset=0].film_w), 1))
        resize_film(psc, eff_w, eff_h)
    if px >= psc[unsafe_offset=0].film_w or py >= psc[unsafe_offset=0].film_h:
        print("--pixel", px, py, "is outside the", psc[unsafe_offset=0].film_w, "x", psc[unsafe_offset=0].film_h,
              "frame being traced -- pass --width/--height/--resolution to match your render")
        return

    # Centre ray (no jitter): raster_to_camera then camera_to_world rotation.
    var r2c = psc[unsafe_offset=0].raster_to_camera
    var c2w = psc[unsafe_offset=0].camera_to_world
    var fX = Float32(px) + Float32(0.5)
    var fY = Float32(py) + Float32(0.5)
    var (dir1, org1, _cl1) = camera_ray_from_film_xy(fX, fY, r2c, c2w)
    # Decomposed to scalars for the bounce loop below, which pre-dates
    # camera_ray_from_film_xy and hand-rolls dot/reflect/refract in every
    # material branch rather than using Point3f/Vec3f's own operators
    # (__add__, __sub__, dot() all already exist -- see geometry.mojo). That
    # is real duplication too, just not this commit's: it is 250 lines with
    # several material branches, no automated coverage (a debug tool reached
    # only via --pixel), and a transcription slip in the middle of a
    # reflect/refract branch would have nothing to catch it. Left alone here
    # rather than risked inline; worth its own pass.
    var ox = org1.x; var oy = org1.y; var oz = org1.z
    var dx = dir1.x; var dy = dir1.y; var dz = dir1.z
    print("PIXEL", px, py, "ray.o", org1, "ray.d", dir1)

    var inter = unsafe_alloc[Intersection](1)
    var current_ior = Float32(1.0)   # mirrors PathState.current_dielectric_ior
    var previous_ior = Float32(1.0)  # mirrors PathState.previous_dielectric_ior
    for bounce in range(20):
        var ray = Ray(Point3f(ox, oy, oz), Vec3f(dx, dy, dz))
        inter[unsafe_offset=0].hit = Int8(0)
        traverse_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, ray, Float32(1.0e38), inter,
                            psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances, motion=MotionTable.none())
        if psc[unsafe_offset=0].sphere_count > 0:
            test_spheres(psc[unsafe_offset=0].spheres, Int(psc[unsafe_offset=0].sphere_count), ray, inter, motion=MotionTable.none())
        if inter[unsafe_offset=0].hit == Int8(0):
            # envmap miss
            if psc[unsafe_offset=0].infinite_count > 0:
                var il = psc[unsafe_offset=0].infinite_lights[unsafe_offset=0]
                var ldir = Mat4.load(il.world_to_light) * Vec3f(dx, dy, dz)
                var uv = _equal_area_sphere_to_square(ldir.x, ldir.y, ldir.z)
                var rgb_str = String("(no pixels)")
                if _is_real_ptr(il.pixels_ptr) and il.cdf_w > Int32(0):
                    var iw = Int(il.cdf_w); var ih = Int(il.cdf_h)
                    var pxe = Int(max(Float32(0), min(Float32(iw-1), uv[0]*Float32(iw))))
                    var pye = Int(max(Float32(0), min(Float32(ih-1), uv[1]*Float32(ih))))
                    var rr = il.pixels_ptr[unsafe_offset=(pye*iw+pxe)*3+0]
                    var gg = il.pixels_ptr[unsafe_offset=(pye*iw+pxe)*3+1]
                    var bb = il.pixels_ptr[unsafe_offset=(pye*iw+pxe)*3+2]
                    rgb_str = String(rr) + " " + String(gg) + " " + String(bb)
                print("  bounce", bounce, "MISS -> envmap localdir", ldir, "uv", uv, "rgb", rgb_str)
            else:
                print("  bounce", bounce, "MISS (no envmap)")
            break

        # Identify primitive + material. `type == 4` is an ANALYTIC SPHERE and
        # has no mesh at all -- its id1 indexes psc[0].spheres, not
        # psc[0].meshes. Taking the triangle path for it indexed `meshes` with
        # a sphere's id2 and segfaulted, which is why --pixel died on any
        # scene containing a Shape "sphere" (test_spheres above makes such
        # hits reachable here). Same primId-type dispatch every other consumer
        # already does -- see gpu.mojo's medium-interface kernel,
        # rendering.mojo's CPU medium loop, and bdpt_*.mojo's
        # _visible_transmittance, which had this exact bug.
        var mat = psc[unsafe_offset=0].materials[unsafe_offset=Int(inter[unsafe_offset=0].primId.materialIndex)]
        var hx = ox + dx*inter[unsafe_offset=0].tHit; var hy = oy + dy*inter[unsafe_offset=0].tHit; var hz = oz + dz*inter[unsafe_offset=0].tHit
        # Geometry via the SAME resolver the renderer uses (spheres,
        # instance transforms and all) -- this used to re-derive the
        # triangle normal inline, which is how it went stale twice.
        var mesh_idx = inter[unsafe_offset=0].primId.triangle()[0]
        var gn_v = _geom_normal(inter[unsafe_offset=0], psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].instances, psc[unsafe_offset=0].spheres,
                               Vec3f(hx, hy, hz), motion=MotionTable.none())
        var gnx = gn_v.x; var gny = gn_v.y; var gnz = gn_v.z
        if mesh_idx >= 0:
            print("  bounce", bounce, "HIT mesh", mesh_idx, "matType", Int(mat.type), "t", inter[unsafe_offset=0].tHit, "p", hx, hy, hz, "gN", gnx, gny, gnz)
        else:
            print("  bounce", bounce, "HIT sphere", Int(inter[unsafe_offset=0].primId.id1), "matType", Int(mat.type), "t", inter[unsafe_offset=0].tHit, "p", hx, hy, hz, "gN", gnx, gny, gnz)

        if Int(mat.type) == 4:
            # Dielectric — mirror shade_dielectric's decision (no RNG: report Fresnel, follow transmit)
            var ior = mat.albedo.r
            var di = dielectric_interface(Vec3f(gnx, gny, gnz), Vec3f(dx, dy, dz), ior,
                                          bounce == 0, current_ior, previous_ior)
            var entering = di.entering
            var nx = di.normal.x; var ny = di.normal.y; var nz = di.normal.z
            var eta = di.eta
            var cos_i = di.cos_i
            var sin2t = di.sin2_t
            var tir = di.tir
            var fres = di.fresnel
            print("        DIELECTRIC entering", Int(entering), "current_ior", current_ior, "surface_ior", ior, "eta", eta, "cos_i", cos_i, "fresnel", fres, "tir", Int(tir))
            # Probe the REFLECTED ray's envmap value (the bright contribution).
            var rcos = dx*nx + dy*ny + dz*nz
            var rfx = dx - nx*Float32(2.0)*rcos
            var rfy = dy - ny*Float32(2.0)*rcos
            var rfz = dz - nz*Float32(2.0)*rcos
            var rfl = _dbg_vlen(rfx, rfy, rfz)
            if rfl > Float32(0.0): rfx /= rfl; rfy /= rfl; rfz /= rfl
            var rray = Ray(Point3f(hx+nx*Float32(0.001), hy+ny*Float32(0.001), hz+nz*Float32(0.001)), Vec3f(rfx, rfy, rfz))
            var rint = unsafe_alloc[Intersection](1); rint[unsafe_offset=0].hit = Int8(0)
            traverse_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, rray, Float32(1.0e38), rint,
                                psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances, motion=MotionTable.none())
            if rint[unsafe_offset=0].hit == Int8(0) and psc[unsafe_offset=0].infinite_count > 0:
                var il2 = psc[unsafe_offset=0].infinite_lights[unsafe_offset=0]
                var w2 = il2.world_to_light
                var l2x = w2[unsafe_offset=0]*rfx + w2[unsafe_offset=4]*rfy + w2[unsafe_offset=8]*rfz
                var l2y = w2[unsafe_offset=1]*rfx + w2[unsafe_offset=5]*rfy + w2[unsafe_offset=9]*rfz
                var l2z = w2[unsafe_offset=2]*rfx + w2[unsafe_offset=6]*rfy + w2[unsafe_offset=10]*rfz
                var uv2 = _equal_area_sphere_to_square(l2x, l2y, l2z)
                var rs = String("")
                if _is_real_ptr(il2.pixels_ptr) and il2.cdf_w > Int32(0):
                    var iw2 = Int(il2.cdf_w); var ih2 = Int(il2.cdf_h)
                    var ax = Int(max(Float32(0), min(Float32(iw2-1), uv2[0]*Float32(iw2))))
                    var ay = Int(max(Float32(0), min(Float32(ih2-1), uv2[1]*Float32(ih2))))
                    rs = String(il2.pixels_ptr[unsafe_offset=(ay*iw2+ax)*3+0]) + " " + String(il2.pixels_ptr[unsafe_offset=(ay*iw2+ax)*3+1]) + " " + String(il2.pixels_ptr[unsafe_offset=(ay*iw2+ax)*3+2])
                print("        REFLECT dir", rfx, rfy, rfz, "-> envmap uv", uv2[0], uv2[1], "rgb", rs)
            else:
                print("        REFLECT dir", rfx, rfy, rfz, "-> hits mesh (occluded), matType", Int(psc[unsafe_offset=0].materials[unsafe_offset=Int(rint[unsafe_offset=0].primId.materialIndex)].type) if rint[unsafe_offset=0].hit != Int8(0) else -1)
            rint.unsafe_free()
            # Follow transmit branch (what pbrt did) if possible, else reflect
            if tir:
                var rl = dx*nx + dy*ny + dz*nz
                dx = dx - nx*Float32(2.0)*rl; dy = dy - ny*Float32(2.0)*rl; dz = dz - nz*Float32(2.0)*rl
                ox = hx + nx*Float32(0.0001); oy = hy + ny*Float32(0.0001); oz = hz + nz*Float32(0.0001)
                print("        -> REFLECT (TIR)")
            else:
                var cos_t = sqrt(Float32(1.0) - sin2t)
                dx = dx*eta + nx*(eta*cos_i - cos_t); dy = dy*eta + ny*(eta*cos_i - cos_t); dz = dz*eta + nz*(eta*cos_i - cos_t)
                var nl = _dbg_vlen(dx,dy,dz)
                if nl > Float32(0.0): dx /= nl; dy /= nl; dz /= nl
                ox = hx - nx*Float32(0.0001); oy = hy - ny*Float32(0.0001); oz = hz - nz*Float32(0.0001)
                var new_current_ior = ior if entering else previous_ior
                var new_previous_ior = current_ior if entering else Float32(1.0)
                current_ior = new_current_ior
                previous_ior = new_previous_ior
                print("        -> TRANSMIT dir", dx, dy, dz, "new current_ior", current_ior, "new previous_ior", previous_ior)
        elif Int(mat.type) == 5:
            # CoatedDiffuse — mirror reflection off the coat only (ignore roughness/
            # transmit-into-base for this probe; just checking what the coat's
            # specular-ish lobe geometrically faces).
            var facing5 = (dx*gnx + dy*gny + dz*gnz) < Float32(0.0)
            var nx5 = gnx if facing5 else -gnx
            var ny5 = gny if facing5 else -gny
            var nz5 = gnz if facing5 else -gnz
            var rcos5 = dx*nx5 + dy*ny5 + dz*nz5
            var rfx5 = dx - nx5*Float32(2.0)*rcos5
            var rfy5 = dy - ny5*Float32(2.0)*rcos5
            var rfz5 = dz - nz5*Float32(2.0)*rcos5
            var rfl5 = _dbg_vlen(rfx5, rfy5, rfz5)
            if rfl5 > Float32(0.0): rfx5 /= rfl5; rfy5 /= rfl5; rfz5 /= rfl5
            var rray5 = Ray(Point3f(hx+nx5*Float32(0.001), hy+ny5*Float32(0.001), hz+nz5*Float32(0.001)), Vec3f(rfx5, rfy5, rfz5))
            var rint5 = unsafe_alloc[Intersection](1); rint5[unsafe_offset=0].hit = Int8(0)
            traverse_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, rray5, Float32(1.0e38), rint5,
                                psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances, motion=MotionTable.none())
            if rint5[unsafe_offset=0].hit == Int8(0):
                print("        COAT REFLECT dir", rfx5, rfy5, rfz5, "-> MISS (no envmap in this scene)")
            else:
                var ptype5 = Int(rint5[unsafe_offset=0].primId.type)
                var pmatidx5 = Int(rint5[unsafe_offset=0].primId.materialIndex)
                print("        COAT REFLECT dir", rfx5, rfy5, rfz5, "-> hit primType", ptype5, "matType", Int(psc[unsafe_offset=0].materials[unsafe_offset=pmatidx5].type), "matIdx", pmatidx5, "t", rint5[unsafe_offset=0].tHit)
            rint5.unsafe_free()
            ox = hx+nx5*Float32(0.0001); oy = hy+ny5*Float32(0.0001); oz = hz+nz5*Float32(0.0001)
            dx = rfx5; dy = rfy5; dz = rfz5
            print("        -> FOLLOW coat reflection (probe, ignores roughness)")
        elif Int(mat.type) == 3:
            # Conductor — mirror reflection only (ignore roughness for this probe).
            var facing3 = (dx*gnx + dy*gny + dz*gnz) < Float32(0.0)
            var nx3 = gnx if facing3 else -gnx
            var ny3 = gny if facing3 else -gny
            var nz3 = gnz if facing3 else -gnz
            var rcos3 = dx*nx3 + dy*ny3 + dz*nz3
            var rfx3 = dx - nx3*Float32(2.0)*rcos3
            var rfy3 = dy - ny3*Float32(2.0)*rcos3
            var rfz3 = dz - nz3*Float32(2.0)*rcos3
            var rfl3 = _dbg_vlen(rfx3, rfy3, rfz3)
            if rfl3 > Float32(0.0): rfx3 /= rfl3; rfy3 /= rfl3; rfz3 /= rfl3
            var rray3 = Ray(Point3f(hx+nx3*Float32(0.001), hy+ny3*Float32(0.001), hz+nz3*Float32(0.001)), Vec3f(rfx3, rfy3, rfz3))
            var rint3 = unsafe_alloc[Intersection](1); rint3[unsafe_offset=0].hit = Int8(0)
            traverse_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, rray3, Float32(1.0e38), rint3,
                                psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances, motion=MotionTable.none())
            if rint3[unsafe_offset=0].hit == Int8(0):
                print("        REFLECT dir", rfx3, rfy3, rfz3, "-> MISS (no envmap in this scene)")
            else:
                var ptype3 = Int(rint3[unsafe_offset=0].primId.type)
                var pmatidx3 = Int(rint3[unsafe_offset=0].primId.materialIndex)
                print("        REFLECT dir", rfx3, rfy3, rfz3, "-> hit primType", ptype3, "matType", Int(psc[unsafe_offset=0].materials[unsafe_offset=pmatidx3].type), "matIdx", pmatidx3, "t", rint3[unsafe_offset=0].tHit)
            rint3.unsafe_free()
            ox = hx+nx3*Float32(0.0001); oy = hy+ny3*Float32(0.0001); oz = hz+nz3*Float32(0.0001)
            dx = rfx3; dy = rfy3; dz = rfz3
            print("        -> FOLLOW conductor reflection (probe, ignores roughness)")
        elif Int(mat.type) == 1:
            # Diffuse — occlusion probe toward every light in the scene, offset
            # along the geometric normal like a real shadow ray would be.
            var ox1 = hx + gnx*Float32(0.0001)
            var oy1 = hy + gny*Float32(0.0001)
            var oz1 = hz + gnz*Float32(0.0001)
            for dli in range(Int(psc[unsafe_offset=0].distant_count)):
                var dl = psc[unsafe_offset=0].distant_lights[unsafe_offset=dli]
                var ldx = -dl.direction.x; var ldy = -dl.direction.y; var ldz = -dl.direction.z
                var cos_s = gnx*ldx + gny*ldy + gnz*ldz
                var sray = Ray(Point3f(ox1, oy1, oz1), Vec3f(ldx, ldy, ldz))
                var occluded = any_hit_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, sray, Float32(2000.0),
                                                  psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances,
                                                  psc[unsafe_offset=0].spheres, Int(psc[unsafe_offset=0].sphere_count), motion=MotionTable.none())
                print("        DISTANT", dli, "dir", ldx, ldy, ldz, "cos_s", cos_s, "occluded", Int(occluded))
            for ali in range(Int(psc[unsafe_offset=0].area_light_count)):
                var al = psc[unsafe_offset=0].area_lights[unsafe_offset=ali]
                var almesh = psc[unsafe_offset=0].meshes[unsafe_offset=Int(al.meshIdx)]
                # Centroid of the light's first triangle — coarse but enough to
                # tell whether shadow rays toward this light are ever blocked.
                var lv0 = Int(almesh.vertexIndices[unsafe_offset=0]); var lv1 = Int(almesh.vertexIndices[unsafe_offset=1]); var lv2 = Int(almesh.vertexIndices[unsafe_offset=2])
                var lcx = (almesh.points[unsafe_offset=lv0*4]   + almesh.points[unsafe_offset=lv1*4]   + almesh.points[unsafe_offset=lv2*4])   / Float32(3.0)
                var lcy = (almesh.points[unsafe_offset=lv0*4+1] + almesh.points[unsafe_offset=lv1*4+1] + almesh.points[unsafe_offset=lv2*4+1]) / Float32(3.0)
                var lcz = (almesh.points[unsafe_offset=lv0*4+2] + almesh.points[unsafe_offset=lv1*4+2] + almesh.points[unsafe_offset=lv2*4+2]) / Float32(3.0)
                var tlx = lcx - ox1; var tly = lcy - oy1; var tlz = lcz - oz1
                var tdist = _dbg_vlen(tlx, tly, tlz)
                if tdist > Float32(0.0):
                    tlx /= tdist; tly /= tdist; tlz /= tdist
                var cos_sa = gnx*tlx + gny*tly + gnz*tlz
                var sray2 = Ray(Point3f(ox1, oy1, oz1), Vec3f(tlx, tly, tlz))
                var occluded2 = any_hit_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, sray2, tdist * Float32(0.999),
                                                   psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances,
                                                   psc[unsafe_offset=0].spheres, Int(psc[unsafe_offset=0].sphere_count), motion=MotionTable.none())
                print("        AREA", ali, "centroid", lcx, lcy, lcz, "dist", tdist, "cos_s", cos_sa, "occluded", Int(occluded2))
            print("        STOP (diffuse probe only, not following further)")
            break
        else:
            print("        STOP (non-glass material)")
            break
    inter.unsafe_free()
    mojo_parsed_free(psc)


def debug_render_vulkanrt(
    path: Pointer[UInt8, MutUntrackedOrigin],
    verbose: Bool = False,
):
    """Task #162 step 4: build a real Vulkan RT scene from the parsed
    scene's own triangle meshes, batch-trace one primary ray per pixel
    through hardware ray tracing (one vulkanrt_trace_rays dispatch for the
    whole image), cross-check every pixel's hit/miss and hit distance
    against the CPU software BVH tracing the identical ray, and write a
    simple N.V-shaded visibility image from the Vulkan RT result to
    vulkanrt_debug.exr.

    Scope: triangle geometry only (spheres/curves are never uploaded to
    the Vulkan scene, matching vulkanrt_build_scene's own scope) and no
    object instancing (Instance placements are not applied -- an
    ObjectInstance template's mesh would appear once at its raw local-space
    location instead of at each placed instance's transform). Scenes using
    either feature will show real disagreement in the printed CPU-vs-GPU
    stats below -- an honest, known limitation of this validation pass,
    not a bug to chase; see project_vulkan_rt_backend memory."""
    from gonzales.scene.accel.bvh import traverse_bvh2_core
    from gonzales.scene.shapes.primitives import Intersection
    from gonzales.scene.accel.vulkanrt import vulkanrt_build_scene, vulkanrt_trace_rays, vulkanrt_destroy_scene
    from std.math import abs

    var psc = mojo_parse_scene_any(path, verbose)
    if not _is_real_ptr[ParsedScene_Mojo](psc):
        print("parse failed"); return

    var w = Int(psc[unsafe_offset=0].film_w)
    var h = Int(psc[unsafe_offset=0].film_h)
    var n_meshes = Int(psc[unsafe_offset=0].mesh_count)
    if n_meshes == 0:
        print("Scene has no triangle meshes -- nothing for Vulkan RT to trace.")
        mojo_parsed_free(psc)
        return
    if psc[unsafe_offset=0].instance_count > Int32(0):
        print("WARNING: scene uses ObjectInstance -- the Vulkan RT scene will be missing instanced geometry placements (see project_vulkan_rt_backend memory)")

    # Build the Vulkan RT scene directly from the parsed meshes -- points/
    # vertexIndices pointers passed through as-is (vulkanrt.h's
    # VulkanRtMesh is a field-for-field mirror of TriangleMesh).
    var vmeshes = unsafe_alloc[TriangleMesh](n_meshes)
    var point_counts = unsafe_alloc[Int64](n_meshes)
    var vidx_counts = unsafe_alloc[Int64](n_meshes)
    for i in range(n_meshes):
        vmeshes[unsafe_offset=i] = psc[unsafe_offset=0].meshes[unsafe_offset=i]
        point_counts[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=i])
        vidx_counts[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]) * 3

    var scene = vulkanrt_build_scene(vmeshes, Int64(n_meshes), point_counts, vidx_counts)
    if Int(scene) == 0:
        print("vulkanrt_build_scene FAILED -- see stderr for diagnostics")
        vmeshes.unsafe_free(); point_counts.unsafe_free(); vidx_counts.unsafe_free()
        mojo_parsed_free(psc)
        return

    # One centre-ray (no AA jitter) per pixel, same raster_to_camera /
    # camera_to_world math as debug_trace_pixel above -- packed straight
    # into vulkanrt_trace_rays's flat 8-floats-per-ray layout.
    var n_pix = w * h
    var rays = unsafe_alloc[Float32](n_pix * 8)
    var r2c = psc[unsafe_offset=0].raster_to_camera
    var c2w = psc[unsafe_offset=0].camera_to_world
    for py in range(h):
        for px in range(w):
            var fX = Float32(px) + Float32(0.5)
            var fY = Float32(py) + Float32(0.5)
            var (dir2, org2, _cl2) = camera_ray_from_film_xy(fX, fY, r2c, c2w)
            var idx = (py * w + px) * 8
            rays[unsafe_offset=idx+0] = org2.x; rays[unsafe_offset=idx+1] = org2.y; rays[unsafe_offset=idx+2] = org2.z; rays[unsafe_offset=idx+3] = Float32(0.001)
            rays[unsafe_offset=idx+4] = dir2.x; rays[unsafe_offset=idx+5] = dir2.y; rays[unsafe_offset=idx+6] = dir2.z; rays[unsafe_offset=idx+7] = Float32(1.0e8)

    var out_t = unsafe_alloc[Float32](n_pix)
    var out_u = unsafe_alloc[Float32](n_pix)
    var out_v = unsafe_alloc[Float32](n_pix)
    var out_mesh = unsafe_alloc[Int32](n_pix)
    var out_tri = unsafe_alloc[Int32](n_pix)
    var out_hit = unsafe_alloc[UInt8](n_pix)

    var rc = vulkanrt_trace_rays(scene, Int32(n_pix), rays, out_t, out_u, out_v,
                                  out_mesh, out_tri, out_hit)
    if Int(rc) == 0:
        print("vulkanrt_trace_rays FAILED -- see stderr for diagnostics")
        out_t.unsafe_free(); out_u.unsafe_free(); out_v.unsafe_free(); out_mesh.unsafe_free(); out_tri.unsafe_free(); out_hit.unsafe_free()
        rays.unsafe_free()
        vulkanrt_destroy_scene(scene)
        vmeshes.unsafe_free(); point_counts.unsafe_free(); vidx_counts.unsafe_free()
        mojo_parsed_free(psc)
        return

    # Cross-check every pixel against the CPU software BVH tracing the
    # identical ray (step 5's image-level validation, folded into step 4),
    # and build an N.V-shaded visibility image from the GPU hits.
    var img = unsafe_alloc[Float32](n_pix * 3)
    var inter = unsafe_alloc[Intersection](1)
    var cpu_hits = 0
    var gpu_hits = 0
    var both_hit = 0
    var agree = 0
    var depth_err_sum = Float64(0)
    var depth_err_max = Float32(0)
    for py in range(h):
        for px in range(w):
            var pi = py * w + px
            var idx = pi * 8
            var ray = Ray(Point3f(rays[unsafe_offset=idx+0], rays[unsafe_offset=idx+1], rays[unsafe_offset=idx+2]),
                             Vec3f(rays[unsafe_offset=idx+4], rays[unsafe_offset=idx+5], rays[unsafe_offset=idx+6]))
            inter[unsafe_offset=0].hit = Int8(0)
            traverse_bvh2_core(psc[unsafe_offset=0].bvh_nodes, psc[unsafe_offset=0].prim_ids, psc[unsafe_offset=0].meshes, psc[unsafe_offset=0].curves, ray, Float32(1.0e8), inter,
                                psc[unsafe_offset=0].blas_nodes_arr, psc[unsafe_offset=0].blas_primids_arr, psc[unsafe_offset=0].instances, motion=MotionTable.none())
            var cpu_hit = inter[unsafe_offset=0].hit != Int8(0)
            var gpu_hit = out_hit[unsafe_offset=pi] == UInt8(1)
            if cpu_hit: cpu_hits += 1
            if gpu_hit: gpu_hits += 1
            if cpu_hit == gpu_hit: agree += 1
            if cpu_hit and gpu_hit:
                both_hit += 1
                var derr = abs(inter[unsafe_offset=0].tHit - out_t[unsafe_offset=pi])
                depth_err_sum += Float64(derr)
                if derr > depth_err_max: depth_err_max = derr

            var shade = Float32(0)
            if gpu_hit:
                var mi = Int(out_mesh[unsafe_offset=pi])
                var ti = Int(out_tri[unsafe_offset=pi]) * 3
                if mi >= 0 and mi < n_meshes:
                    var mesh = psc[unsafe_offset=0].meshes[unsafe_offset=mi]
                    var v0 = Int(mesh.vertexIndices[unsafe_offset=ti]); var v1 = Int(mesh.vertexIndices[unsafe_offset=ti+1]); var v2 = Int(mesh.vertexIndices[unsafe_offset=ti+2])
                    var p0x = mesh.points[unsafe_offset=v0*4]; var p0y = mesh.points[unsafe_offset=v0*4+1]; var p0z = mesh.points[unsafe_offset=v0*4+2]
                    var p1x = mesh.points[unsafe_offset=v1*4]; var p1y = mesh.points[unsafe_offset=v1*4+1]; var p1z = mesh.points[unsafe_offset=v1*4+2]
                    var p2x = mesh.points[unsafe_offset=v2*4]; var p2y = mesh.points[unsafe_offset=v2*4+1]; var p2z = mesh.points[unsafe_offset=v2*4+2]
                    var gnx = (p1y-p0y)*(p2z-p0z) - (p1z-p0z)*(p2y-p0y)
                    var gny = (p1z-p0z)*(p2x-p0x) - (p1x-p0x)*(p2z-p0z)
                    var gnz = (p1x-p0x)*(p2y-p0y) - (p1y-p0y)*(p2x-p0x)
                    var gnl = sqrt(gnx*gnx + gny*gny + gnz*gnz)
                    if gnl > Float32(0): gnx /= gnl; gny /= gnl; gnz /= gnl
                    shade = abs(rays[unsafe_offset=idx+4]*gnx + rays[unsafe_offset=idx+5]*gny + rays[unsafe_offset=idx+6]*gnz)
            img[unsafe_offset=pi*3+0] = shade; img[unsafe_offset=pi*3+1] = shade; img[unsafe_offset=pi*3+2] = shade

    var hit_agree_pct = Float64(agree) * 100.0 / Float64(max(n_pix, 1))
    var mean_depth_err = depth_err_sum / Float64(max(both_hit, 1))
    print("vulkanrt visibility check:", w, "x", h, "pixels")
    print("  CPU hits:", cpu_hits, " GPU hits:", gpu_hits, " both-hit:", both_hit)
    print("  hit/miss agreement:", hit_agree_pct, "%")
    print("  depth error (both-hit pixels): mean", mean_depth_err, " max", depth_err_max)

    var out_path = String("vulkanrt_debug.exr")
    var out_cstr = unsafe_alloc[UInt8](out_path.byte_length() + 1)
    for k in range(out_path.byte_length()):
        out_cstr[unsafe_offset=k] = out_path.as_bytes()[k]
    out_cstr[unsafe_offset=out_path.byte_length()] = UInt8(0)
    _ = write_image(img, Int32(w), Int32(h), out_cstr, Int32(32), Int32(32))
    print("  wrote", out_path)
    out_cstr.unsafe_free()

    inter.unsafe_free()
    img.unsafe_free()
    out_t.unsafe_free(); out_u.unsafe_free(); out_v.unsafe_free(); out_mesh.unsafe_free(); out_tri.unsafe_free(); out_hit.unsafe_free()
    rays.unsafe_free()
    vulkanrt_destroy_scene(scene)
    vmeshes.unsafe_free(); point_counts.unsafe_free(); vidx_counts.unsafe_free()
    mojo_parsed_free(psc)


# The two drivers of guide.mojo's train_guided. Each renders samples [begin, end) reading `read_tree` and records into
# `shard`; the training schedule itself (iterations, merge, refine) is shared.

struct CpuGuidedRenderer(GuidedRenderer):
    var psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]
    var sd: Pointer[SceneView, MutUntrackedOrigin]
    var results: Pointer[TileResult, MutUntrackedOrigin]
    var sobol_matrices: Pointer[UInt32, MutUntrackedOrigin]
    var fw: Int32
    var fh: Int32
    var n_pixels: Int

    def __init__(
        out self, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], sd: Pointer[SceneView, MutUntrackedOrigin],
        results: Pointer[TileResult, MutUntrackedOrigin], sobol_matrices: Pointer[UInt32, MutUntrackedOrigin],
        fw: Int32, fh: Int32, n_pixels: Int,
    ):
        self.psc = psc; self.sd = sd; self.results = results; self.sobol_matrices = sobol_matrices
        self.fw = fw; self.fh = fh; self.n_pixels = n_pixels

    def render_iteration(mut self, read_tree: GuideGrid, shard: GuideGrid, begin: Int, end: Int) raises:
        # One shard for every tile thread: guide_record adds atomically.
        var shards = unsafe_alloc[GuideGrid](1)
        shards[unsafe_offset=0] = shard
        var sp = TileSamplerParams(
            sobolMatrices=self.sobol_matrices,
            rngSeed=self.psc[unsafe_offset=0].rng_seed,
            sobolSeed=Int32(0),
            log2SamplesPerPixel=self.psc[unsafe_offset=0].log2_spp,
            nBase4Digits=self.psc[unsafe_offset=0].n_base4_digits,
            samplesPerPixel=Int32(end - begin),
            filterSigma=self.psc[unsafe_offset=0].filter_sigma,
            filterSupportX=self.psc[unsafe_offset=0].filter_support_x,
            filterSupportY=self.psc[unsafe_offset=0].filter_support_y,
            filterNormX=self.psc[unsafe_offset=0].filter_norm_x,
            filterNormY=self.psc[unsafe_offset=0].filter_norm_y,
            filterWeight=self.psc[unsafe_offset=0].filter_weight,
            filterType=self.psc[unsafe_offset=0].filter_type,
            sampleIndexOffset=Int32(begin),
            lens=self.psc[unsafe_offset=0].camera_lens(),
        )
        var sp_ptr = OwnedPointer[TileSamplerParams](sp)
        var zero = TileResult(
            estimate=RGB(Float32(0)), albedo=RGB(Float32(0)),
            filterWeight=Float32(0), pixelX=Int32(0), pixelY=Int32(0))
        var iter_buf = List[TileResult](capacity=self.n_pixels)
        for _ in range(self.n_pixels): iter_buf.append(zero)
        render_all_tiles(
            self.psc[unsafe_offset=0].raster_to_camera, self.psc[unsafe_offset=0].camera_to_world,
            Int32(0), Int32(0), self.fw, self.fh,
            Int32(32), Int32(32),
            sp_ptr.ptr(), self.sd, iter_buf.unsafe_ptr(),
            self.psc[unsafe_offset=0].max_depth, False,
            read_tree, shards, 1)
        for i in range(self.n_pixels):
            var p = self.results[unsafe_offset=i]
            var m = iter_buf.unsafe_ptr()[unsafe_offset=i]
            self.results[unsafe_offset=i] = TileResult(
                p.estimate + m.estimate, p.albedo + m.albedo, p.filterWeight + m.filterWeight, m.pixelX, m.pixelY)
        shards.unsafe_free()


# 8x8 tiles keep a tile's wavefront (paths x spp) inside the core's cache; 32x32 streamed ~8 MB per sweep.
comptime CPU_TILE_SIZE = Int32(8)


struct GpuGuidedRenderer(GuidedRenderer):
    var handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]
    var psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]
    var seed_dim0: UInt32
    var seed_dim1: UInt32
    var n_pixels: Int
    var guided: Bool
    var progress: Progress
    var use_vk: Bool
    var interop_scene: VulkanInteropRtSceneHandle
    var interop_rays_buf: Optional[DeviceBuffer[DType.float32]]
    var interop_results_buf: Optional[DeviceBuffer[DType.float32]]
    var mesh_material_idx_buf: Optional[DeviceBuffer[DType.uint8]]
    var mesh_al_idx_buf: Optional[DeviceBuffer[DType.uint8]]
    var n_meshes_vk: Int
    var instance_base_mesh_buf: Optional[DeviceBuffer[DType.uint8]]
    # Ptex demand paging: the (pixel, sample) pairs withheld until their faces are loaded.
    var ptex_on: Bool
    var ptex_seconds: Float64   # time spent waiting for loads
    var ptex_redone: Int
    var ptex_evict_at: Int      # sample count from which the pool may next evict
    var ptex_withhold: Bool     # withhold samples that miss a page (GONZALES_PTEX_WITHHOLD=0: take the coarser level)
    var ptex_warmup: Int        # withholding stops at this sample count (GONZALES_PTEX_WITHHOLD=warmup:N), -1 never
    var ptex_scratch: Pointer[UInt8, MutUntrackedOrigin]   # a byte per path_buf slot
    var ptex_si_of: Pointer[Int32, MutUntrackedOrigin]     # the sample each slot renders again
    var pend_px: List[Int32]
    var pend_si: List[Int32]

    def __init__(
        out self, handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
        seed_dim0: UInt32, seed_dim1: UInt32, n_pixels: Int, spp: Int, guided: Bool, use_vk: Bool,
        interop_scene: VulkanInteropRtSceneHandle,
        var interop_rays_buf: Optional[DeviceBuffer[DType.float32]],
        var interop_results_buf: Optional[DeviceBuffer[DType.float32]],
        var mesh_material_idx_buf: Optional[DeviceBuffer[DType.uint8]],
        var mesh_al_idx_buf: Optional[DeviceBuffer[DType.uint8]],
        n_meshes_vk: Int,
        var instance_base_mesh_buf: Optional[DeviceBuffer[DType.uint8]],
        quiet: Bool = False,
    ):
        self.handle = handle; self.psc = psc; self.seed_dim0 = seed_dim0; self.seed_dim1 = seed_dim1
        self.n_pixels = n_pixels; self.guided = guided; self.progress = Progress(spp, "spp", quiet); self.use_vk = use_vk
        self.interop_scene = interop_scene
        self.interop_rays_buf = interop_rays_buf^; self.interop_results_buf = interop_results_buf^
        self.mesh_material_idx_buf = mesh_material_idx_buf^; self.mesh_al_idx_buf = mesh_al_idx_buf^
        self.n_meshes_vk = n_meshes_vk; self.instance_base_mesh_buf = instance_base_mesh_buf^
        self.ptex_on = False; self.ptex_seconds = 0.0; self.ptex_redone = 0; self.ptex_evict_at = 2 * WAVEFRONT_BATCH
        self.ptex_withhold = True; self.ptex_warmup = -1
        self.ptex_scratch = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
        self.ptex_si_of = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        self.pend_px = List[Int32](); self.pend_si = List[Int32]()

    def start_ptex(mut self) raises:
        """Ptex demand paging: one camera-hits-only sample, discarded, so that the faces the camera sees
        get the pool before indirectly seen ones; their load runs behind the first batches."""
        if len(self.handle[].textures.ptex_bufs) == 0:
            return
        self.ptex_on = True
        # One spare word: the withheld-sample scan reads the byte scratch 8 bytes at a time.
        self.ptex_scratch = unsafe_alloc[UInt8](self.n_pixels * WAVEFRONT_BATCH + 8).unsafe_origin_cast[MutUntrackedOrigin]()
        self.ptex_si_of = unsafe_alloc[Int32](self.n_pixels * WAVEFRONT_BATCH).unsafe_origin_cast[MutUntrackedOrigin]()
        # GONZALES_PTEX_WITHHOLD: 1 every miss (default for faces), 0 none (default for tiles); tiled: inflight, inflight2, camera, warmup:N.
        var mode = env_str["GONZALES_PTEX_WITHHOLD"]()
        if mode == "":   # tiles: a miss takes the coarser level (no visible difference on ALab, and no samples redone)
            mode = "0" if self.handle[].textures.tiled else "1"
        self.ptex_withhold = mode != "0"
        self.ptex_warmup = -1
        var policy = TILE_WITHHOLD_ALL
        if mode == "inflight":
            policy = TILE_WITHHOLD_LOADING
        elif mode == "inflight2":
            policy = TILE_WITHHOLD_LOADING2
        elif mode == "camera":
            policy = TILE_WITHHOLD_CAMERA
        elif mode.startswith("warmup:"):
            self.ptex_warmup = 0
            for i in range(7, mode.byte_length()):
                var d = Int(mode.as_bytes()[i]) - 48
                if d >= 0 and d <= 9:
                    self.ptex_warmup = self.ptex_warmup * 10 + d
        if self.handle[].textures.tiled:
            gpu_tiles_size_pool(self.handle)
        self.handle[].textures.ptex_cache.pool[unsafe_offset=2] = UInt8(policy)
        gpu_ptex_withhold(self.handle, self.ptex_withhold)
        self._dispatch(0, 1, Int32(1), Int32(1))
        gpu_clear_film(self.handle, Int64(self.n_pixels))
        _ = gpu_ptex_begin(self.handle)

    def render_samples(mut self, begin: Int, end: Int) raises:
        var si = begin
        while si < end:
            var actual_batch = min(self.handle[].batch, end - si)
            self._dispatch(si, actual_batch, Int32(-1), Int32(1) if self.ptex_on else Int32(0))
            if self.ptex_on:
                self._ptex_step(si, actual_batch)
            si += actual_batch
            self.progress.update(si)
        if self.ptex_on:
            self._ptex_flush()

    def _ptex_step(mut self, si: Int, batch: Int) raises:
        """After a batch: note the samples it withheld; once the load in flight is done put it on the
        device, start loading what was asked for since and render the withheld samples again."""
        if self.ptex_warmup >= 0 and si + batch >= self.ptex_warmup and self.ptex_withhold:
            self.ptex_withhold = False   # warm-up over: later misses take the coarser level
            gpu_ptex_withhold(self.handle, False)
        var before = len(self.pend_px)
        gpu_ptex_withheld(self.handle, self.n_pixels, batch, self.ptex_scratch, si, self.ptex_si_of, self.pend_px, self.pend_si)
        var missed = len(self.pend_px) - before
        var loaded = 0
        if gpu_ptex_loading(self.handle):
            # Keep rendering behind the load, unless most of a batch would only be withheld again.
            if not gpu_ptex_ready(self.handle) and missed * 4 < self.n_pixels * batch:
                return
            var t0 = perf_counter_ns()
            # Room is made at doubling sample counts only: the faces in the pool need time to show they are used.
            var may_evict = si + batch >= self.ptex_evict_at
            if may_evict:
                self.ptex_evict_at = (si + batch) * 2
            loaded = gpu_ptex_finish(self.handle, may_evict)
            self.ptex_seconds += Float64(perf_counter_ns() - t0) / 1.0e9
        if len(self.pend_px) == 0 and self.ptex_withhold:
            return
        var no_room = gpu_ptex_denied(self.handle)
        var placed = gpu_ptex_begin(self.handle)
        if self.handle[].textures.tiled and env_on["GONZALES_GPU_LOG"]():
            ref tc = self.handle[].textures.tile_cache
            print("tiles: spp", si + batch, "withheld", missed, "pending", len(self.pend_px), "loaded", loaded, "| asked", tc.asked,
                  "pages", tc.asked_pages, "placed", placed, "| free", len(tc.free), "of", tc.n_slots, "freed", tc.evicted,
                  "no room", tc.denied)
        # Only a finished load or a face that will never come lets a withheld sample complete.
        if loaded > 0 or gpu_ptex_denied(self.handle) > no_room:
            self._ptex_redo()

    def _ptex_redo(mut self) raises:
        """Render the withheld samples again, packed into as few passes as fit (a pixel has WAVEFRONT_BATCH
        slots per pass); the ones that still miss a face stay withheld."""
        var px_next = List[Int32](); var si_next = List[Int32]()
        while len(self.pend_px) > 0:
            var n = self.n_pixels * WAVEFRONT_BATCH
            for i in range(n): self.ptex_si_of[unsafe_offset=i] = Int32(-1)
            # ptex_scratch counts the slots taken per pixel.
            for i in range(self.n_pixels): self.ptex_scratch[unsafe_offset=i] = UInt8(0)
            var px_left = List[Int32](); var si_left = List[Int32]()
            var rows = 0
            for k in range(len(self.pend_px)):
                var px = Int(self.pend_px[k])
                var row = Int(self.ptex_scratch[unsafe_offset=px])
                if row >= WAVEFRONT_BATCH:
                    px_left.append(self.pend_px[k]); si_left.append(self.pend_si[k])
                    continue
                self.ptex_scratch[unsafe_offset=px] = UInt8(row + 1)
                self.ptex_si_of[unsafe_offset=row * self.n_pixels + px] = self.pend_si[k]
                rows = max(rows, row + 1)
            self.ptex_redone += len(self.pend_px) - len(px_left)
            gpu_ptex_redo_upload(self.handle, self.n_pixels * rows, self.ptex_si_of)
            self._dispatch(0, rows, Int32(-1), Int32(2))
            gpu_ptex_withheld(self.handle, self.n_pixels, rows, self.ptex_scratch, -1, self.ptex_si_of, px_next, si_next)
            self.pend_px = px_left^; self.pend_si = si_left^
        self.pend_px = px_next^; self.pend_si = si_next^

    def _ptex_flush(mut self) raises:
        """Render every withheld sample: wait for the loads they need, and take what is there once
        nothing more can be loaded."""
        var t0 = perf_counter_ns()
        var idle = 0
        while True:
            if gpu_ptex_loading(self.handle):
                _ = gpu_ptex_finish(self.handle)
            if len(self.pend_px) == 0:
                break
            self._ptex_redo()
            if len(self.pend_px) == 0:
                break
            var no_room = gpu_ptex_denied(self.handle)
            var placed = gpu_ptex_begin(self.handle)
            idle = 0 if placed > 0 or gpu_ptex_denied(self.handle) > no_room else idle + 1
            if idle >= 2:
                _ = gpu_ptex_finish(self.handle)
                gpu_ptex_withhold(self.handle, False)
                self._ptex_redo()
                gpu_ptex_withhold(self.handle, True)
                break
        self.ptex_seconds += Float64(perf_counter_ns() - t0) / 1.0e9

    def _dispatch(mut self, si: Int, actual_batch: Int, max_depth: Int32 = Int32(-1), ptex_mode: Int32 = Int32(0)) raises:
        gpu_render_wavefront(
            self.handle,
            self.psc[unsafe_offset=0].camera_to_world,
            Int32(si), Int32(actual_batch),
            self.psc[unsafe_offset=0].log2_spp, self.psc[unsafe_offset=0].n_base4_digits,
            self.seed_dim0, self.seed_dim1,
            UInt32(self.psc[unsafe_offset=0].rng_seed & UInt64(0xFFFFFFFF)),
            UInt32(self.psc[unsafe_offset=0].rng_seed >> UInt64(32)),
            Int64(self.n_pixels), max_depth if max_depth >= Int32(0) else self.psc[unsafe_offset=0].max_depth,
            self.psc[unsafe_offset=0].sample_clamp(),
            self.use_vk, self.interop_scene, self.interop_rays_buf, self.interop_results_buf,
            self.mesh_material_idx_buf, self.mesh_al_idx_buf, self.n_meshes_vk,
            self.instance_base_mesh_buf,
            ptex_mode=ptex_mode,
        )

    def checkpoint_io(mut self, mut ck: Checkpoint) raises:
        """The film sums, the adaptive mask and the MNEE decision with the probe counts it waits for."""
        ck.io("film", self.handle[].ctx, self.handle[].film_buf)
        ck.io("albedo_film", self.handle[].ctx, self.handle[].albedo_film_buf)
        ck.io("film_sq", self.handle[].ctx, self.handle[].film_sq_buf)
        ck.io("aux_film", self.handle[].ctx, self.handle[].aux_film_buf)
        ck.io("px_active", self.handle[].ctx, self.handle[].px_active_buf)

    def _checkpoint(mut self, mut ck: Checkpoint, done: Int, partial: Bool) raises:
        ck.begin_write(done)
        self.checkpoint_io(ck)
        ck.end_write(done)
        if partial:
            var rgb = unsafe_alloc[Float32](self.n_pixels * 3)
            _gpu_resolve(self.handle, self.psc, rgb, self.n_pixels, done, False)
            _ = write_partial_image(self.psc, rgb)
            rgb.unsafe_free()

    def render_checkpointed(mut self, mut ck: Checkpoint, spp: Int) raises -> Bool:
        """render_samples(0, spp) a batch at a time, from --resume's sample on, checkpointing when due; False when
        --stop-after stopped it."""
        var si = ck.resume()
        if ck.cfg.resume.byte_length() > 0:
            self.checkpoint_io(ck)
            ck.end_read()
            self.progress.update(si)
        while si < spp:
            var nxt = min(si + self.handle[].batch, spp)
            self.render_samples(si, nxt)
            si = nxt
            if ck.enabled() and (si == spp or ck.due() or ck.stop_here(si)):
                self._checkpoint(ck, si, si < spp)
                if si < spp and ck.stop_here(si):
                    print("Stopped after " + String(si) + " of " + String(spp) + " samples")
                    return False
        return True

    def render_iteration(mut self, read_tree: GuideGrid, shard: GuideGrid, begin: Int, end: Int) raises:
        gpu_guide_begin(self.handle, read_tree, shard)
        self.render_samples(begin, end)
        gpu_guide_end(self.handle, shard)


# The film as an image: normalized, denoised or not, through the camera sensor.
def _gpu_resolve[O: Origin[mut=True]](handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
                 rgb: Pointer[Float32, O], n_pixels: Int, spp: Int, denoise: Bool, min_passes: Int = 1):
    gpu_atrous_denoise(handle, rgb, Int64(n_pixels), Int32(spp), psc[unsafe_offset=0].film_iso, psc[unsafe_offset=0].film_max_comp,
                       apply_denoise=denoise, min_passes=min_passes)
    apply_film_sensor(rgb, n_pixels, psc[unsafe_offset=0].film_exposuretime, psc[unsafe_offset=0].film_wb)

# The normal and depth layers of the output files come from a host first-hit pass over the whole frame. It reads only
# the scene, so it runs on its own thread while the GPU renders instead of after it.
struct _AuxJob(Movable):
    var psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]
    var spectral: SpectralHandle
    var fw: Int32
    var fh: Int32
    var normals: Pointer[Float32, MutUntrackedOrigin]
    var depth: Pointer[Float32, MutUntrackedOrigin]
    var thread: OsThread

    def __init__(out self, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], spectral: SpectralHandle, fw: Int32, fh: Int32,
                 normals: Pointer[Float32, MutUntrackedOrigin], depth: Pointer[Float32, MutUntrackedOrigin]):
        self.psc = psc
        self.spectral = spectral
        self.fw = fw
        self.fh = fh
        self.normals = normals
        self.depth = depth
        self.thread = OsThread()

    def run(self):
        var sd_aux = mojo_parsed_scene_descriptor(self.psc, self.spectral)
        render_aux_buffers(self.psc[unsafe_offset=0].raster_to_camera, self.psc[unsafe_offset=0].camera_to_world,
                           Int32(0), Int32(0), self.fw, self.fh, sd_aux, self.normals, self.depth)
        sd_aux.unsafe_free()

def _aux_thread_main(arg: ThreadArg) -> ThreadArg:
    arg.unsafe_bitcast[_AuxJob]()[unsafe_offset=0].run()
    return arg

def parse_and_render(
    path: Pointer[UInt8, MutUntrackedOrigin],
    sobol_matrices: Pointer[UInt32, MutUntrackedOrigin],
    use_gpu: Bool,
    spectral: SpectralHandle = null_spectral_handle(),
    preparsed: Pointer[ParsedScene_Mojo, MutUntrackedOrigin] = Pointer[ParsedScene_Mojo, MutUntrackedOrigin].unsafe_dangling(),  # the scene, when main() already parsed it
    gpu_ctx: Optional[DeviceContext[]] = None,  # the CUDA context, when main() already created it
    override_w: Int32 = Int32(0), override_h: Int32 = Int32(0),
    no_denoise: Bool = False,
    spp_override: Int32 = Int32(0),
    seed_override: Int64 = Int64(-1),
    verbose: Bool = False,
    use_sppm: Bool = False,
    sppm_passes: Int32 = Int32(64),
    sppm_photons: Int32 = Int32(-1),
    sppm_radius: Float32 = Float32(-1),
    use_jb: Bool = False,
    jb_spacing: Float32 = Float32(0),
    jb_near: Float32 = Float32(4),
    use_guide: Bool = False,
    use_vcm: Bool = False,
    vcm_spp: Int32 = Int32(-1),  # -1 = not passed on CLI; fall back to scene pixelsamples
    vcm_photons: Int32 = Int32(-1),
    vcm_budget: Bool = False,   # VCM per-cell photon budget (vcm_render_gpu)
    vcm_cap: Int32 = Int32(0),  # VCM merge-bucket cap, 0 = default (vcm_render_gpu)
    vcm_no_keep_mis: Bool = False,  # VCM: thinning without the keep-aware MIS (vcm_render_gpu)
    vcm_radius_from_camera: Bool = False,  # VCM: EXPERIMENTAL merge-radius ceiling from
                                    # median primary-ray depth (vcm_render_gpu)
    vcm_radius_cam_percentile: Float32 = Float32(0.5),
    vcm_radius_cam_fraction_mult: Float32 = Float32(1.0),
    vcm_radius_scale: Float32 = Float32(1.0),
    vcm_no_footprint: Bool = False,  # VCM: the "naive VCM" baseline, one fixed global radius (vcm_render_gpu)
    # Task #163: route the plain --gpu wavefront path tracer's per-bounce
    # primary intersection test through the Vulkan RT backend instead of
    # the CUDA software-BVH kernel. Only wired into the plain --gpu path
    # (not --sppm/--vcm) and only takes effect for scenes with no curves/
    # spheres/object instancing (see vulkanrt_traverse_paths_gpu's
    # docstring in gpu.mojo) -- falls back to CUDA traversal with a
    # warning otherwise.
    var use_vulkan_rt_shade: Bool = False,
    # --vcm-wavefront: staged intersect and bounce kernels, one launch per depth, so RT cores can do the intersect.
    use_vcm_wavefront: Bool = False,
    # docs/A2_restir_migration_plan.md Phase 2/3: ReSTIR DI, wired into both
    # the CPU path and the plain --gpu path (batch mode renders 1 sample/
    # pixel per dispatch via gpu_render_sample for full reservoir reuse --
    # see the use_restir branch below). No effect combined with --sppm/
    # --vcm/--guide (see the warnings just below) -- Phase 2 only touches
    # the plain path tracer's diffuse-material NEE.
    use_restir: Bool = False,
    # Phase 4: ReSTIR GI, one-bounce reconnection scoped to diffuse x1 AND
    # diffuse x2 (shading.mojo's _gi_generate_recon_candidate). CPU-only,
    # batch mode only, no temporal/spatial reuse yet -- matches --restir's
    # own batch-mode scope (single-frame RIS, no persistence). No effect
    # without --restir (see the warning below); this flag exists so
    # --restir's existing, already-shipped DI-only meaning never changes
    # just because GI machinery happens to be linked in -- see
    # project_restir_migration memory for why that separation is load-
    # bearing (a real bug slipped through when it wasn't kept explicit).
    use_restir_gi: Bool = False,
    # Phase 6: ReSTIR SMS temporal reuse for glass-caustic MNEE probing
    # (shading.mojo's sms_temporal_step). Batch mode has no cross-frame
    # concept (frame_w is never passed to render_all_tiles here, so
    # pixel_idx stays -1 throughout, same as --restir's own batch scope) --
    # and unlike DI/GI, a single SMS candidate with no reservoir combine is
    # mathematically identical to plain per-frame MNEE (W collapses to
    # exactly inv_pdf_area*trials for a lone accepted candidate), so there
    # is no "generate-only, no reuse" batch-mode value to offer: this flag
    # genuinely has no effect at all without --interactive, unlike
    # --restir-gi's own batch-mode fallback.
    use_sms_restir: Bool = False,
    # Phase 7.3: volume-scatter TEMPORAL reuse (no spatial -- see
    # project_restir_migration memory's "7.3" section). INDEPENDENT of
    # use_restir (this is the medium sampler's own NEE, a different call
    # site from DI's diffuse-material NEE). GPU batch mode gets it by
    # joining use_restir's own dispatch-mode-switch condition below (1
    # sample/pixel per dispatch via gpu_render_sample). CPU BATCH mode
    # (this function's non-GPU branch) has no persistence, matching
    # use_restir's own CPU-batch scope exactly -- true cross-sample reuse,
    # CPU or GPU, only ever happens in render_interactive (below), the
    # only place a stable per-frame identity exists to key a reservoir on.
    use_vol_restir_reuse: Bool = False,
    ckpt: CheckpointConfig = CheckpointConfig(),
) raises -> Int32:
    if use_gpu and not gpu_available():
        print("No GPU available — compile with --target-accelerator sm_86 or similar")
        return Int32(-1)

    var psc = preparsed if _is_real_ptr[ParsedScene_Mojo](preparsed) else mojo_parse_scene_any(path, verbose)
    if not _is_real_ptr[ParsedScene_Mojo](psc):
        return Int32(-1)
    if override_w > 0 or override_h > 0:
        var eff_w = override_w
        var eff_h = override_h
        # --width (or --height) alone used to be silently DROPPED here --
        # the render then went out at the scene's own, possibly huge, native
        # resolution (bistro_cafe.pbrt is 1920x1080) with no indication the
        # flag did nothing. Derive the missing dimension from the scene's
        # native aspect ratio instead.
        if eff_w <= 0:
            eff_w = Int32(Int(eff_h) * Int(psc[unsafe_offset=0].film_w) / max(Int(psc[unsafe_offset=0].film_h), 1))
        if eff_h <= 0:
            eff_h = Int32(Int(eff_w) * Int(psc[unsafe_offset=0].film_h) / max(Int(psc[unsafe_offset=0].film_w), 1))
        resize_film(psc, eff_w, eff_h)
    mojo_apply_overrides(psc, spp_override, Int32(0), Int32(0), seed_override)
    if _motion_off_rt(psc, use_vulkan_rt_shade or env_on["GONZALES_RTCORE"]()):
        use_vulkan_rt_shade = False
        _ = setenv("GONZALES_RTCORE", "", True)
    if use_jb:
        _motion_unsupported(psc)
    try:
        checkpoint_adopt_seed(ckpt, psc)
    except e:
        print("Error:", e)
        mojo_parsed_free(psc)
        return Int32(-1)

    var fw = psc[unsafe_offset=0].film_w
    var fh = psc[unsafe_offset=0].film_h
    var n_pixels = Int(fw) * Int(fh)
    var results = List[TileResult](capacity=n_pixels)

    # Film "float cropwindow" [x0 x1 y0 y1] pixel bounds — ceil() on both
    # ends matches pbrt's own Film pixel-bounds computation exactly (verified
    # against a real cropwindow scene's reference render). That conversion now
    # lives in postprocess.mojo's write_image_cropwindow, which every writer
    # goes through -- it used to be open-coded here only, so --sppm/--vcm
    # wrote the full frame and silently ignored the crop.

    if use_restir and use_sppm:
        print("--restir: no effect combined with --sppm (Phase 2 only touches the plain path tracer's diffuse-material NEE)")
    if use_restir and use_vcm:
        print("--restir: no effect combined with --vcm (Phase 2 only touches the plain path tracer's diffuse-material NEE)")
    if use_restir and use_guide:
        print("--restir: no effect combined with --guide (Phase 2 only wired into the plain, non-guided CPU render path so far)")
    if use_restir_gi and not use_restir:
        print("--restir-gi: no effect without --restir")
    if use_restir_gi and use_gpu:
        print("--restir-gi: CPU batch only so far, no effect combined with --gpu")
    if use_sms_restir:
        print("--sms-restir: no effect without --interactive (batch mode has no cross-frame reservoir persistence to reuse)")

    # NOTE: this branch must stay ahead of the --sppm one: with sppm_render_gpu's launch sites first in
    # this chain the compiler rejects every enqueue_function in sppm_gpu.mojo (cause unknown).
    if use_gpu and use_vcm and not use_sppm:
        var sd = mojo_parsed_scene_descriptor(psc, spectral)
        var handle = gpu_upload_scene(psc, sobol_matrices, n_pixels, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y, spectral.cie_z, spectral.d65, _kernels_ready(gpu_ctx))
        if not _is_real_ptr(handle):
            sd.unsafe_free()
            mojo_parsed_free(psc)
            return Int32(-1)
        var n_photons = _resolve_vcm_photons(vcm_photons, n_pixels)
        var resolved_vcm_spp = _resolve_vcm_spp(vcm_spp, psc[unsafe_offset=0].samples_per_pixel)
        var ret: Int32
        if use_vcm_wavefront:
            # Task #163 stage 4 part 4: build the same interop-AND-ray-
            # query-capable Vulkan RT scene the plain --gpu --vulkan-rt-
            # shade path builds (see that branch's own comment below) --
            # reused sequentially across BOTH the light pass and the
            # camera pass every sample (n_light_paths_merge is always
            # >= n_pix, so one scene sized for it covers both).
            var use_vk_vcm = use_vulkan_rt_shade and not _has_displacement(psc)
            var interop_scene_vcm = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            var interop_rays_buf_vcm: Optional[DeviceBuffer[DType.float32]] = None
            var interop_results_buf_vcm: Optional[DeviceBuffer[DType.float32]] = None
            var mesh_material_idx_buf_vcm: Optional[DeviceBuffer[DType.uint8]] = None
            var mesh_al_idx_buf_vcm: Optional[DeviceBuffer[DType.uint8]] = None
            var instance_base_mesh_buf_vcm: Optional[DeviceBuffer[DType.uint8]] = None
            var rt_scratch_buf_vcm: Optional[DeviceBuffer[DType.uint8]] = None
            var n_meshes_vk_vcm = 0
            if use_vk_vcm:
                # --rt-hardware lifts the sphere / instancing limits (analytic sphere passes, TLAS instancing); curves stay out.
                var hw_vcm = env_on["GONZALES_RTCORE"]()
                if psc[unsafe_offset=0].curve_count > Int32(0) or ((psc[unsafe_offset=0].sphere_count > Int32(0) or psc[unsafe_offset=0].instance_count > Int32(0)) and not hw_vcm):
                    print("WARNING: --vulkan-rt-shade requested but scene uses curves/spheres/instancing (unsupported) -- falling back to CUDA intersection")
                    use_vk_vcm = False
                else:
                    var n_light_paths_merge_vk = max(n_photons, n_pixels)
                    # Task #163 stage 5 perf fix (2026-07-13): the scene's
                    # ray/results buffers must also cover ALL _BDPT_MAX_VERTS
                    # diffuse-branch connect shadow-ray slots for every
                    # pixel traced in ONE dispatch per bounce, not n_pix at
                    # a time -- see bdpt_*.mojo's shadow-ray batching loop.
                    # vulkaninterop_rt_create_scene's max_rays purely drives
                    # buffer sizing (raysBytes/resultsBytes = max_rays*8*4,
                    # confirmed in vulkaninterop.cpp), no other backend
                    # change needed to raise it.
                    var max_rays_vk_vcm = max(n_light_paths_merge_vk, n_pixels * _BDPT_MAX_VERTS)
                    n_meshes_vk_vcm = Int(psc[unsafe_offset=0].mesh_count)
                    var vmeshes_vcm = unsafe_alloc[TriangleMesh](max(n_meshes_vk_vcm, 1))
                    var point_counts_vcm = unsafe_alloc[Int64](max(n_meshes_vk_vcm, 1))
                    var vidx_counts_vcm = unsafe_alloc[Int64](max(n_meshes_vk_vcm, 1))
                    for i in range(n_meshes_vk_vcm):
                        vmeshes_vcm[unsafe_offset=i] = psc[unsafe_offset=0].meshes[unsafe_offset=i]
                        point_counts_vcm[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=i])
                        vidx_counts_vcm[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]) * 3
                    # Instancing exists here only with --rt-hardware (the guard above): the same template / instance arrays the
                    # path tracer's scene gets. Without it all of these are empty, as before.
                    var n_templates_vcm = 0
                    var n_instances_vcm = 0
                    if hw_vcm:
                        n_templates_vcm = Int(psc[unsafe_offset=0].blas_count)
                        n_instances_vcm = Int(psc[unsafe_offset=0].instance_count)
                    var tmpl_start_vcm = unsafe_alloc[Int64](max(n_templates_vcm, 1))
                    var tmpl_end_vcm = unsafe_alloc[Int64](max(n_templates_vcm, 1))
                    for t in range(n_templates_vcm):
                        tmpl_start_vcm[unsafe_offset=t] = Int64(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t])
                        tmpl_end_vcm[unsafe_offset=t] = Int64(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])
                    var inst_o2w_vcm = unsafe_alloc[Float32](max(n_instances_vcm, 1) * 16)
                    var inst_tmpl_vcm = unsafe_alloc[Int32](max(n_instances_vcm, 1))
                    var inst_base_host_vcm = unsafe_alloc[Int32](max(n_instances_vcm, 1))
                    for k in range(n_instances_vcm):
                        var inst = psc[unsafe_offset=0].instances[unsafe_offset=k]
                        for ci in range(16):
                            inst_o2w_vcm[unsafe_offset=k * 16 + ci] = inst.obj_to_world()[ci]
                        inst_tmpl_vcm[unsafe_offset=k] = Int32(inst.blasIdx)
                        inst_base_host_vcm[unsafe_offset=k] = psc[unsafe_offset=0].template_mesh_start[unsafe_offset=Int(inst.blasIdx)]
                    # --rt-hardware without instancing: one merged mesh feeds both the interop scene and the RT cores.
                    var rt_merged_vcm = _RtMerged()
                    if hw_vcm:
                        rt_merged_vcm = _rtcore_merge(psc)
                    var no_curve_aabbs_vcm = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
                    var no_curve_i32_vcm = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
                    var no_curve_data_vcm = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
                    var scene_meshes_vcm = vmeshes_vcm
                    var scene_n_meshes_vcm = n_meshes_vk_vcm
                    var scene_pc_vcm = point_counts_vcm
                    var scene_ic_vcm = vidx_counts_vcm
                    if rt_merged_vcm.valid:
                        scene_meshes_vcm = rt_merged_vcm.meshes
                        scene_n_meshes_vcm = 1
                        scene_pc_vcm = rt_merged_vcm.point_counts
                        scene_ic_vcm = rt_merged_vcm.idx_counts
                    vulkaninterop_rt_set_merge_ordinary(Int32(1) if hw_vcm and _rtcore_native_wanted(psc) else Int32(0))
                    interop_scene_vcm = vulkaninterop_rt_create_scene(
                        scene_meshes_vcm, Int64(scene_n_meshes_vcm), scene_pc_vcm, scene_ic_vcm,
                        Int64(n_templates_vcm), tmpl_start_vcm, tmpl_end_vcm,
                        Int64(n_instances_vcm), inst_o2w_vcm, inst_tmpl_vcm,
                        Int64(0), no_curve_aabbs_vcm,
                        no_curve_i32_vcm, no_curve_i32_vcm, no_curve_i32_vcm,
                        Int64(0), no_curve_data_vcm, no_curve_i32_vcm,
                        Int64(max_rays_vk_vcm))
                    vmeshes_vcm.unsafe_free(); point_counts_vcm.unsafe_free(); vidx_counts_vcm.unsafe_free()
                    tmpl_start_vcm.unsafe_free(); tmpl_end_vcm.unsafe_free(); inst_o2w_vcm.unsafe_free(); inst_tmpl_vcm.unsafe_free()
                    var hw_failed_vcm = False
                    if Int(interop_scene_vcm) != 0 and (rt_merged_vcm.valid or (hw_vcm and _rtcore_native_wanted(psc))):
                        var rt_hw_v = _rtcore_attach(interop_scene_vcm, rt_merged_vcm) if rt_merged_vcm.valid else _rtcore_attach_native(interop_scene_vcm, psc)
                        if Int(rt_hw_v) != 0:
                            rtcore_set_active(rt_hw_v)
                            rtcore_set_shadow(Int32(0))      # VCM resolves its own shadow rays (resolve_shadow_connect_gpu)
                            rtcore_set_alpha(Int32(1) if _scene_has_alpha(psc) else Int32(0))
                        elif rt_merged_vcm.valid:
                            hw_failed_vcm = True           # the interop scene holds one merged mesh: Vulkan cannot report real mesh ids
                            vulkaninterop_rt_destroy_scene(interop_scene_vcm)
                    rt_merged_vcm.release()
                    if Int(interop_scene_vcm) == 0 or hw_failed_vcm:
                        print("WARNING: vulkaninterop_rt_create_scene FAILED -- falling back to CUDA intersection")
                        use_vk_vcm = False
                    else:
                        var raysPtr_vcm = vulkaninterop_rt_get_rays_ptr(interop_scene_vcm)
                        var resultsPtr_vcm = vulkaninterop_rt_get_results_ptr(interop_scene_vcm)
                        interop_rays_buf_vcm = DeviceBuffer[DType.float32](handle[].ctx, raysPtr_vcm, max_rays_vk_vcm * 8, owning=False)
                        interop_results_buf_vcm = DeviceBuffer[DType.float32](handle[].ctx, resultsPtr_vcm, max_rays_vk_vcm * 8, owning=False)

                        var light_info_vcm = _build_mesh_light_info(psc)
                        var mesh_material_idx_vcm = light_info_vcm[0]
                        var mesh_al_idx_vcm = light_info_vcm[1]
                        var n_meshes_alloc_vcm = max(n_meshes_vk_vcm, 1)

                        var mmi_buf_vcm = dev_buf(handle[].ctx, n_meshes_alloc_vcm * size_of[Int64]())
                        with mmi_buf_vcm.map_to_host() as h:
                            var dst = h.unsafe_ptr().unsafe_bitcast[Int64]()
                            for i in range(n_meshes_vk_vcm):
                                dst[unsafe_offset=i] = mesh_material_idx_vcm[unsafe_offset=i]
                        mesh_material_idx_buf_vcm = mmi_buf_vcm^

                        var mai_buf_vcm = dev_buf(handle[].ctx, n_meshes_alloc_vcm * size_of[Int32]())
                        with mai_buf_vcm.map_to_host() as h2:
                            var dst2 = h2.unsafe_ptr().unsafe_bitcast[Int32]()
                            for i in range(n_meshes_vk_vcm):
                                dst2[unsafe_offset=i] = mesh_al_idx_vcm[unsafe_offset=i]
                        mesh_al_idx_buf_vcm = mai_buf_vcm^

                        mesh_material_idx_vcm.unsafe_free()
                        mesh_al_idx_vcm.unsafe_free()

                        if n_instances_vcm > 0:
                            var ibm_buf_vcm = dev_buf(handle[].ctx, n_instances_vcm * size_of[Int32]())
                            with ibm_buf_vcm.map_to_host() as h3v:
                                var dst3v = h3v.unsafe_ptr().unsafe_bitcast[Int32]()
                                for k in range(n_instances_vcm):
                                    dst3v[unsafe_offset=k] = inst_base_host_vcm[unsafe_offset=k]
                            instance_base_mesh_buf_vcm = ibm_buf_vcm^
                        if Int(rtcore_active()) != 0:
                            rt_scratch_buf_vcm = dev_buf(handle[].ctx, max_rays_vk_vcm * 32)
                    inst_base_host_vcm.unsafe_free()

            var rt_vcm = VcmRt()
            rt_vcm.active = use_vk_vcm
            rt_vcm.scene = interop_scene_vcm
            rt_vcm.rays = interop_rays_buf_vcm^
            rt_vcm.results = interop_results_buf_vcm^
            rt_vcm.mesh_material_idx = mesh_material_idx_buf_vcm^
            rt_vcm.mesh_al_idx = mesh_al_idx_buf_vcm^
            rt_vcm.n_meshes = n_meshes_vk_vcm
            rt_vcm.rt_scratch = rt_scratch_buf_vcm^
            rt_vcm.instance_base_mesh = instance_base_mesh_buf_vcm^
            ret = vcm_render_gpu(handle, psc, sd[unsafe_offset=0], resolved_vcm_spp, n_photons, no_denoise, verbose, vcm_budget,
                                 vcm_cap, vcm_no_keep_mis, vcm_radius_from_camera, vcm_radius_cam_percentile,
                                 vcm_radius_cam_fraction_mult, vcm_no_footprint, vcm_radius_scale, wavefront=True, rt=rt_vcm, ckpt=ckpt)
            if use_vk_vcm:
                var rt_hw_end_v = rtcore_active()
                if Int(rt_hw_end_v) != 0:
                    rtcore_destroy(rt_hw_end_v)
                vulkaninterop_rt_destroy_scene(interop_scene_vcm)
        else:
            ret = vcm_render_gpu(handle, psc, sd[unsafe_offset=0], resolved_vcm_spp, n_photons, no_denoise, verbose, vcm_budget, vcm_cap, vcm_no_keep_mis, vcm_radius_from_camera, vcm_radius_cam_percentile, vcm_radius_cam_fraction_mult, vcm_no_footprint, vcm_radius_scale, ckpt=ckpt)
        gpu_free_scene(handle)
        sd.unsafe_free()
        mojo_parsed_free(psc)
        return ret
    elif use_gpu and use_sppm:
        var sd = mojo_parsed_scene_descriptor(psc, spectral)
        var handle = gpu_upload_scene(psc, sobol_matrices, n_pixels, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y, spectral.cie_z, spectral.d65, _kernels_ready(gpu_ctx))
        if not _is_real_ptr(handle):
            sd.unsafe_free()
            mojo_parsed_free(psc)
            return Int32(-1)
        var resolved = _resolve_sppm_params(psc, sd[unsafe_offset=0], sppm_photons, sppm_radius)
        var ret = sppm_render_gpu(
            handle, psc, sd[unsafe_offset=0],
            Int(sppm_passes), Int(resolved[0]), resolved[1],
            no_denoise, verbose, use_jb, jb_spacing, jb_near, ckpt,
        )
        gpu_free_scene(handle)
        sd.unsafe_free()
        mojo_parsed_free(psc)
        return ret
    elif use_gpu:
        if ckpt.active() and (use_guide or use_restir or use_vol_restir_reuse):
            print("--checkpoint/--resume: the path tracer saves its plain wavefront render only (not --guide, --restir or --vol-restir-reuse)")
            mojo_parsed_free(psc)
            return Int32(-1)
        var spp = Int(psc[unsafe_offset=0].samples_per_pixel)
        var ret = Int32(0)
        var handle = gpu_upload_scene(psc, sobol_matrices, n_pixels, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y, spectral.cie_z, spectral.d65, _kernels_ready(gpu_ctx), restir_di=use_restir, restir_vol=use_vol_restir_reuse, instances_external=_instances_in_tlas(psc))
        if not _is_real_ptr(handle):
            mojo_parsed_free(psc)
            return Int32(-1)
        handle[].cam_fp = camera_footprint(psc[unsafe_offset=0].raster_to_camera,
            psc[unsafe_offset=0].camera_to_world, Int(fw), Int(fh), spp)

        # Task #163 stage 3: build the interop-AND-ray-query-capable Vulkan
        # RT scene once (if requested and the scene is within scope) and
        # reuse it across every bounce of every sample -- mirrors
        # _gpu_upload_scene's one-time-per-render setup. Unlike the
        # retired vulkanrt_build_scene-based version, this also uploads
        # mesh_material_idx/mesh_al_idx as GPU device buffers (the new
        # unpack kernel runs on the GPU, not a Mojo host loop) and wraps
        # the interop rays/results CUDA pointers as Mojo DeviceBuffers
        # once, reused unchanged across every bounce.
        var use_vk = use_vulkan_rt_shade and not use_restir and (xert_alignment() > 0 or not _has_displacement(psc))   # Xe2 holds displaced triangles
        if use_vulkan_rt_shade and use_restir:
            print("Note: --restir batch mode does not support --vulkan-rt-shade yet "
                  "(gpu_render_sample has no Vulkan RT interop path) -- using CUDA intersection.")
        var interop_scene = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
        var own_rt_used = False
        var interop_rays_buf_opt: Optional[DeviceBuffer[DType.float32]] = None
        var interop_results_buf_opt: Optional[DeviceBuffer[DType.float32]] = None
        var mesh_material_idx_buf_opt: Optional[DeviceBuffer[DType.uint8]] = None
        var mesh_al_idx_buf_opt: Optional[DeviceBuffer[DType.uint8]] = None
        var instance_base_mesh_buf_opt: Optional[DeviceBuffer[DType.uint8]] = None
        var n_meshes_vk = 0
        var max_rays_vk = Int64(n_pixels) * Int64(WAVEFRONT_BATCH)
        var rtb = _RtBufs()
        if use_vk and xert_alignment() > 0:   # Intel Xe2: the interactive renderer's and the sessions' setup
            try:
                rtb = _rt_wavefront_setup(handle, psc, Int(max_rays_vk))
            except e:
                print("RT hardware (Intel): setup failed:", e)
            use_vk = rtb.on
            interop_rays_buf_opt = rtb.rays
            interop_results_buf_opt = rtb.results
            mesh_material_idx_buf_opt = rtb.mesh_material_idx
            mesh_al_idx_buf_opt = rtb.mesh_al_idx
            instance_base_mesh_buf_opt = rtb.instance_base_mesh
            n_meshes_vk = rtb.n_meshes
        if use_vk and not rtb.on:
            n_meshes_vk = Int(psc[unsafe_offset=0].mesh_count)
            var vmeshes = unsafe_alloc[TriangleMesh](max(n_meshes_vk, 1))
            var point_counts = unsafe_alloc[Int64](max(n_meshes_vk, 1))
            var vidx_counts = unsafe_alloc[Int64](max(n_meshes_vk, 1))
            for i in range(n_meshes_vk):
                vmeshes[unsafe_offset=i] = psc[unsafe_offset=0].meshes[unsafe_offset=i]
                point_counts[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_verts[unsafe_offset=i])
                vidx_counts[unsafe_offset=i] = Int64(psc[unsafe_offset=0].mesh_n_tris[unsafe_offset=i]) * 3

            # Object instancing (project_vulkan_rt_backend memory's
            # "close the Vulkan RT gap" plan, item 1): template_mesh_
            # start/end mark which mesh-index ranges are template-only
            # (excluded from the ordinary BLAS-per-mesh loop, merged
            # instead into their template's own multi-geometry BLAS
            # inside vulkaninterop_rt_create_scene); instance_obj_to_
            # world/instance_template_idx place one TLAS instance per
            # ObjectInstance. Empty (n_templates=0) is byte-identical to
            # the pre-instancing call.
            var n_templates_vk = Int(psc[unsafe_offset=0].blas_count)
            var template_mesh_start_vk = unsafe_alloc[Int64](max(n_templates_vk, 1))
            var template_mesh_end_vk   = unsafe_alloc[Int64](max(n_templates_vk, 1))
            for t in range(n_templates_vk):
                template_mesh_start_vk[unsafe_offset=t] = Int64(psc[unsafe_offset=0].template_mesh_start[unsafe_offset=t])
                template_mesh_end_vk[unsafe_offset=t]   = Int64(psc[unsafe_offset=0].template_mesh_end[unsafe_offset=t])

            var n_instances_vk = Int(psc[unsafe_offset=0].instance_count)
            var instance_o2w_vk = unsafe_alloc[Float32](max(n_instances_vk, 1) * 16)
            var instance_tmpl_idx_vk = unsafe_alloc[Int32](max(n_instances_vk, 1))
            # Precompute each instance's real BASE mesh index (its
            # template's own mstart) here on the host so the GPU decode
            # kernel only needs one array lookup + geometryIndex add --
            # see vulkaninterop_unpack_results_kernel (gpu.mojo).
            var instance_base_mesh_host = unsafe_alloc[Int32](max(n_instances_vk, 1))
            for k in range(n_instances_vk):
                var inst = psc[unsafe_offset=0].instances[unsafe_offset=k]
                for ci in range(16):
                    instance_o2w_vk[unsafe_offset=k * 16 + ci] = inst.obj_to_world()[ci]
                instance_tmpl_idx_vk[unsafe_offset=k] = Int32(inst.blasIdx)
                instance_base_mesh_host[unsafe_offset=k] = psc[unsafe_offset=0].template_mesh_start[unsafe_offset=Int(inst.blasIdx)]

            # Curves: NOT tessellated. Scan the ordinary top-level prim_ids
            # for type==5 (curve) leaf entries -- each becomes one
            # procedural AABB (the union of its piece-group's bounds, same
            # computation finalize_scene already does for the CPU BVH's own
            # leaf bounds). Unlike earlier designs, intersect_batch.comp
            # resolves curve hits itself (real narrow-phase test + commit --
            # see vulkaninterop_rt_create_scene's docstring), so per leaf we
            # upload exactly what it needs to test a candidate and report a
            # hit with no further lookups: curve_idx (p.id1), piece_info
            # (p.id2, already packed first_piece*8+piece_count), and
            # mat_idx (p.materialIndex, which already resolves curve-area-
            # light emissive material selection -- see finalize_scene,
            # pbrt_parser.mojo). curve_data/curve_n_pieces hold each curve's
            # own control points/widths/piece count once (independent of
            # how many leaves reference it).
            var n_curve_leaves_vk = 0
            for i in range(Int(psc[unsafe_offset=0].prim_count)):
                if psc[unsafe_offset=0].prim_ids[unsafe_offset=i].type == PrimKind.curve:
                    n_curve_leaves_vk += 1
            var curve_leaf_aabbs_vk = unsafe_alloc[Float32](max(n_curve_leaves_vk, 1) * 6)
            var curve_leaf_curve_idx_vk = unsafe_alloc[Int32](max(n_curve_leaves_vk, 1))
            var curve_leaf_piece_info_vk = unsafe_alloc[Int32](max(n_curve_leaves_vk, 1))
            var curve_leaf_mat_idx_vk = unsafe_alloc[Int32](max(n_curve_leaves_vk, 1))
            var curve_leaf_write = 0
            for i in range(Int(psc[unsafe_offset=0].prim_count)):
                var p = psc[unsafe_offset=0].prim_ids[unsafe_offset=i]
                if p.type != PrimKind.curve:
                    continue
                var curve = psc[unsafe_offset=0].curves[unsafe_offset=Int(p.id1)]
                var first_piece = Int(p.id2) // 8
                var piece_count = Int(p.id2) % 8
                var (xmin, ymin, zmin, xmax, ymax, zmax) = curve_piece_bounds(curve, first_piece)
                for piece in range(first_piece + 1, first_piece + piece_count):
                    var (pxmin, pymin, pzmin, pxmax, pymax, pzmax) = curve_piece_bounds(curve, piece)
                    xmin = min(xmin, pxmin); ymin = min(ymin, pymin); zmin = min(zmin, pzmin)
                    xmax = max(xmax, pxmax); ymax = max(ymax, pymax); zmax = max(zmax, pzmax)
                var b = curve_leaf_write * 6
                curve_leaf_aabbs_vk[unsafe_offset=b+0] = xmin; curve_leaf_aabbs_vk[unsafe_offset=b+1] = ymin; curve_leaf_aabbs_vk[unsafe_offset=b+2] = zmin
                curve_leaf_aabbs_vk[unsafe_offset=b+3] = xmax; curve_leaf_aabbs_vk[unsafe_offset=b+4] = ymax; curve_leaf_aabbs_vk[unsafe_offset=b+5] = zmax
                curve_leaf_curve_idx_vk[unsafe_offset=curve_leaf_write] = Int32(p.id1)
                curve_leaf_piece_info_vk[unsafe_offset=curve_leaf_write] = Int32(p.id2)
                curve_leaf_mat_idx_vk[unsafe_offset=curve_leaf_write] = Int32(p.materialIndex)
                curve_leaf_write += 1

            var n_curves_vk = Int(psc[unsafe_offset=0].curve_count)
            var curve_data_vk = unsafe_alloc[Float32](max(n_curves_vk, 1) * 14)
            var curve_n_pieces_vk = unsafe_alloc[Int32](max(n_curves_vk, 1))
            for ci in range(n_curves_vk):
                var c = psc[unsafe_offset=0].curves[unsafe_offset=ci]
                var cb = ci * 14
                curve_data_vk[unsafe_offset=cb+0] = c.cp0.x; curve_data_vk[unsafe_offset=cb+1] = c.cp0.y; curve_data_vk[unsafe_offset=cb+2] = c.cp0.z
                curve_data_vk[unsafe_offset=cb+3] = c.cp1.x; curve_data_vk[unsafe_offset=cb+4] = c.cp1.y; curve_data_vk[unsafe_offset=cb+5] = c.cp1.z
                curve_data_vk[unsafe_offset=cb+6] = c.cp2.x; curve_data_vk[unsafe_offset=cb+7] = c.cp2.y; curve_data_vk[unsafe_offset=cb+8] = c.cp2.z
                curve_data_vk[unsafe_offset=cb+9] = c.cp3.x; curve_data_vk[unsafe_offset=cb+10] = c.cp3.y; curve_data_vk[unsafe_offset=cb+11] = c.cp3.z
                curve_data_vk[unsafe_offset=cb+12] = c.width0; curve_data_vk[unsafe_offset=cb+13] = c.width1
                curve_n_pieces_vk[unsafe_offset=ci] = c.n_pieces

            # --rt-hardware: the interop scene is built from the merged geometry (eligible scenes have no instances, curves
            # or spheres, so every other argument is already empty); its acceleration structure then serves the RT cores too.
            var rt_merged = _rtcore_merge(psc)
            var vk_meshes = vmeshes
            var vk_mesh_count = n_meshes_vk
            var vk_point_counts = point_counts
            var vk_idx_counts = vidx_counts
            if rt_merged.valid:
                vk_meshes = rt_merged.meshes
                vk_mesh_count = 1
                vk_point_counts = rt_merged.point_counts
                vk_idx_counts = rt_merged.idx_counts
            var own_rt = (rt_merged.valid or _rtcore_native_wanted(psc)) and not env_on["GONZALES_RTCORE_VULKAN"]()
            own_rt_used = own_rt
            if not own_rt:
                vulkaninterop_rt_set_merge_ordinary(Int32(1) if _rtcore_native_wanted(psc) else Int32(0))
                interop_scene = vulkaninterop_rt_create_scene(
                    vk_meshes, Int64(vk_mesh_count), vk_point_counts, vk_idx_counts,
                    Int64(n_templates_vk), template_mesh_start_vk, template_mesh_end_vk,
                    Int64(n_instances_vk), instance_o2w_vk, instance_tmpl_idx_vk,
                    Int64(n_curve_leaves_vk), curve_leaf_aabbs_vk,
                    curve_leaf_curve_idx_vk, curve_leaf_piece_info_vk, curve_leaf_mat_idx_vk,
                    Int64(n_curves_vk), curve_data_vk, curve_n_pieces_vk,
                    max_rays_vk)
            vmeshes.unsafe_free(); point_counts.unsafe_free(); vidx_counts.unsafe_free()
            template_mesh_start_vk.unsafe_free(); template_mesh_end_vk.unsafe_free()
            instance_o2w_vk.unsafe_free(); instance_tmpl_idx_vk.unsafe_free()
            curve_leaf_aabbs_vk.unsafe_free()
            curve_leaf_curve_idx_vk.unsafe_free(); curve_leaf_piece_info_vk.unsafe_free(); curve_leaf_mat_idx_vk.unsafe_free()
            curve_data_vk.unsafe_free(); curve_n_pieces_vk.unsafe_free()
            # The interop scene holds ONE merged mesh when --rt-hardware is on, so its Vulkan trace cannot report real mesh
            # ids: if the RT cores cannot take over after all (cubin missing), drop to the CUDA software BVH instead.
            var hw_failed = False
            if own_rt or (Int(interop_scene) != 0 and (rt_merged.valid or _rtcore_native_wanted(psc))):
                var rt_hw = (_rtcore_attach_own(rt_merged) if rt_merged.valid else _rtcore_attach_own_native(psc)) if own_rt else (_rtcore_attach(interop_scene, rt_merged) if rt_merged.valid else _rtcore_attach_native(interop_scene, psc))
                if Int(rt_hw) != 0:
                    rtcore_set_active(rt_hw)
                    _rt_curve_clusters(handle, psc)
                    if _instances_in_tlas(psc) and own_rt:
                        _share_instances(handle, rt_hw, psc)
                        n_instances_vk = Int(psc[unsafe_offset=0].instance_count)
                        instance_base_mesh_host.unsafe_free()
                        instance_base_mesh_host = unsafe_alloc[Int32](max(n_instances_vk, 1))
                        for k in range(n_instances_vk):
                            var tk = Int(psc[unsafe_offset=0].instances[unsafe_offset=k].blasIdx)
                            instance_base_mesh_host[unsafe_offset=k] = psc[unsafe_offset=0].template_mesh_start[unsafe_offset=tk] if tk < Int(psc[unsafe_offset=0].blas_count) else Int32(0)
                    # Usable shadow slots: a second one only pays off when a bounce can add a second NEE candidate, i.e. the
                    # scene has more than one kind of light (measured: it costs ~13 ms/spp otherwise).
                    var light_kinds = Int(psc[unsafe_offset=0].area_light_count > Int32(0)) + Int(psc[unsafe_offset=0].infinite_count > Int32(0)) + Int(psc[unsafe_offset=0].distant_count > Int32(0)) + Int(psc[unsafe_offset=0].point_count > Int32(0))
                    # Pruned software structures cannot trace a candidate that finds no free slot: give every candidate one.
                    var rt_pruned = env_on["GONZALES_RT_PRUNE"]() and psc[unsafe_offset=0].instance_count > Int32(0)
                    var usable_slots = 2 if (light_kinds >= 2 or rt_pruned) else 1
                    var has_alpha = _scene_has_alpha(psc)
                    rtcore_set_shadow(Int32(0) if env_on["GONZALES_RTCORE_NOSHADOW"]() else Int32(usable_slots))
                    rtcore_set_alpha(Int32(1) if has_alpha else Int32(0))
                else:
                    hw_failed = True
                    if env_on["GONZALES_RT_PRUNE"]() and psc[unsafe_offset=0].instance_count > Int32(0):
                        print("ERROR: the RT structures failed (out of memory?) and GONZALES_RT_PRUNE left the software BVH without triangles")
                        exit(1)
                    if not own_rt:
                        vulkaninterop_rt_destroy_scene(interop_scene)
            rt_merged.release()
            if (Int(interop_scene) == 0 and not own_rt) or hw_failed:
                print("WARNING: vulkaninterop_rt_create_scene FAILED -- falling back to CUDA intersection")
                use_vk = False
                instance_base_mesh_host.unsafe_free()
            else:
                if own_rt:
                    interop_rays_buf_opt = dev_buf[DType.float32](handle[].ctx, Int(max_rays_vk) * 8)
                    interop_results_buf_opt = dev_buf[DType.float32](handle[].ctx, Int(max_rays_vk) * 8)
                else:
                    var raysPtr = vulkaninterop_rt_get_rays_ptr(interop_scene)
                    var resultsPtr = vulkaninterop_rt_get_results_ptr(interop_scene)
                    interop_rays_buf_opt = DeviceBuffer[DType.float32](handle[].ctx, raysPtr, Int(max_rays_vk) * 8, owning=False)
                    interop_results_buf_opt = DeviceBuffer[DType.float32](handle[].ctx, resultsPtr, Int(max_rays_vk) * 8, owning=False)

                var light_info = _build_mesh_light_info(psc)
                var mesh_material_idx = light_info[0]
                var mesh_al_idx = light_info[1]
                var n_meshes_alloc = max(n_meshes_vk, 1)

                var mmi_buf = dev_buf(handle[].ctx, n_meshes_alloc * size_of[Int64]())
                with mmi_buf.map_to_host() as h:
                    var dst = h.unsafe_ptr().unsafe_bitcast[Int64]()
                    for i in range(n_meshes_vk):
                        dst[unsafe_offset=i] = mesh_material_idx[unsafe_offset=i]
                mesh_material_idx_buf_opt = mmi_buf^

                var mai_buf = dev_buf(handle[].ctx, n_meshes_alloc * size_of[Int32]())
                with mai_buf.map_to_host() as h2:
                    var dst2 = h2.unsafe_ptr().unsafe_bitcast[Int32]()
                    for i in range(n_meshes_vk):
                        dst2[unsafe_offset=i] = mesh_al_idx[unsafe_offset=i]
                mesh_al_idx_buf_opt = mai_buf^

                mesh_material_idx.unsafe_free()
                mesh_al_idx.unsafe_free()

                if n_instances_vk > 0:
                    var ibm_buf = dev_buf(handle[].ctx, n_instances_vk * size_of[Int32]())
                    with ibm_buf.map_to_host() as h3:
                        var dst3 = h3.unsafe_ptr().unsafe_bitcast[Int32]()
                        for k in range(n_instances_vk):
                            dst3[unsafe_offset=k] = instance_base_mesh_host[unsafe_offset=k]
                    instance_base_mesh_buf_opt = ibm_buf^
                instance_base_mesh_host.unsafe_free()

        var hash_bits = UInt64(mix_bits_u64(UInt64(0)))
        var seed_dim0 = UInt32(hash_bits & UInt64(0xFFFFFFFF))
        # See rendering.mojo's matching comment: was a hardcoded 0.
        var seed_dim1 = UInt32(UInt64(mix_bits_u64(UInt64(1))) & UInt64(0xFFFFFFFF))
        # use_vol_restir_reuse joins use_restir's own condition here: both
        # need the "1 sample/pixel per dispatch" gpu_render_sample path
        # instead of gpu_render_wavefront to get persistent per-pixel
        # reservoir state (Phase 7.3, same reasoning as Phase 2/3 below --
        # WAVEFRONT_BATCH concurrent samples/pixel would race a shared
        # reservoir slot).
        var vol_reuse_needs_sample_dispatch = use_restir or use_vol_restir_reuse
        if vol_reuse_needs_sample_dispatch:
            # Architecture change (docs/A2_restir_migration_plan.md, replaces
            # the Phase 3.1 wavefront-persistence attempt, reverted): rather
            # than adapt reservoir reuse to WAVEFRONT_BATCH concurrent
            # samples/pixel/dispatch -- which needs multiple threads per
            # pixel to touch shared reservoir state and, when tried, produced
            # a real, unexplained divergence with no literature precedent to
            # check the design against -- batch --restir now renders 1
            # sample/pixel/dispatch via gpu_render_sample, exactly like
            # --interactive-frames already does (proven correct: no bias,
            # real wins there). This inherits that path's full temporal+
            # spatial reuse for free, at the cost of WAVEFRONT_BATCH-wide
            # batching's throughput (more, smaller kernel launches).
            print("Note: --gpu --restir/--vol-restir-reuse batch mode renders "
                  "1 sample/pixel per dispatch (like --interactive-frames) "
                  "for full reservoir reuse, trading wavefront-batching "
                  "throughput for it.")
            gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n_pixels))
            if use_restir:
                gpu_clear_restir(handle, Int64(n_pixels))
            if use_vol_restir_reuse:
                gpu_clear_restir_vol(handle, Int64(n_pixels))
        gpu_clear_film(handle, Int64(n_pixels))
        var normals_gpu = List[Float32](capacity=n_pixels * 3)
        var depth_gpu = List[Float32](capacity=n_pixels)
        normals_gpu.resize(n_pixels * 3, Float32(0))
        depth_gpu.resize(n_pixels, Float32(0))
        var aux_job = unsafe_alloc[_AuxJob](1)
        aux_job.unsafe_write(_AuxJob(psc, spectral, fw, fh,
            normals_gpu.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            depth_gpu.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()))
        aux_job[unsafe_offset=0].thread.start(_aux_thread_main, aux_job.unsafe_bitcast[UInt8]().unsafe_origin_cast[MutUntrackedOrigin]())
        if vol_reuse_needs_sample_dispatch:
            var prog_gpu = Progress(spp, "spp")
            for si in range(spp):
                gpu_render_sample(
                    handle,
                    psc[unsafe_offset=0].camera_to_world,
                    Int32(si), psc[unsafe_offset=0].log2_spp, psc[unsafe_offset=0].n_base4_digits,
                    seed_dim0, seed_dim1,
                    UInt32(psc[unsafe_offset=0].rng_seed & UInt64(0xFFFFFFFF)),
                    UInt32(psc[unsafe_offset=0].rng_seed >> UInt64(32)),
                    Int64(n_pixels), psc[unsafe_offset=0].max_depth,
                    sample_clamp=psc[unsafe_offset=0].sample_clamp(),
                    use_restir=use_restir, frame_index=si,
                    use_vol_restir_reuse=use_vol_restir_reuse,
                )
                prog_gpu.update(si + 1)
            _ = prog_gpu.finish()
        else:
            # --guide trains an SD-tree over up to 4 iterations (guide.mojo's train_guided, shared with the CPU
            # driver); only diffuse surfaces are guided and only inline (software) shadow rays teach the tree.
            var guided = use_guide and psc[unsafe_offset=0].bvh_node_count > Int32(0)
            var renderer = GpuGuidedRenderer(
                handle, psc, seed_dim0, seed_dim1, n_pixels, spp, guided, use_vk, interop_scene,
                interop_rays_buf_opt^, interop_results_buf_opt^, mesh_material_idx_buf_opt^, mesh_al_idx_buf_opt^,
                n_meshes_vk, instance_base_mesh_buf_opt^)
            renderer.start_ptex()
            if guided:
                var root = psc[unsafe_offset=0].bvh_nodes[unsafe_offset=0]
                print("Path guiding: adaptive SD-tree on the GPU")
                train_guided(renderer, Bounds3f(root.min, root.max), spp)
            elif ckpt.active():
                var ck = Checkpoint(ckpt, psc, "pt")
                ck.add("batch", String(handle[].batch))
                var finished = False
                try:
                    if renderer.ptex_on:
                        raise Error("--checkpoint/--resume: not with Ptex demand paging (withheld samples are not saved)")
                    finished = renderer.render_checkpointed(ck, spp)
                except e:
                    print("Error:", e)
                    ret = Int32(-1)
                if not finished:
                    aux_job[unsafe_offset=0].thread.join()
                    _ = aux_job.unsafe_take_pointee()
                    aux_job.unsafe_free()
                    mojo_parsed_free(psc)
                    return ret
            else:
                renderer.render_samples(0, spp)
            _ = renderer.progress.finish()
            if renderer.ptex_on and handle[].textures.tiled:
                ref tc = handle[].textures.tile_cache
                print("Ptex tiles:", tc.loaded, "tile(s) loaded,", tc.evicted, "freed,", tc.denied, "found no room;",
                      tc.n_slots - len(tc.free), "of", tc.n_slots, "slots (" + String(tc.n_slots * 13068 // (1024 * 1024)) + " MB);",
                      renderer.ptex_redone, "sample(s) rendered again; waited", Float64(Int(renderer.ptex_seconds * 100.0)) / 100.0, "s")
            elif renderer.ptex_on:
                print("Ptex paging:", handle[].textures.ptex_cache.loaded, "face(s) loaded,", handle[].textures.ptex_cache.evicted,
                      "evicted,", handle[].textures.ptex_cache.denied, "found no room; pool",
                      (handle[].textures.ptex_cache.top - handle[].textures.ptex_cache.dead) * 3 // (1024 * 1024), "of",
                      handle[].textures.ptex_cache.cap * 3 // (1024 * 1024), "MB;", renderer.ptex_redone,
                      "sample(s) rendered again; waited", Float64(Int(renderer.ptex_seconds * 100.0)) / 100.0, "s")
            if renderer.ptex_on:
                renderer.ptex_scratch.unsafe_free(); renderer.ptex_si_of.unsafe_free()
        if use_vk and not rtb.on:
            var rt_hw_end = rtcore_active()
            if Int(rt_hw_end) != 0:
                rtcore_destroy(rt_hw_end)
            if not own_rt_used:
                vulkaninterop_rt_destroy_scene(interop_scene)
        var denoised_gpu = List[Float32](capacity=n_pixels * 3)
        var albedo_gpu   = List[Float32](capacity=n_pixels * 3)
        denoised_gpu.resize(n_pixels * 3, Float32(0))
        albedo_gpu.resize(n_pixels * 3, Float32(0))
        if rtb.on:
            gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n_pixels), rtb.rays, rtb.results,
                                rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh)
        else:
            gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n_pixels))
        _gpu_resolve(handle, psc, denoised_gpu.unsafe_ptr(), n_pixels, spp, not no_denoise)
        # The image before denoising, for the .noisy.exr sidecar: the same
        # normalize pass without the a-trous blur (it only reads the film).
        var noisy_gpu = List[Float32](capacity=n_pixels * 3)
        noisy_gpu.resize(n_pixels * 3, Float32(0))
        if not no_denoise:
            _gpu_resolve(handle, psc, noisy_gpu.unsafe_ptr(), n_pixels, spp, False)
        gpu_download_albedo(handle, albedo_gpu.unsafe_ptr(), Int64(n_pixels))
        var inv_spp = Float32(1.0) / Float32(spp)
        for i in range(n_pixels * 3):
            albedo_gpu[i] *= inv_spp
        if not own_rt_used and not rtb.on:      # freeing the scene spins forever after an own-structure render of a large scene: leave it to process exit
            gpu_free_scene(handle)
        # Normals and depth for the output layers: the same host first-hit pass every other driver uses
        # (render_aux_buffers), started before the render.
        aux_job[unsafe_offset=0].thread.join()
        _ = aux_job.unsafe_take_pointee()
        aux_job.unsafe_free()
        _ = write_render_outputs(psc, denoised_gpu.unsafe_ptr(), noisy_gpu.unsafe_ptr(), not no_denoise,
                                 albedo_gpu.unsafe_ptr(), normals_gpu.unsafe_ptr(), depth_gpu.unsafe_ptr())
        # the buffers and results are freed automatically
        mojo_parsed_free(psc)
        return Int32(0)
    elif psc[unsafe_offset=0].prim_count == 0 and psc[unsafe_offset=0].sphere_count == 0:
        # Analytic spheres are NOT in prim_count -- they live in their own flat
        # psc[0].spheres array (see bvh.mojo's test_spheres), so a scene whose
        # only geometry is Shape "sphere" has prim_count == 0 and was rejected
        # outright. Same mesh-only assumption as the primId.type==4 bug class.
        print("Warning: scene has no geometry, skipping render")
        mojo_parsed_free(psc)
        return Int32(0)
    elif use_vcm:
        var sd = mojo_parsed_scene_descriptor(psc, spectral, host_textures=True)
        var n_photons = _resolve_vcm_photons(vcm_photons, n_pixels)
        var resolved_vcm_spp = _resolve_vcm_spp(vcm_spp, psc[unsafe_offset=0].samples_per_pixel)
        var ret = vcm_render(psc, sd[unsafe_offset=0], resolved_vcm_spp, n_photons, no_denoise, verbose)
        sd.unsafe_free()
        mojo_parsed_free(psc)
        return ret
    elif use_sppm:
        var sd = mojo_parsed_scene_descriptor(psc, spectral, host_textures=True)
        var resolved = _resolve_sppm_params(psc, sd[unsafe_offset=0], sppm_photons, sppm_radius)
        var ret = sppm_render(
            psc, sd[unsafe_offset=0],
            Int(sppm_passes), Int(resolved[0]), resolved[1],
            no_denoise, verbose, use_jb, jb_spacing, jb_near,
        )
        sd.unsafe_free()
        mojo_parsed_free(psc)
        return ret
    else:
        var zero = TileResult(
            estimate=RGB(Float32(0)),
            albedo=RGB(Float32(0)),
            filterWeight=Float32(0), pixelX=Int32(0), pixelY=Int32(0))
        for _ in range(n_pixels):
            results.append(zero)
        var sd = mojo_parsed_scene_descriptor(psc, spectral, host_textures=True)

        if use_guide and psc[unsafe_offset=0].bvh_node_count > Int32(0):
            # ── Guided rendering: guide.mojo's train_guided, the schedule the GPU driver also uses ──
            var root = psc[unsafe_offset=0].bvh_nodes[unsafe_offset=0]
            var spp = Int(psc[unsafe_offset=0].samples_per_pixel)
            print("Path guiding: adaptive SD-tree, up to 4 iterations")
            var t0_g = perf_counter_ns()
            var cpu_renderer = CpuGuidedRenderer(
                psc, sd, results.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), sobol_matrices, fw, fh, n_pixels)
            train_guided(cpu_renderer, Bounds3f(root.min, root.max), spp)
            var total_g = Float64(perf_counter_ns() - t0_g) / 1.0e9
            print("Path guiding done in " + fmt_time(total_g) + "                ")
        else:
            # ── Standard single-call rendering ───────────────────────────────
            var sp = TileSamplerParams(
                sobolMatrices=sobol_matrices,
                rngSeed=psc[unsafe_offset=0].rng_seed,
                sobolSeed=Int32(0),
                log2SamplesPerPixel=psc[unsafe_offset=0].log2_spp,
                nBase4Digits=psc[unsafe_offset=0].n_base4_digits,
                samplesPerPixel=psc[unsafe_offset=0].samples_per_pixel,
                filterSigma=psc[unsafe_offset=0].filter_sigma,
                filterSupportX=psc[unsafe_offset=0].filter_support_x,
                filterSupportY=psc[unsafe_offset=0].filter_support_y,
                filterNormX=psc[unsafe_offset=0].filter_norm_x,
                filterNormY=psc[unsafe_offset=0].filter_norm_y,
                filterWeight=psc[unsafe_offset=0].filter_weight,
                filterType=psc[unsafe_offset=0].filter_type,
                sampleIndexOffset=Int32(0),
                lens=psc[unsafe_offset=0].camera_lens(),
            )
            var sp_ptr = OwnedPointer[TileSamplerParams](sp)
            render_all_tiles(
                psc[unsafe_offset=0].raster_to_camera, psc[unsafe_offset=0].camera_to_world,
                Int32(0), Int32(0), fw, fh,
                CPU_TILE_SIZE, CPU_TILE_SIZE,
                sp_ptr.ptr(), sd, results.unsafe_ptr(), psc[unsafe_offset=0].max_depth,
                quiet=False, guide_read=null_guide(),
                write_guides=Pointer[GuideGrid, MutUntrackedOrigin].unsafe_dangling(), n_write_guides=0,
                use_restir=use_restir, use_gi=use_restir and use_restir_gi)
            # sp_ptr freed automatically

        # Unjittered normals and depth for edge-preserving denoising.
        var normals  = List[Float32](capacity=n_pixels * 3)
        var dept     = List[Float32](capacity=n_pixels)
        for _ in range(n_pixels * 3): normals.append(Float32(0))
        for _ in range(n_pixels):     dept.append(Float32(0))
        render_aux_buffers(
            psc[unsafe_offset=0].raster_to_camera, psc[unsafe_offset=0].camera_to_world,
            Int32(0), Int32(0), fw, fh, sd,
            normals.unsafe_ptr(), dept.unsafe_ptr())
        sd.unsafe_free()

        # Normalize → beauty/albedo → denoise with normals+depth → write
        var beauty   = List[Float32](capacity=n_pixels * 3)
        var albedo   = List[Float32](capacity=n_pixels * 3)
        var denoised = List[Float32](capacity=n_pixels * 3)
        for _ in range(n_pixels * 3): beauty.append(Float32(0)); albedo.append(Float32(0)); denoised.append(Float32(0))
        normalize_film(results.unsafe_ptr(), Int32(n_pixels),
                            psc[unsafe_offset=0].film_iso, psc[unsafe_offset=0].film_max_comp,
                            beauty.unsafe_ptr(), albedo.unsafe_ptr())
        apply_film_sensor(beauty.unsafe_ptr(), n_pixels, psc[unsafe_offset=0].film_exposuretime, psc[unsafe_offset=0].film_wb)
        if no_denoise:
            # --no-denoise: write the normalized beauty directly (raw render).
            for i in range(n_pixels * 3): denoised[i] = beauty[i]
        else:
            denoise(beauty.unsafe_ptr(), albedo.unsafe_ptr(),
                    normals.unsafe_ptr(), dept.unsafe_ptr(),
                    fw, fh, denoised.unsafe_ptr(),
                    Int32(5), Float32(4.0), Float32(0.1), Float32(0.3), Float32(0.05))
        _ = write_render_outputs(psc, denoised.unsafe_ptr(), beauty.unsafe_ptr(), not no_denoise,
                                 albedo.unsafe_ptr(), normals.unsafe_ptr(), dept.unsafe_ptr())
        # beauty, albedo, denoised, normals, dept freed automatically
    mojo_parsed_free(psc)
    return Int32(0)


def render_interactive(
    path: Pointer[UInt8, MutUntrackedOrigin],
    sobol: Pointer[UInt32, MutUntrackedOrigin],
    use_gpu: Bool,
    spectral: SpectralHandle = null_spectral_handle(),
    fullscreen: Bool = False,
    var override_w: Int32 = Int32(0), var override_h: Int32 = Int32(0),
    spp_override: Int32 = Int32(0),
    seed_override: Int64 = Int64(-1),
    verbose: Bool = False,
    use_restir: Bool = False,
    # Phase 4: ReSTIR GI, CPU only (matches use_restir's own use_gpu scope
    # here), requires use_restir (no effect alone -- see parse_and_render's
    # own warning for the batch path). No temporal/spatial reservoir reuse
    # here -- see the comment above restir_buf_a/b's declaration for why
    # (a real energy-bias bug found and reverted). use_gi still enables
    # per-frame generate+resolve with no reuse, same as batch mode.
    use_restir_gi: Bool = False,
    # Phase 6: ReSTIR SMS temporal reuse for glass-caustic MNEE probing
    # (shading.mojo's sms_temporal_step), CPU only, INDEPENDENT of
    # use_restir (unlike use_restir_gi, which requires it) -- see
    # _shade_diffuse_nee's own docstring for the known use_restir-
    # combination gap (bounce 0 goes through di_temporal_step instead of
    # _nee_area_lights when both are active, so SMS-ReSTIR's bounce-0
    # reuse doesn't run in that combination yet). Real, working
    # temporal-only reservoir reuse (no spatial yet) -- see
    # project_sms_restir_phase6 memory.
    use_sms_restir: Bool = False,
    # Phase 7.3: volume-scatter TEMPORAL reuse (no spatial), CPU and GPU
    # both -- see project_restir_migration memory's "7.3" section and
    # parse_and_render's matching flag. INDEPENDENT of use_restir.
    use_vol_restir_reuse: Bool = False,
    headless_frames: Int32 = Int32(0),
):
    if use_gpu and not gpu_available():
        print("No GPU available — compile with --target-accelerator sm_86 or similar")
        return
    if use_restir_gi and not use_restir:
        print("--restir-gi: no effect without --restir")
    if use_restir_gi and use_gpu:
        print("--restir-gi: CPU only so far, no effect combined with --gpu")
    if use_sms_restir and use_gpu:
        print("--sms-restir: CPU only so far, no effect combined with --gpu")

    var psc = mojo_parse_scene_any(path, verbose)
    if not _is_real_ptr[ParsedScene_Mojo](psc):
        print("Failed to parse scene")
        return
    if fullscreen and override_w <= 0 and override_h <= 0:
        var monitor = viewer_monitor_size()      # fullscreen without --resolution: the monitor's native size
        override_w = monitor[0]
        override_h = monitor[1]
    if override_w > 0 or override_h > 0:
        var eff_w = override_w
        var eff_h = override_h
        # See parse_and_render's identical comment: --width/--height alone
        # used to be silently dropped, rendering at the scene's native
        # resolution instead. Derive the missing side from native aspect.
        if eff_w <= 0:
            eff_w = Int32(Int(eff_h) * Int(psc[unsafe_offset=0].film_w) / max(Int(psc[unsafe_offset=0].film_h), 1))
        if eff_h <= 0:
            eff_h = Int32(Int(eff_w) * Int(psc[unsafe_offset=0].film_h) / max(Int(psc[unsafe_offset=0].film_w), 1))
        resize_film(psc, eff_w, eff_h)

    mojo_apply_overrides(psc, spp_override, Int32(0), Int32(0), seed_override)

    var fw = psc[unsafe_offset=0].film_w
    var fh = psc[unsafe_offset=0].film_h
    var n_pixels = Int(fw) * Int(fh)

    # The window comes first: Vulkan allocates its texture outside the CUDA pool, which the scene and the RT structures may fill.
    var title_len: Int
    var title_str: String
    if use_gpu:
        title_str = "gonzales GPU"
        title_len = 12
    else:
        title_str = "gonzales"
        title_len = 8
    var title_buf = unsafe_alloc[UInt8](title_len + 1)
    var ts = title_str.unsafe_ptr()
    for i in range(title_len):
        title_buf[unsafe_offset=i] = ts[unsafe_offset=i]
    title_buf[unsafe_offset=title_len] = UInt8(0)
    var v = viewer_create(fw, fh, title_buf, Int32(1) if fullscreen else Int32(0))
    title_buf.unsafe_free()
    if Int(v) == 0:
        print("Failed to create viewer window")
        mojo_parsed_free(psc)
        return
    var handle = Pointer[GpuSceneHandle, MutUntrackedOrigin].unsafe_dangling()
    if use_gpu:
        handle = gpu_upload_scene(psc, sobol, n_pixels, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y, spectral.cie_z, spectral.d65, _kernels_ready(None), restir_di=False, restir_vol=False, instances_external=_instances_in_tlas(psc))
        if not _is_real_ptr(handle):
            viewer_destroy(v)
            mojo_parsed_free(psc)
            return
    var rtb = _RtBufs()
    if use_gpu and env_on["GONZALES_RTCORE"]() and not use_restir and not _motion_off_rt(psc, True):
        try:
            rtb = _rt_wavefront_setup(handle, psc, n_pixels * WAVEFRONT_BATCH)
        except e:
            print("RT hardware: setup failed, using the CUDA intersection:", e)
        if rtb.on:
            print("RT hardware: interactive frames trace on the RT cores")

    if not use_gpu and psc[unsafe_offset=0].prim_count == 0 and psc[unsafe_offset=0].sphere_count == 0:
        # See the batch-path guard above: analytic spheres are not counted in
        # prim_count.
        print("Warning: scene has no geometry, skipping render")
        viewer_destroy(v)
        mojo_parsed_free(psc)
        return

    var c2w = psc[unsafe_offset=0].camera_to_world
    var cam_buf = OwnedPointer[CameraState](CameraState(
        position=Point3f(c2w[unsafe_offset=12], c2w[unsafe_offset=13], c2w[unsafe_offset=14]),
        direction=Vec3f(c2w[unsafe_offset=8],  c2w[unsafe_offset=9],  c2w[unsafe_offset=10]),
        up=Vec3f(c2w[unsafe_offset=4],  c2w[unsafe_offset=5],  c2w[unsafe_offset=6]),
        cameraChanged=Int32(0),
    ))
    viewer_set_camera_state(v, cam_buf.ptr())

    var c2w_buf = List[Float32](capacity=16)
    for i in range(16): c2w_buf.append(c2w[unsafe_offset=i])
    # Texture footprints as pbrt scales them at 16 samples (a quarter pixel): Ptex streaming asks for that resolution.
    # GONZALES_TEX_SPP=1 asks for the pixel's own (4% frame time on the island instead of 19%, blurrier close up).
    var FP_SPP = 16
    try:
        FP_SPP = env_int["GONZALES_TEX_SPP"](16)
    except:
        pass
    if use_gpu:
        handle[].cam_fp = camera_footprint(psc[unsafe_offset=0].raster_to_camera,
            c2w_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int(fw), Int(psc[unsafe_offset=0].film_h), FP_SPP)

    var results  = List[TileResult](capacity=n_pixels)
    var beauty   = List[Float32](capacity=n_pixels * 3)
    var albedo   = List[Float32](capacity=n_pixels * 3)
    var denoised = List[Float32](capacity=n_pixels * 3)
    for _ in range(n_pixels):
        results.append(TileResult(
            estimate=RGB(Float32(0)),
            albedo=RGB(Float32(0)),
            filterWeight=Float32(0), pixelX=Int32(0), pixelY=Int32(0)))
    for _ in range(n_pixels * 3): beauty.append(Float32(0)); albedo.append(Float32(0)); denoised.append(Float32(0))
    var frame_count = 0

    # Mode-specific buffers — dangling until allocated below
    var sd           = Pointer[SceneView, MutUntrackedOrigin].unsafe_dangling()
    # Phase 2.3+2.5 (docs/A2_restir_migration_plan.md): two persistent
    # DIReservoir buffers per pixel, ping-ponged each frame -- CPU-only
    # (--restir has no GPU wiring yet, see restir_di.mojo's header).
    # Double-buffered (not read+written in place) because render_all_tiles
    # parallelizes per-tile: Phase 2.5's spatial reuse reads NEIGHBOR
    # pixels' reservoirs, which may live in a different, concurrently
    # running tile. Reading only from `restir_read` (strictly the PREVIOUS
    # frame's fully-resolved buffer, never touched again until it becomes
    # next frame's write target) and writing only to `restir_write` (each
    # pixel written by exactly one thread, at 1 spp/frame) makes both
    # race-free without any locking. Swapped after each frame completes,
    # below.
    var restir_buf_a = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var restir_buf_b = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var restir_read  = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var restir_write = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var gi_buf_a = Pointer[GIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var gi_buf_b = Pointer[GIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var gi_read  = Pointer[GIReservoir, MutUntrackedOrigin].unsafe_dangling()
    var gi_write = Pointer[GIReservoir, MutUntrackedOrigin].unsafe_dangling()
    # Phase 6: ping-ponged SMSReservoir buffers, same race-free scheme as
    # restir_buf_a/b and gi_buf_a/b above -- SMS_MAX_FINALIZED_WEIGHT
    # (shading.mojo) was applied proactively from the start (not
    # discovered via a live bug this time, unlike DI/GI's own history),
    # so no separate bug-fix narrative applies here.
    var sms_buf_a = Pointer[SMSReservoir, MutUntrackedOrigin].unsafe_dangling()
    var sms_buf_b = Pointer[SMSReservoir, MutUntrackedOrigin].unsafe_dangling()
    var sms_read  = Pointer[SMSReservoir, MutUntrackedOrigin].unsafe_dangling()
    var sms_write = Pointer[SMSReservoir, MutUntrackedOrigin].unsafe_dangling()
    # Phase 7.3: ping-ponged VolReservoir buffers, same race-free scheme as
    # restir_buf_a/b above -- INDEPENDENT of use_restir, matching
    # use_sms_restir's own independence (this is the medium sampler's own
    # NEE, not DI's). TEMPORAL ONLY: no G-buffer pointers are threaded
    # through (see render_all_tiles's vol_io construction below), so
    # vol_temporal_spatial_combine's spatial pass self-disables, mirroring
    # the GPU wiring's own scope exactly (commit 1685154c).
    var vol_buf_a = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
    var vol_buf_b = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
    var vol_read  = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
    var vol_write = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
    # Phase 4: ping-ponged GIReservoir buffers, same scheme as
    # restir_buf_a/b above (race-free for the same reason: read only from
    # `gi_read`, write only to `gi_write`, swapped after each frame).
    # History: a first attempt at real temporal/spatial reuse here showed
    # energy growing without bound over successive frames on cornell-box.
    # Root-caused to two real bugs in restir_gi.mojo (both fixed, see that
    # file's own history/comments): (1) gi_target_pdf wrongly included a
    # cos_x2/dist_sq geometric falloff that gi_resolve's own contribution
    # never has (`lo` is already outgoing radiance toward x1, not an
    # area-measure quantity needing that conversion -- the mismatch is
    # invisible for a single unstreamed candidate but explodes once real
    # reuse combines candidates with different cos_x2/dist_sq); (2) even
    # after that fix, reservoir_combine's own weight formula (shared with
    # DI, reservoir.mojo) feeds a source reservoir's finalized state.w back
    # into future combines, so one rare near-degenerate-geometry outlier
    # compounds into unbounded growth over enough frames -- GI_MAX_FINALIZED_WEIGHT
    # (restir_gi.mojo) bounds this defensively. See project_restir_migration
    # memory for the full debugging story, including a separate,
    # pre-existing bug discovered along the way: plain --restir (no GI at
    # all) ALSO shows unbounded growth at high frame counts (~128+) on this
    # same scene -- a DI-only issue in reservoir.mojo/restir_di.mojo,
    # unrelated to and not fixed by this session's GI work.
    var accum        = List[Float32]()
    var albedo_acc   = List[Float32]()
    var normals_int  = List[Float32]()
    var depth_int    = List[Float32]()
    # Phase 0.3 G-buffer extension (normals_int/depth_int above cover the
    # denoiser's own two). Phase 2.5 needs both: material ID for the
    # neighbour-rejection test, world position for the Z normalization,
    # which re-evaluates the target function at a NEIGHBOUR's shading point
    # and so needs that point. Nothing else in render_interactive reads them.
    var material_id_int = List[Int32]()
    var world_pos_int   = List[Float32]()
    var sp_int     = OwnedPointer[TileSamplerParams](TileSamplerParams(
        sobolMatrices=sobol,
        rngSeed=UInt64(0), sobolSeed=Int32(0),
        log2SamplesPerPixel=Int32(0), nBase4Digits=Int32(1),
        samplesPerPixel=Int32(1),
        filterSigma=psc[unsafe_offset=0].filter_sigma,
        filterSupportX=psc[unsafe_offset=0].filter_support_x,
        filterSupportY=psc[unsafe_offset=0].filter_support_y,
        filterNormX=psc[unsafe_offset=0].filter_norm_x,
        filterNormY=psc[unsafe_offset=0].filter_norm_y,
        filterWeight=psc[unsafe_offset=0].filter_weight,
        filterType=psc[unsafe_offset=0].filter_type,
        sampleIndexOffset=Int32(0),
        lens=psc[unsafe_offset=0].camera_lens(),
    ))

    if use_gpu:
        gpu_clear_film(handle, Int64(n_pixels))
        if use_restir:
            gpu_clear_restir(handle, Int64(n_pixels))
        if use_vol_restir_reuse:
            gpu_clear_restir_vol(handle, Int64(n_pixels))
        gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n_pixels), rtb.rays, rtb.results, rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh)
    else:
        sd = mojo_parsed_scene_descriptor(psc, spectral, host_textures=True)
        for _ in range(n_pixels * 3):
            accum.append(Float32(0))
            albedo_acc.append(Float32(0))
            normals_int.append(Float32(0))
        for _ in range(n_pixels):
            depth_int.append(Float32(0))
        # World position + material id are the half of the G-buffer that only
        # a SPATIAL-reuse driver needs, and DI is no longer the only one --
        # GI and SMS both take neighbour taps now. Sizing these under
        # `use_restir` alone left the other two holding a dangling pointer,
        # which their own null-safety checks then read as "no G-buffer" and
        # skipped spatial reuse entirely, silently.
        if use_restir or use_restir_gi or use_sms_restir or use_vol_restir_reuse:
            for _ in range(n_pixels):
                material_id_int.append(Int32(-1))
            for _ in range(n_pixels * 3):
                world_pos_int.append(Float32(0))
        if use_restir:
            restir_buf_a = unsafe_alloc[DIReservoir](n_pixels)
            restir_buf_b = unsafe_alloc[DIReservoir](n_pixels)
            for i in range(n_pixels):
                restir_buf_a[unsafe_offset=i] = di_reservoir_init()
                restir_buf_b[unsafe_offset=i] = di_reservoir_init()
            restir_read = restir_buf_a
            restir_write = restir_buf_b
            if use_restir_gi:
                gi_buf_a = unsafe_alloc[GIReservoir](n_pixels)
                gi_buf_b = unsafe_alloc[GIReservoir](n_pixels)
                for i in range(n_pixels):
                    gi_buf_a[unsafe_offset=i] = gi_reservoir_init()
                    gi_buf_b[unsafe_offset=i] = gi_reservoir_init()
                gi_read = gi_buf_a
                gi_write = gi_buf_b
        if use_sms_restir:
            # Independent of use_restir (unlike use_restir_gi above) --
            # SMS-ReSTIR only ever touches _nee_area_lights' own glass-
            # probing branch, not ReSTIR DI's reservoir path.
            sms_buf_a = unsafe_alloc[SMSReservoir](n_pixels)
            sms_buf_b = unsafe_alloc[SMSReservoir](n_pixels)
            for i in range(n_pixels):
                sms_buf_a[unsafe_offset=i] = sms_reservoir_init()
                sms_buf_b[unsafe_offset=i] = sms_reservoir_init()
            sms_read = sms_buf_a
            sms_write = sms_buf_b
        if use_vol_restir_reuse:
            # Independent of use_restir, same reasoning as use_sms_restir
            # above -- the medium sampler's own NEE.
            vol_buf_a = unsafe_alloc[VolReservoir](n_pixels)
            vol_buf_b = unsafe_alloc[VolReservoir](n_pixels)
            for i in range(n_pixels):
                vol_buf_a[unsafe_offset=i] = vol_reservoir_init()
                vol_buf_b[unsafe_offset=i] = vol_reservoir_init()
            vol_read = vol_buf_a
            vol_write = vol_buf_b

    var zero = TileResult(
        estimate=RGB(Float32(0)),
        albedo=RGB(Float32(0)),
        filterWeight=Float32(0), pixelX=Int32(0), pixelY=Int32(0))

    var headless = headless_frames > Int32(0)
    var frame_log = env_on["GONZALES_FRAME_LOG"]()
    # Test hook: slide the headless camera sideways by this much each frame (film restarts every frame).
    var move_step = Float32(0)
    if headless and env_on["GONZALES_TEST_MOVE"]():
        try:
            move_step = Float32(Float64(env_str["GONZALES_TEST_MOVE"]()))
        except:
            pass
    var t_render = 0; var t_denoise = 0; var t_sensor = 0; var t_present = 0
    # GONZALES_BENCH=<warm-up frames>: headless ray and time counts over the frames after them.
    var bench_warm = 0; var bench_render = 0
    if headless and env_on["GONZALES_BENCH"]():
        try:
            bench_warm = Int(env_str["GONZALES_BENCH"]())
        except:
            pass
    # Ptex streaming: frames show what is resident; between frames the faces they asked for load in the background.
    var ptex_live = use_gpu and len(handle[].textures.ptex_bufs) > 0
    var ptex_next = 0; var ptex_ns = 0; var ptex_rooms = 0; var ptex_reqs = 0
    var ptex_t = List[Int](length=3, fill=0)   # ns in finish, make-room, poll
    if ptex_live:
        try:
            gpu_ptex_stream_start(handle)
        except:
            ptex_live = False
    while (not headless and not viewer_should_close(v)) or (headless and frame_count < Int(headless_frames)):
        if not headless:
            viewer_poll_events(v)
            viewer_get_camera_state(v, result=cam_buf.ptr())
            if cam_buf[].cameraChanged != Int32(0):
                frame_count = 0
                build_camera_to_world(cam_buf.ptr(), c2w_buf.unsafe_ptr())
                if use_gpu:
                    handle[].cam_fp = camera_footprint(psc[unsafe_offset=0].raster_to_camera,
                        c2w_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int(fw), Int(psc[unsafe_offset=0].film_h), FP_SPP)
                    gpu_clear_film(handle, Int64(n_pixels))
                    if use_restir:
                        # Same invalidation rule as the CPU path: a stale
                        # reservoir after a camera move describes a different
                        # shading point (identity reprojection).
                        gpu_clear_restir(handle, Int64(n_pixels))
                    if use_vol_restir_reuse:
                        gpu_clear_restir_vol(handle, Int64(n_pixels))
                    gpu_gen_aux_buffers(handle, c2w_buf.unsafe_ptr(), Int64(n_pixels), rtb.rays, rtb.results, rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh)
                else:
                    for i in range(n_pixels * 3):
                        accum[i]      = Float32(0)
                        albedo_acc[i] = Float32(0)
                    if use_restir:
                        # Reservoir invalidation on camera move (fact #2,
                        # docs/A2_restir_migration_plan.md) -- identity
                        # reprojection is only valid for a static camera; a
                        # stale reservoir after a move would reuse a light
                        # candidate resampled for a different view. Reset
                        # both buffers -- which one is "read" vs "write" is
                        # irrelevant right after both are identically empty.
                        for i in range(n_pixels):
                            restir_buf_a[unsafe_offset=i] = di_reservoir_init()
                            restir_buf_b[unsafe_offset=i] = di_reservoir_init()
                        if use_restir_gi:
                            for i in range(n_pixels):
                                gi_buf_a[unsafe_offset=i] = gi_reservoir_init()
                                gi_buf_b[unsafe_offset=i] = gi_reservoir_init()
                    if use_sms_restir:
                        # Same identity-reprojection invalidation rule,
                        # independent of use_restir.
                        for i in range(n_pixels):
                            sms_buf_a[unsafe_offset=i] = sms_reservoir_init()
                            sms_buf_b[unsafe_offset=i] = sms_reservoir_init()
                    if use_vol_restir_reuse:
                        for i in range(n_pixels):
                            vol_buf_a[unsafe_offset=i] = vol_reservoir_init()
                            vol_buf_b[unsafe_offset=i] = vol_reservoir_init()
        elif move_step != Float32(0) and use_gpu and frame_count > 0:
            var cp = c2w_buf.unsafe_ptr()
            for k in range(3):
                cp[unsafe_offset=12 + k] = cp[unsafe_offset=12 + k] + cp[unsafe_offset=k] * move_step
            handle[].cam_fp = camera_footprint(psc[unsafe_offset=0].raster_to_camera,
                cp.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int(fw), Int(psc[unsafe_offset=0].film_h), FP_SPP)
            gpu_clear_film(handle, Int64(n_pixels))
            gpu_gen_aux_buffers(handle, cp, Int64(n_pixels), rtb.rays, rtb.results, rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh)
        # headless: camera is never polled, so it never "changes" -- every
        # frame accumulates onto the same static view, exactly the
        # steady-state case temporal reuse (Phase 2.3) needs to be verified
        # against via ordinary render-diffing.

        if use_gpu:
            comptime log2spp_i = 16
            comptime n_base4_i = 8
            var si = Int32(frame_count % 65536)
            var t_r = perf_counter_ns()
            handle[].bench[unsafe_offset=7] = 1 if (bench_warm > 0 and frame_count == bench_warm - 2 and env_on["GONZALES_RAY_DUMP"]()) else 0
            if rtb.on:
                gpu_render_wavefront(
                    handle, c2w_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                    si, Int32(1), Int32(log2spp_i), Int32(n_base4_i),
                    UInt32(0), UInt32(0),
                    UInt32(frame_count & 0xFFFFFFFF), UInt32(0),
                    Int64(n_pixels), psc[unsafe_offset=0].max_depth,
                    psc[unsafe_offset=0].sample_clamp(),
                    True, Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), rtb.rays, rtb.results,
                    rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh,
                )
            else:
                gpu_render_sample(
                    handle, c2w_buf.unsafe_ptr(),
                    si, Int32(log2spp_i), Int32(n_base4_i),
                    UInt32(0), UInt32(0),
                    UInt32(frame_count & 0xFFFFFFFF), UInt32(0),
                    Int64(n_pixels), psc[unsafe_offset=0].max_depth,
                    use_restir=use_restir, frame_index=frame_count,
                    use_vol_restir_reuse=use_vol_restir_reuse,
                )
            frame_count += 1
            if ptex_live:
                var t_p = Int(perf_counter_ns())
                try:
                    if handle[].textures.ptex_cache.loading:
                        if handle[].textures.ptex_cache.ready():
                            _ = gpu_ptex_stream_finish(handle)
                            ptex_t[0] += Int(perf_counter_ns()) - t_p
                    elif handle[].textures.ptex_cache.denied_now > 0 and t_p >= ptex_next:
                        # The pool is full: a full read-back of the used bits, at most once a second.
                        gpu_ptex_make_room(handle)
                        ptex_rooms += 1
                        ptex_next = Int(perf_counter_ns()) + 1_000_000_000
                        ptex_t[1] += Int(perf_counter_ns()) - t_p
                    else:
                        ptex_reqs += gpu_ptex_poll(handle)
                        ptex_t[2] += Int(perf_counter_ns()) - t_p
                except:
                    ptex_live = False
                ptex_ns += Int(perf_counter_ns()) - t_p
            t_render += Int(perf_counter_ns() - t_r)
            bench_render += Int(perf_counter_ns() - t_r)
            if frame_count == bench_warm:
                bench_render = 0
                for bi in range(3): handle[].bench[unsafe_offset=bi] = 0
                for bi in range(4, 7): handle[].bench[unsafe_offset=bi] = 0
            var t_a = perf_counter_ns()
            gpu_atrous_denoise(handle, denoised.unsafe_ptr(), Int64(n_pixels),
                                    Int32(1 if move_step != Float32(0) else frame_count),
                                    psc[unsafe_offset=0].film_iso, psc[unsafe_offset=0].film_max_comp,
                                    apply_denoise=(headless and not env_on["GONZALES_NO_DENOISE"]()) or (not headless and viewer_denoise_enabled(v) != Int32(0)), min_passes=5)
            var t_b = perf_counter_ns()
            apply_film_sensor(denoised.unsafe_ptr(), n_pixels, psc[unsafe_offset=0].film_exposuretime, psc[unsafe_offset=0].film_wb)
            t_denoise += Int(t_b - t_a); t_sensor += Int(perf_counter_ns() - t_b)
        else:
            sp_int[] = TileSamplerParams(
                sobolMatrices=sobol,
                rngSeed=UInt64(frame_count),
                sobolSeed=Int32(frame_count % 65536),
                log2SamplesPerPixel=Int32(0),
                nBase4Digits=Int32(1),
                samplesPerPixel=Int32(1),
                filterSigma=psc[unsafe_offset=0].filter_sigma,
                filterSupportX=psc[unsafe_offset=0].filter_support_x,
                filterSupportY=psc[unsafe_offset=0].filter_support_y,
                filterNormX=psc[unsafe_offset=0].filter_norm_x,
                filterNormY=psc[unsafe_offset=0].filter_norm_y,
                filterWeight=psc[unsafe_offset=0].filter_weight,
                filterType=psc[unsafe_offset=0].filter_type,
                sampleIndexOffset=Int32(0),
                lens=psc[unsafe_offset=0].camera_lens(),
            )
            for i in range(n_pixels):
                results[i] = zero
            # Must run BEFORE render_all_tiles below, not after: Phase 2.5's
            # spatial reuse (shading.mojo's di_temporal_step) reads
            # normals_int/depth_int/material_id_int during THIS frame's
            # shading, so on frame 0 (or right after a camera move) they
            # need to already be populated, not still zero-initialized from
            # this function's own List() setup above.
            if frame_count == 0:
                # The FULL G-buffer (world position + material id, not just
                # normal/depth) is what any spatial-reuse driver needs, and
                # there are three of them now -- DI, GI and SMS. Gating it on
                # `use_restir` alone left --sms-restir with a zero depth
                # buffer, which its neighbour test reads as "degenerate" and
                # rejects, so spatial reuse silently did nothing.
                if use_restir or use_restir_gi or use_sms_restir or use_vol_restir_reuse:
                    render_aux_buffers(
                        psc[unsafe_offset=0].raster_to_camera, c2w_buf.unsafe_ptr(),
                        Int32(0), Int32(0), fw, fh, sd,
                        normals_int.unsafe_ptr(), depth_int.unsafe_ptr(),
                        world_pos_out=world_pos_int.unsafe_ptr(),
                        material_id_out=material_id_int.unsafe_ptr())
                else:
                    render_aux_buffers(
                        psc[unsafe_offset=0].raster_to_camera, c2w_buf.unsafe_ptr(),
                        Int32(0), Int32(0), fw, fh, sd,
                        normals_int.unsafe_ptr(), depth_int.unsafe_ptr())
            var restir_io = reservoir_io_null()
            if use_restir:
                restir_io = ReservoirIO(
                    read=restir_read, write=restir_write,
                    gbuf_normal=normals_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_depth=depth_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_material_id=material_id_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_world_pos=world_pos_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    frame_w=fw, frame_h=fh,
                )
            var gi_io = gi_reservoir_io_null()
            if use_restir_gi:
                gi_io = GIReservoirIO(
                    read=gi_read, write=gi_write,
                    gbuf_normal=normals_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_depth=depth_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_material_id=material_id_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_world_pos=world_pos_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    frame_w=fw, frame_h=fh,
                )
            var sms_io = sms_reservoir_io_null()
            if use_sms_restir:
                sms_io = SMSReservoirIO(
                    read=sms_read, write=sms_write,
                    gbuf_normal=normals_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_depth=depth_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_material_id=material_id_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    gbuf_world_pos=world_pos_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    frame_w=fw, frame_h=fh,
                )
            # TEMPORAL + SPATIAL (2026-09-08): gbuf_depth/gbuf_world_pos now
            # wired (same depth_int/world_pos_int buffers DI/GI/SMS already
            # populate above), so vol_temporal_spatial_combine's spatial pass
            # (VOL_SPATIAL_NEIGHBORS=4, restir_vol.mojo) is live, not just
            # unit-tested. See project_restir_migration memory's "Spatial
            # reuse for volumes" section for the verification methodology
            # and result -- DI's own spatial reuse was found not worth it,
            # but that was never actually tested for the volumetric case
            # until now.
            var vol_io = vol_reservoir_io_null()
            if use_vol_restir_reuse:
                vol_io.read = vol_read
                vol_io.write = vol_write
                vol_io.gbuf_depth = depth_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                vol_io.gbuf_world_pos = world_pos_int.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                vol_io.frame_w = fw
                vol_io.frame_h = fh
            render_all_tiles(
                psc[unsafe_offset=0].raster_to_camera, c2w_buf.unsafe_ptr(),
                Int32(0), Int32(0), fw, fh,
                Int32(32), Int32(32),
                sp_int.ptr(), sd, results.unsafe_ptr(), psc[unsafe_offset=0].max_depth, True,
                guide_read=null_guide(), write_guides=Pointer[GuideGrid, MutUntrackedOrigin].unsafe_dangling(),
                n_write_guides=0, use_restir=use_restir, frame_w=fw, restir_io=restir_io,
                use_gi=use_restir_gi, gi_io=gi_io,
                use_sms_restir=use_sms_restir, sms_io=sms_io, vol_io=vol_io)
            if use_restir_gi:
                var gi_tmp = gi_read
                gi_read = gi_write
                gi_write = gi_tmp
            if use_sms_restir:
                # render_all_tiles above is synchronous, so sms_write is now
                # fully resolved for every pixel -- safe to become next
                # frame's read buffer, same reasoning as restir_read/write
                # below.
                var sms_tmp = sms_read
                sms_read = sms_write
                sms_write = sms_tmp
            if use_restir:
                # render_all_tiles above is synchronous (parallelize joins
                # before returning), so restir_write is now fully resolved
                # for every pixel -- safe to become next frame's read buffer.
                var tmp = restir_read
                restir_read = restir_write
                restir_write = tmp
            if use_vol_restir_reuse:
                # Same synchronous-completion reasoning as restir above.
                var vol_tmp = vol_read
                vol_read = vol_write
                vol_write = vol_tmp
            var beauty_frame = List[Float32](capacity=n_pixels * 3)
            var albedo_frame = List[Float32](capacity=n_pixels * 3)
            for _ in range(n_pixels * 3): beauty_frame.append(Float32(0)); albedo_frame.append(Float32(0))
            normalize_film(results.unsafe_ptr(), Int32(n_pixels),
                                psc[unsafe_offset=0].film_iso, psc[unsafe_offset=0].film_max_comp,
                                beauty_frame.unsafe_ptr(), albedo_frame.unsafe_ptr())
            apply_film_sensor(beauty_frame.unsafe_ptr(), n_pixels, psc[unsafe_offset=0].film_exposuretime, psc[unsafe_offset=0].film_wb)
            frame_count += 1
            var w = Float32(1) / Float32(frame_count)
            if frame_count == 1:
                for i in range(n_pixels * 3):
                    accum[i]      = beauty_frame[i]
                    albedo_acc[i] = albedo_frame[i]
            else:
                for i in range(n_pixels * 3):
                    accum[i]      += (beauty_frame[i] - accum[i])      * w
                    albedo_acc[i] += (albedo_frame[i] - albedo_acc[i]) * w
            # beauty_frame and albedo_frame freed automatically
            for i in range(n_pixels * 3):
                beauty[i] = accum[i]
                albedo[i] = albedo_acc[i]
            denoise(beauty.unsafe_ptr(), albedo.unsafe_ptr(),
                    normals_int.unsafe_ptr(), depth_int.unsafe_ptr(),
                    fw, fh, denoised.unsafe_ptr(),
                    Int32(5), Float32(4.0), Float32(0.1), Float32(0.3), Float32(0.05))

        var t_p = perf_counter_ns()
        viewer_update_framebuffer(v, denoised.unsafe_ptr(), fw, fh)
        t_present += Int(perf_counter_ns() - t_p)
        if frame_log and frame_count % 20 == 0:
            print("frame ms: render", t_render // 20000000, "denoise", t_denoise // 20000000, "sensor", t_sensor // 20000000, "present", t_present // 20000000)
            t_render = 0; t_denoise = 0; t_sensor = 0; t_present = 0

    if rtb.on:
        try:
            xert_heat_save(handle[].ctx)
            xert_stats_print(handle[].ctx)
        except e:
            print("Gonzales: hit counts not written:", e)
    if headless and bench_warm > 0 and use_gpu and frame_count > bench_warm:
        var bf = frame_count - bench_warm
        var br = handle[].bench[unsafe_offset=0] + handle[].bench[unsafe_offset=1]
        print("bench: frames", bf, "render ms/frame", Float64(bench_render) / 1.0e6 / Float64(bf),
              "rays/pixel", Float64(br) / Float64(bf) / Float64(n_pixels), "closest", handle[].bench[unsafe_offset=0] // bf, "shadow", handle[].bench[unsafe_offset=1] // bf,
              "Mray/s", Float64(br) * 1.0e3 / Float64(bench_render), "trace ms/frame", Float64(handle[].bench[unsafe_offset=2]) / 1.0e6 / Float64(bf))
        if handle[].bench[unsafe_offset=4] > 0:
            print("bench software ms/frame: closest", Float64(handle[].bench[unsafe_offset=4]) / 1.0e6 / Float64(bf),
                  "shade", Float64(handle[].bench[unsafe_offset=5]) / 1.0e6 / Float64(bf), "shadow", Float64(handle[].bench[unsafe_offset=6]) / 1.0e6 / Float64(bf))
    if ptex_live:
        print("Ptex streaming:", handle[].textures.ptex_cache.loaded, "face(s) loaded,", handle[].textures.ptex_cache.evicted,
              "evicted,", handle[].textures.ptex_cache.denied, "found no room; pool",
              (handle[].textures.ptex_cache.top - handle[].textures.ptex_cache.dead) * 3 // (1024 * 1024), "of",
              handle[].textures.ptex_cache.cap * 3 // (1024 * 1024), "MB; host", ptex_ns // 1000000, "ms over", frame_count, "frames;", ptex_rooms, "full read-back(s);", ptex_reqs, "request(s); ms finish", ptex_t[0] // 1000000,
              "make-room", ptex_t[1] // 1000000, "poll", ptex_t[2] // 1000000)
    if headless:
        _ = write_image_cropped(denoised.unsafe_ptr(), fw, fh, Int32(0), Int32(0), fw, fh,
                                 psc[unsafe_offset=0].film_filename, Int32(32), Int32(32))

    # results, beauty, albedo, denoised, c2w_buf, cam_buf, sp_int freed automatically
    if use_gpu:
        if not rtb.on:       # freeing the scene spins forever after an own-structure render
            gpu_free_scene(handle)
    else:
        # accum, albedo_acc, sd freed automatically (accum/albedo_acc are List)
        sd.unsafe_free()
        if use_restir:
            restir_buf_a.unsafe_free()
            restir_buf_b.unsafe_free()
            if use_restir_gi:
                gi_buf_a.unsafe_free()
                gi_buf_b.unsafe_free()
        if use_sms_restir:
            sms_buf_a.unsafe_free()
            sms_buf_b.unsafe_free()
        if use_vol_restir_reuse:
            vol_buf_a.unsafe_free()
            vol_buf_b.unsafe_free()
    mojo_parsed_free(psc)
    viewer_destroy(v)


# A scene kept on the GPU between renders, for progressive rendering: a camera move or a resize clears the film,
# nothing is uploaded or built again.
struct RenderSession(Movable):
    var psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]
    var renderer: GpuGuidedRenderer
    var spectral: SpectralHandle
    var spp: Int        # samples in the film
    var resolves: Int   # since the film was cleared
    var integrator: Int # 0 path tracing, 1 BDPT, 2 VCM
    var vcm: Pointer[VcmGpu, MutUntrackedOrigin]   # BDPT's and VCM's buffers, made at their first pass
    var xert: List[DeviceBuffer[DType.uint8]]      # Intel Xe2 structures and tables: the GPU holds their addresses
    var xert_host: List[HostBuffer[DType.uint8]]

    def __init__(out self, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], var renderer: GpuGuidedRenderer,
                 spectral: SpectralHandle, var xert: List[DeviceBuffer[DType.uint8]], var xert_host: List[HostBuffer[DType.uint8]]):
        self.psc = psc
        self.renderer = renderer^
        self.spectral = spectral
        self.spp = 0
        self.resolves = 0
        self.integrator = 0
        self.vcm = Pointer[VcmGpu, MutUntrackedOrigin].unsafe_dangling()
        self.xert = xert^
        self.xert_host = xert_host^

comptime SessionPtr = Pointer[RenderSession, MutUntrackedOrigin]

# About a million paths keep the GPU busy; more only cost memory (some 350 bytes a path).
def _session_batch(n_pixels: Int) -> Int:
    return max(1, min(WAVEFRONT_BATCH, (1 << 20) // max(n_pixels, 1)))

def session_new(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], sobol: Pointer[UInt32, MutUntrackedOrigin],
                spectral: SpectralHandle, gpu_ctx: Optional[DeviceContext[]]) -> SessionPtr:
    """Uploads the parsed scene, which the session then owns; dangling if that fails."""
    var n_pixels = Int(psc[unsafe_offset=0].film_w) * Int(psc[unsafe_offset=0].film_h)
    var timing = env_on["GONZALES_TIMING"]()
    var t0 = perf_counter_ns()
    var handle = gpu_upload_scene(psc, sobol, n_pixels, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y,
                                  spectral.cie_z, spectral.d65, _kernels_ready(gpu_ctx), restir_di=False, restir_vol=False, verbose=False,
                                  batch=_session_batch(n_pixels))
    if not _is_real_ptr(handle):
        mojo_parsed_free(psc)
        return SessionPtr.unsafe_dangling()
    if timing:
        print("Gonzales:   gpu upload", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
    t0 = perf_counter_ns()
    var rtb = _RtBufs()
    if (env_on["GONZALES_RTCORE"]() or xert_alignment() > 0) and not _motion_off_rt(psc, True):   # Intel Xe2 always, as parse_and_render
        try:
            rtb = _rt_wavefront_setup(handle, psc, n_pixels * _session_batch(n_pixels))
        except e:
            print("Gonzales: RT setup failed:", e)
        if psc[unsafe_offset=0].curve_first >= Int32(0) and handle[].curve_bvh.n_clusters == Int32(0) and Int(oxc_active()) == 0:
            print("Gonzales: no curve clusters: the curves, kept out of the scene BVH for them, will be missing")
        if timing:
            print("Gonzales:   rt build", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
    var s = unsafe_alloc[RenderSession](1)
    s.unsafe_write(RenderSession(psc, GpuGuidedRenderer(
        handle, psc, UInt32(mix_bits_u64(UInt64(0))), UInt32(mix_bits_u64(UInt64(1))), n_pixels,
        Int(psc[unsafe_offset=0].samples_per_pixel), False, rtb.on, Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
        rtb.rays, rtb.results, rtb.mesh_material_idx, rtb.mesh_al_idx, rtb.n_meshes, rtb.instance_base_mesh, quiet=True),
        spectral, rtb.xert.copy(), rtb.xert_host.copy()))
    session_clear(s)
    return s

def _session_vcm_free(s: SessionPtr):
    if _is_real_ptr(s[].vcm):
        s[].vcm.unsafe_deinit_pointee()
        s[].vcm.unsafe_free()
        s[].vcm = Pointer[VcmGpu, MutUntrackedOrigin].unsafe_dangling()

def _session_vcm(s: SessionPtr) raises:
    """The session's VCM state for its integrator, made anew for another integrator or film size."""
    var merging = s[].integrator == 2
    if _is_real_ptr(s[].vcm) and (s[].vcm[].merging != merging or s[].vcm[].n_pix != s[].renderer.n_pixels):
        _session_vcm_free(s)
    if not _is_real_ptr(s[].vcm):
        var sd = mojo_parsed_scene_descriptor(s[].psc, s[].spectral)   # the host scene: bounding sphere and media
        var v = VcmGpu(s[].renderer.handle, s[].psc, sd[unsafe_offset=0], 0, merging)
        sd.unsafe_free()
        s[].vcm = unsafe_alloc[VcmGpu](1)
        s[].vcm.unsafe_write(v^)

def session_clear(s: SessionPtr):
    """Starts the film over: after a camera, size or sample setting change."""
    ref psc = s[].psc
    var handle = s[].renderer.handle
    var n = s[].renderer.n_pixels
    s[].spp = 0
    s[].resolves = 0
    if _is_real_ptr(s[].vcm):
        if s[].vcm[].n_pix != n:
            _session_vcm_free(s)
        else:
            try:
                s[].vcm[].upload_camera(psc)
                s[].vcm[].clear()
            except e:
                print("Gonzales: VCM camera:", e)
                _session_vcm_free(s)
    handle[].cam_fp = camera_footprint(psc[unsafe_offset=0].raster_to_camera, psc[unsafe_offset=0].camera_to_world,
                                       Int(psc[unsafe_offset=0].film_w), Int(psc[unsafe_offset=0].film_h),
                                       Int(psc[unsafe_offset=0].samples_per_pixel))
    gpu_clear_film(handle, Int64(n))
    ref r = s[].renderer
    if r.use_vk:
        gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n), r.interop_rays_buf, r.interop_results_buf,
                            r.mesh_material_idx_buf, r.mesh_al_idx_buf, r.n_meshes_vk, r.instance_base_mesh_buf)
    else:
        gpu_gen_aux_buffers(handle, psc[unsafe_offset=0].camera_to_world, Int64(n))

def session_set_camera(s: SessionPtr, world_to_camera: Pointer[Float32, MutUntrackedOrigin], fov_deg: Float32,
                       width: Int32, height: Int32) raises:
    """`world_to_camera` looks along +z; `fov_deg` spans the shorter image axis."""
    ref psc = s[].psc
    var handle = s[].renderer.handle
    var n = Int(width) * Int(height)
    var framing = fov_deg != psc[unsafe_offset=0].camera_fov or width != psc[unsafe_offset=0].film_w or height != psc[unsafe_offset=0].film_h
    _ = matrix_invert(world_to_camera, psc[unsafe_offset=0].camera_to_world)
    if framing:
        if n > handle[].n_pixels:
            gpu_alloc_pixel_buffers(handle, n, restir_di=False, restir_vol=False, batch=_session_batch(n))
        psc[unsafe_offset=0].camera_fov = fov_deg
        resize_film(psc, width, height)
        mojo_apply_overrides(psc, psc[unsafe_offset=0].samples_per_pixel, Int32(0), Int32(0))
        s[].renderer.n_pixels = n
        handle[].film = FilmDims(width, height)
        handle[].ctx.enqueue_copy(handle[].r2c_buf, psc[unsafe_offset=0].raster_to_camera.unsafe_bitcast[UInt8]())
        handle[].ctx.enqueue_memset(handle[].hist_len_buf, UInt8(0))    # the history is of another framing
        handle[].ctx.synchronize()
    session_clear(s)

def session_set_lens(s: SessionPtr, radius: Float32, focal_distance: Float32):
    ref psc = s[].psc
    if radius == psc[unsafe_offset=0].camera_lens_radius and focal_distance == psc[unsafe_offset=0].camera_focal_distance:
        return
    psc[unsafe_offset=0].camera_lens_radius = radius
    psc[unsafe_offset=0].camera_focal_distance = focal_distance
    s[].renderer.handle[].lens = psc[unsafe_offset=0].camera_lens()
    session_clear(s)

def session_set_clamp(s: SessionPtr, clamp: Float32):
    """Cycles' Clamp Indirect: a limit on each indirect light contribution (shading._clamped); 0 is off."""
    ref h = s[].renderer.handle[]
    var limit = clamp * Float32(3)   # Cycles' kernel limit on the channel sum is three times the setting (integrator.cpp)
    if limit == h.clamp[1]:
        return
    h.clamp[1] = limit
    session_clear(s)

def session_set_bounces(s: SessionPtr, diffuse: Int32, glossy: Int32, transmission: Int32):
    """Cycles' diffuse, glossy and transmission bounce limits; a session given them also takes Cycles' Russian roulette."""
    ref h = s[].renderer.handle[]
    var c = SIMD[DType.int32, 4](diffuse, glossy, transmission, 1)
    if c == h.cycles:
        return
    h.cycles = c
    session_clear(s)

def session_set_integrator(s: SessionPtr, integrator: Int32):
    if Int(integrator) != s[].integrator:
        s[].integrator = Int(integrator)
        session_clear(s)

def session_set_adaptive(s: SessionPtr, threshold: Float32, min_samples: Int32):
    """Cycles' adaptive sampling: its noise threshold (0 is off) and minimum samples (0 is Cycles' automatic count)."""
    var handle = s[].renderer.handle
    var t = threshold * Float32(5) if threshold > Float32(0) else Float32(0)   # Cycles' factor on the threshold
    var m = max(4, Int(min_samples))
    if threshold > Float32(0) and min_samples <= Int32(0):
        m = max(4, Int(ceil(Float32(16) / pow(threshold, Float32(0.3)))))
    if t == handle[].adaptive_threshold and m == handle[].adaptive_min:
        return
    handle[].adaptive_threshold = t
    handle[].adaptive_min = m
    session_clear(s)

def session_set_filter_glossy(s: SessionPtr, filter: Float32):
    """Cycles' Filter Glossy; 0 is off."""
    if filter == s[].renderer.handle[].filter_glossy:
        return
    s[].renderer.handle[].filter_glossy = filter
    session_clear(s)

def session_set_samples(s: SessionPtr, spp: Int32, max_depth: Int32):
    """The sample count a render converges at, which lays out the sample sequence, and the path depth."""
    ref psc = s[].psc
    if spp == psc[unsafe_offset=0].samples_per_pixel and max_depth == psc[unsafe_offset=0].max_depth:
        return
    mojo_apply_overrides(psc, spp, Int32(0), Int32(0))
    psc[unsafe_offset=0].max_depth = max_depth
    session_clear(s)

def session_render(s: SessionPtr, n_spp: Int) raises -> Int:
    """Adds up to `n_spp` samples, never beyond the converged count; returns the samples in the film."""
    var end = min(s[].spp + n_spp, Int(s[].psc[unsafe_offset=0].samples_per_pixel))
    if end > s[].spp and s[].integrator != 0:
        _session_vcm(s)
        var handle = s[].renderer.handle
        var film = handle[].film_buf.unsafe_ptr().unsafe_bitcast[Float32]()
        var albedo = handle[].albedo_film_buf.unsafe_ptr().unsafe_bitcast[Float32]()
        for si in range(s[].spp, end):
            s[].vcm[].run_pass(s[].psc, si, film, albedo)
        handle[].ctx.synchronize()
        s[].spp = end
        return s[].spp
    if end > s[].spp:
        s[].renderer.render_samples(s[].spp, end)
        s[].spp = end
        var handle = s[].renderer.handle
        if handle[].adaptive_threshold > Float32(0) and end >= handle[].adaptive_min:
            gpu_adaptive_update(handle, end)
            if env_on["GONZALES_ADAPTIVE_LOG"]():
                var n = handle[].n_pixels
                var host = unsafe_alloc[UInt8](n)
                handle[].ctx.enqueue_copy(host, handle[].px_active_buf)
                handle[].ctx.synchronize()
                var active = 0
                for i in range(n):
                    active += Int(host[unsafe_offset=i])
                host.unsafe_free()
                print("adaptive: spp", end, "active pixels", active, "of", n)
    return s[].spp

def session_resolve(s: SessionPtr, rgb: Pointer[Float32, MutUntrackedOrigin], denoise: Bool) raises:
    """Writes the film as width*height RGB floats. Only the first resolve after a camera move blends in
    the previous view; later ones see the film alone, as a batch render does."""
    var handle = s[].renderer.handle
    if s[].resolves > 0:
        handle[].ctx.enqueue_memset(handle[].hist_len_buf, UInt8(0))
    if s[].integrator != 0 and _is_real_ptr(s[].vcm):
        # As a batch VCM render: the film is denoised, merging's caustics are added after, then the sensor.
        ref psc = s[].psc[unsafe_offset=0]
        var n = s[].renderer.n_pixels
        var spp = max(s[].spp, 1)
        gpu_atrous_denoise(handle, rgb, Int64(n), Int32(spp), psc.film_iso, psc.film_max_comp, apply_denoise=denoise)
        var scale = psc.film_iso / Float32(100) / Float32(spp)
        with s[].vcm[].accum_merge.map_to_host() as host:
            var m = host.unsafe_ptr().unsafe_bitcast[Float32]()
            for i in range(n * 3):
                var v = m[unsafe_offset=i]
                if v == v:
                    rgb[unsafe_offset=i] += v * scale
        apply_film_sensor(rgb, n, psc.film_exposuretime, psc.film_wb)
    else:
        _gpu_resolve(handle, s[].psc, rgb, s[].renderer.n_pixels, max(s[].spp, 1), denoise)
    s[].resolves += 1

def session_free(s: SessionPtr):
    var b = s[].renderer.handle[].bench
    if b[unsafe_offset=3] == 2:
        print("bench ms: primary", b[unsafe_offset=9] // 1000000, "closest", b[unsafe_offset=4] // 1000000,
              "medium/walk", b[unsafe_offset=12] // 1000000,
              "shade", b[unsafe_offset=5] // 1000000, "shadow", b[unsafe_offset=6] // 1000000,
              "| rays: closest", b[unsafe_offset=0], "shadow", b[unsafe_offset=1], "walking paths", b[unsafe_offset=13], "rounds", b[unsafe_offset=14])
        var names: List[String] = ["preamble", "-", "diffuse", "-", "conductor", "dielectric", "coated", "diffuse_transmit", "coated_conductor", "mix", "thin", "interface", "hair", "measured"]
        var line = String("bench shade ms:")
        for k in range(len(names)):
            if b[unsafe_offset=16 + k] // 1000000 > 0:
                line += " " + names[k] + " " + String(b[unsafe_offset=16 + k] // 1000000)
        print(line)
    oxc_destroy(oxc_active())                      # the session's OptiX curves, if any (clears the active handle)
    _session_vcm_free(s)
    gpu_free_scene(s[].renderer.handle)
    mojo_parsed_free(s[].psc)
    s.unsafe_deinit_pointee()
    s.unsafe_free()
