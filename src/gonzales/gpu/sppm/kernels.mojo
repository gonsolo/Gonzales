# SPPM GPU kernels.
# Part of the BDPT/VCM machinery that used to be one file (bdpt_*.mojo).

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.utils import StaticTuple
from max.gpu import block_idx, thread_idx, block_dim
from gonzales.core.camera import Camera
from gonzales.core.geometry import Point2i
from gonzales.scene.shapes.primitives import Intersection
from gonzales.scene.appearance.media import Medium, Grid, NvdbGrid
from gonzales.scene.accel.bvh import SceneView
from gonzales.core.sampling import FilmFilter
from gonzales.core.rng import PCG32
from gonzales.integrators.sppm.sppm import _sppm_count_photon, SPPMPixel, SPPMPhoton, _sppm_insert_photon, _sppm_gather_one, _sppm_nee_one, _sppm_finalize_albedo_one_pixel, _sppm_finalize_one_pixel, _sppm_trace_visible_point, _sppm_trace_photon, _sppm_flush_one
from gonzales.estimators.photon_grid import grid_reset_cell
from gonzales.core.spectrum import pass_wavelengths
from gonzales.estimators.irradiance_cache import IrradianceCache
from gonzales.integrators.sppm.jensen_buhler import jb_point_radiance, jb_dipole_vp

@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_reset_i32_gpu(counter: Pointer[Int32, MutUntrackedOrigin]):
    if block_idx.x == 0 and thread_idx.x == 0:
        counter[unsafe_offset=0] = Int32(0)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_gen_vp_gpu(
    vps: Pointer[SPPMPixel, MutUntrackedOrigin],
    inter_scratch: Pointer[Intersection, MutUntrackedOrigin],
    n_pix_dp: Int64,
    vp_samples_dp: Int64,
    fw: Int32,
    r2c: Pointer[Float32, MutUntrackedOrigin],
    c2w: Pointer[Float32, MutUntrackedOrigin],
    init_r2: Float32,
    seed: UInt64,
    max_depth_dp: Int64,
    film_filter: FilmFilter,
    sd: SceneView,
    dipole_dp: Int32 = Int32(0),
):
    """One thread per (pixel, vp_sample). Calls the SAME
    _sppm_trace_visible_point the CPU driver (_sppm_camera_pass) calls,
    with use_gpu=True (task #151: real image-texture reflectance)."""
    var n_pix = Int(n_pix_dp)
    var vp_samples = Int(vp_samples_dp)
    var combined = Int(block_idx.x * block_dim.x + thread_idx.x)
    if combined >= n_pix * vp_samples:
        return
    var pix = combined // vp_samples
    var pcg = PCG32(seed ^ UInt64(combined * 6364136223846793005 + 1), UInt64(1))
    var vp_time = sd.lens.sample_time(pcg.next_float()) if sd.lens.timed else Float32(0)   # only the camera can move here
    vps[unsafe_offset=combined] = _sppm_trace_visible_point[True](sd, pcg, Camera(r2c, c2w), Point2i.from_index(pix, Int(fw)), Int32(pix), init_r2, inter_scratch.unsafe_offset(combined), Int(max_depth_dp), film_filter, combined % vp_samples, vp_time, dipole=dipole_dp != Int32(0))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_emit_photons_gpu(
    photons: Pointer[SPPMPhoton, MutUntrackedOrigin],
    n_emit_dp: Int64,
    max_photons_dp: Int64,
    inter_scratch: Pointer[Intersection, MutUntrackedOrigin],
    stored_counter: Pointer[Int32, MutUntrackedOrigin],
    default_emit_med: Int32,
    seed: UInt64,
    pass_idx_dp: Int64,
    max_depth_dp: Int64,
    sd: SceneView,
    shared_wl_dp: Int32 = Int32(0),
):
    """One thread per emitted photon path. Calls the SAME _sppm_trace_photon
    the CPU driver (_sppm_photon_pass) calls, with use_gpu=True so"""
    var areaLightCount = sd.areaLightCount
    var sphereCount = sd.sphereCount
    var distantLightCount = sd.distantLightCount
    var infiniteLightCount = sd.infiniteLightCount
    var pointLightCount = sd.pointLightCount
    var spectral_coeffs = sd.spectral.coeffs
    var spectral_cie_x = sd.spectral.cie_x
    var spectral_cie_y = sd.spectral.cie_y
    var spectral_cie_z = sd.spectral.cie_z
    var spectral_d65 = sd.spectral.d65
    var spectral_res_dp = Int64(sd.spectral.res)
    var spectral_res = Int(spectral_res_dp)
    var n_emit = Int(n_emit_dp)
    var max_photons = Int(max_photons_dp)
    var pass_idx = Int(pass_idx_dp)
    var k = Int(block_idx.x * block_dim.x + thread_idx.x)
    # sphereCount is part of the test because an analytic sphere can BE the
    # scene's only light (Sphere.isAreaLight); leaving it out made this
    if k >= n_emit or (areaLightCount == Int64(0) and distantLightCount == Int64(0)
                       and infiniteLightCount == Int64(0) and pointLightCount == Int64(0)
                       and sphereCount == Int64(0)):
        return
    var pcg = PCG32(seed ^ UInt64(pass_idx * 1000003 + k), UInt64(7))
    _sppm_trace_photon[True, True](sd, pcg, inter_scratch.unsafe_offset(k), n_emit, photons, max_photons, stored_counter, default_emit_med, Int(max_depth_dp),
        spectral_coeffs, spectral_res, spectral_cie_x, spectral_cie_y,
        spectral_cie_z, spectral_d65, pass_wavelengths(pass_idx if shared_wl_dp != Int32(0) else pass_idx * Int(n_emit) + k),
        sd.lens.pass_time(pass_idx))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_grid_reset_gpu(heads: Pointer[Int32, MutUntrackedOrigin], hsize_dp: Int64):
    var hsize = Int(hsize_dp)
    var tid = Int(block_idx.x * block_dim.x + thread_idx.x)
    if tid >= hsize:
        return
    grid_reset_cell(heads, tid)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_grid_count_gpu(
    photons:  Pointer[SPPMPhoton, MutUntrackedOrigin],
    n_stored_dp: Int64,
    heads:    Pointer[Int32, MutUntrackedOrigin],
    inv_cell: Float32,
):
    var k = Int(block_idx.x * block_dim.x + thread_idx.x)
    if k >= Int(n_stored_dp):
        return
    _sppm_count_photon(k, photons, heads, inv_cell)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_grid_insert_gpu(
    photons:  Pointer[SPPMPhoton, MutUntrackedOrigin],
    n_stored_dp: Int64,
    heads:    Pointer[Int32, MutUntrackedOrigin],
    inv_cell: Float32,
    pass_idx_dp: Int64,
):
    var n_stored = Int(n_stored_dp)
    var k = Int(block_idx.x * block_dim.x + thread_idx.x)
    if k >= n_stored:
        return
    _sppm_insert_photon[True](k, photons, heads, inv_cell, Int(pass_idx_dp))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_gather_gpu(
    vps:      Pointer[SPPMPixel, MutUntrackedOrigin],
    n_pix_dp:    Int64,
    photons:  Pointer[SPPMPhoton, MutUntrackedOrigin],
    heads:    Pointer[Int32, MutUntrackedOrigin],
    inv_cell: Float32,
    sd: SceneView,
    pass_idx_dp: Int64 = Int64(0),
):
    """One thread per visible point."""
    var n_pix = Int(n_pix_dp)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_pix:
        return
    _sppm_gather_one(vps, i, photons, heads, inv_cell, sd, pass_wavelengths(Int(pass_idx_dp)), Int(pass_idx_dp))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_nee_gpu(
    vps:    Pointer[SPPMPixel, MutUntrackedOrigin],
    n_vps_dp:  Int64,
    seed:   UInt64,
    pass_idx_dp: Int64,
    sd: SceneView,
):
    """One thread per visible point. Calls the SAME _sppm_nee_one the CPU
    driver (_sppm_nee_update) calls. The only one of SPPM's 4 GPU kernels"""
    var n_vps = Int(n_vps_dp)
    var pass_idx = Int(pass_idx_dp)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_vps:
        return
    var pcg = PCG32(seed ^ UInt64(pass_idx * 1000003 + i), UInt64(11))
    _sppm_nee_one(vps, i, sd, pcg)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_flush_gpu(
    vps:   Pointer[SPPMPixel, MutUntrackedOrigin],
    n_vps_dp: Int64,
    spectral_coeffs: Pointer[Float32, MutUntrackedOrigin],
    spectral_res_dp: Int64,
    spectral_cie_x: Pointer[Float32, MutUntrackedOrigin],
    spectral_cie_y: Pointer[Float32, MutUntrackedOrigin],
    spectral_cie_z: Pointer[Float32, MutUntrackedOrigin],
    spectral_d65: Pointer[Float32, MutUntrackedOrigin],
):
    """One thread per visible point: _sppm_flush_one, after each pass's NEE."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n_vps_dp):
        return
    _sppm_flush_one(vps, i, spectral_coeffs, Int(spectral_res_dp), spectral_cie_x, spectral_cie_y,
                    spectral_cie_z, spectral_d65)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_retrace_vp_gpu(
    vps: Pointer[SPPMPixel, MutUntrackedOrigin],
    inter_scratch: Pointer[Intersection, MutUntrackedOrigin],
    n_pix_dp: Int64,
    fw: Int32,
    r2c: Pointer[Float32, MutUntrackedOrigin],
    c2w: Pointer[Float32, MutUntrackedOrigin],
    init_r2: Float32,
    seed: UInt64,
    max_depth_dp: Int64,
    film_filter: FilmFilter,
    pass_idx_dp: Int64,
    sd: SceneView,
    dipole_dp: Int32 = Int32(0),
):
    """pbrt-style SPPM: one fresh visible point per pixel every pass. The pixel keeps its
    radius, photon count, tau and gsum; only the visible point itself is replaced."""
    var n_pix = Int(n_pix_dp)
    var pix = Int(block_idx.x * block_dim.x + thread_idx.x)
    if pix >= n_pix:
        return
    var pass_idx = Int(pass_idx_dp)
    var pcg = PCG32(seed ^ UInt64(pix * 6364136223846793005 + 1), UInt64(1))
    var vp_time = Float32(0)
    if sd.motion.moves_geometry():
        vp_time = sd.lens.pass_time(pass_idx)
    elif sd.lens.timed:
        vp_time = sd.lens.sample_time(pcg.next_float())
    var nv = _sppm_trace_visible_point[True](sd, pcg, Camera(r2c, c2w), Point2i.from_index(pix, Int(fw)), Int32(pix), init_r2, inter_scratch.unsafe_offset(pix), Int(max_depth_dp), film_filter, pass_idx, vp_time, pass_idx, dipole=dipole_dp != Int32(0))
    if pass_idx > 0:
        var old = vps[unsafe_offset=pix]
        nv.r2 = old.r2
        nv.N_acc = old.N_acc
        nv.tau = old.tau
        nv.gsum = old.gsum
    vps[unsafe_offset=pix] = nv


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_finalize_gpu(
    vps:        Pointer[SPPMPixel, MutUntrackedOrigin],
    n_pix_dp:      Int64,
    vp_samples_dp: Int64,
    n_passes:   Int32,
    iso_scale:  Float32,
    out_global: Pointer[Float32, MutUntrackedOrigin],
    out_caustic: Pointer[Float32, MutUntrackedOrigin],
    albedo_out: Pointer[Float32, MutUntrackedOrigin],
    spectral_coeffs: Pointer[Float32, MutUntrackedOrigin],
    spectral_res_dp: Int64,
    spectral_cie_x: Pointer[Float32, MutUntrackedOrigin],
    spectral_cie_y: Pointer[Float32, MutUntrackedOrigin],
    spectral_cie_z: Pointer[Float32, MutUntrackedOrigin],
    spectral_d65: Pointer[Float32, MutUntrackedOrigin],
):
    """One thread per pixel. Calls the SAME _sppm_finalize_one_pixel the CPU
    driver (sppm_render's tail loop) calls, plus the matching albedo AOV"""
    var n_pix = Int(n_pix_dp)
    var vp_samples = Int(vp_samples_dp)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_pix:
        return
    var (acc_g, acc_c) = _sppm_finalize_one_pixel(vps, i, vp_samples, n_passes, iso_scale,
                                       spectral_coeffs, Int(spectral_res_dp), spectral_cie_x,
                                       spectral_cie_y, spectral_cie_z, spectral_d65)
    out_global[unsafe_offset=i * 3 + 0] = acc_g.r
    out_global[unsafe_offset=i * 3 + 1] = acc_g.g
    out_global[unsafe_offset=i * 3 + 2] = acc_g.b
    out_caustic[unsafe_offset=i * 3 + 0] = acc_c.r
    out_caustic[unsafe_offset=i * 3 + 1] = acc_c.g
    out_caustic[unsafe_offset=i * 3 + 2] = acc_c.b
    var alb = _sppm_finalize_albedo_one_pixel(vps, i, vp_samples)
    albedo_out[unsafe_offset=i * 3 + 0] = alb.r
    albedo_out[unsafe_offset=i * 3 + 1] = alb.g
    albedo_out[unsafe_offset=i * 3 + 2] = alb.b


# ── GPU host driver ───────────────────────────────────────────────────────────


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_jb_points_gpu(cache: IrradianceCache, photons: Pointer[SPPMPhoton, MutUntrackedOrigin],
                       heads: Pointer[Int32, MutUntrackedOrigin], inv_cell: Float32, r2: Float32, seed: UInt64,
                       pass_idx_dp: Int64, sd: SceneView):
    """Jensen-Buhler: one thread per irradiance point, as the CPU driver's _jb_pass."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= cache.n:
        return
    var pass_idx = Int(pass_idx_dp)
    var pcg = PCG32(seed ^ UInt64(pass_idx * 1000003 + i), UInt64(23))
    cache.lx[unsafe_offset=i] = jb_point_radiance(cache, i, photons, heads, inv_cell, r2, sd, pass_wavelengths(pass_idx), pass_idx, pcg)


def sppm_jb_aggregate_gpu(cache: IrradianceCache, level: Int64):
    """One tree level's sums; the levels run deepest first."""
    var k = Int(block_idx.x * block_dim.x + thread_idx.x)
    if k < cache.n_nodes and Int64(cache.depth[unsafe_offset=k]) == level:
        cache.aggregate_node(k)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def sppm_jb_vp_gpu(vps: Pointer[SPPMPixel, MutUntrackedOrigin], n_vps_dp: Int64, cache: IrradianceCache,
                   pass_idx_dp: Int64, sd: SceneView):
    """Jensen-Buhler: one thread per visible point; only dipole points add anything."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n_vps_dp):
        return
    jb_dipole_vp(vps, i, cache, sd, pass_wavelengths(Int(pass_idx_dp)))
