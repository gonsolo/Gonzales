from gonzales.scene.accel.bvh import SceneView
from gonzales.gpu.pt.gradient import ad_flush_gpu, ad_replay_begin_gpu
from gonzales.transport.ad_record import ADRecorder
from gonzales.scene.accel.xert import xert_active, xert_alpha, xert_scene
from gonzales.core.geometry import TERMINAL_SEGMENT_GRACE_ROUNDS
from gonzales.scene.appearance.materials import MatKind
from gonzales.scene.shapes.primitives import Intersection, Sphere
from gonzales.transport.render_state import PathState, ShadowTask, SuppressTask, SHADOW_SLOTS
from gonzales.scene.accel.hw_rt import hw_rt_active, hw_shadow_slots
from gonzales.transport.restir_di import DIReservoir
from gonzales.integrators.pt.restir_vol import VolReservoir
from gonzales.scene.accel.vulkaninterop import VulkanInteropRtSceneHandle
from max.gpu import block_dim
from max.gpu.host import DeviceBuffer
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.sys import has_accelerator, size_of
from gonzales.core.env import env_str, env_on
from std.ffi import external_call
from std.time import perf_counter_ns
from gonzales.transport.shade_context import ShadeContext
from gonzales.gpu.pt.media import sample_medium_gpu, update_medium_gpu
from gonzales.gpu.scene import GpuSceneHandle
from gonzales.gpu.pt.shade import GSMS_GROUP, GSMS_GROUPS, gsms_queue_reset_gpu, resolve_gsms_gpu, finish_gsms_gpu, shared_shade_context, resolve_suppress_gpu, shade_coated_conductor_gpu, shade_coated_diffuse_gpu, shade_conductor_gpu, shade_dielectric_gpu, shade_diffuse_gpu, shade_diffuse_transmit_gpu, shade_hair_gpu, shade_interface_gpu, shade_measured_gpu, shade_mix_gpu, shade_nee_preamble_gpu, shade_thin_dielectric_gpu
from gonzales.transport.guide import guide_is_active
from gonzales.gpu.pt.wavefront import sw_pack_shadow_tasks_gpu, sw_add_shadow_gpu, sw_resolve_shadow_gpu, compact_active_paths_gpu, compact_by_kind_gpu, accumulate_cone_gpu, accumulate_film_gpu, accumulate_film_wavefront_gpu, clear_film_gpu, clear_scalar_film_gpu, compact_curve_paths_gpu, compact_walking_gpu, adaptive_converge_gpu, adaptive_dilate_gpu, sss_walk_gpu, deactivate_paths_past_maxdepth_gpu, gen_primary_rays_gpu, gen_primary_rays_wavefront_gpu, reset_curve_counter_gpu, reset_restir_reservoirs_gpu, reset_restir_vol_reservoirs_gpu, reset_shadow_tasks_gpu, read_counter, reset_vol_used_gpu, resolve_curve_candidates_gpu, traverse_paths_gpu, rtcore_closest_hit_gpu, rtcore_shadow_rays_compact_gpu, rtcore_sss_walk_gpu, vulkaninterop_rt_traverse_paths_gpu


def _enqueue_traverse[rare_on: Bool, alpha_on: Bool](
    handle: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    sd: SceneView, n: Int, max_depth: Int32, fuse_cone: Bool,
    live_idx: Pointer[Int32, MutUntrackedOrigin], live_count: Pointer[Int32, MutUntrackedOrigin],
    grid_dim: Int, block_size: Int,
) raises:
    handle[].ctx.enqueue_function[traverse_paths_gpu[rare_on, alpha_on]](
        sd,
        handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        handle[].curves.cand_prim_ptr(),
        handle[].curves.cand_count_ptr(),
        Int64(n),
        max_depth, Int32(1) if fuse_cone else Int32(0),
        live_idx, live_count,
        grid_dim=grid_dim,
        block_dim=block_size,
    )


# A render kernel that cannot be loaded fails every frame: stop instead of showing empty frames.
def _stop_if_out_of_memory(msg: String):
    if "OUT_OF_MEMORY" in msg:
        print("GPU: out of memory, the scene does not fit on this card at this resolution")
        _ = external_call["exit", NoneType, Int32](Int32(1))

# The glossy SMS roots the conductor kernel parks during a sample's rounds; dangling when the scene has no glass.
def _gsms_queue(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    if handle[].gsms_cap == 0:
        return Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
    return handle[].gsms_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()

def _gsms_begin(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    if handle[].gsms_cap > 0:
        handle[].ctx.enqueue_function[gsms_queue_reset_gpu](_gsms_queue(handle), Int32(handle[].gsms_cap), grid_dim=1, block_dim=1)

# After the rounds, before the film: the reciprocal estimates of every root parked during them.
def _gsms_resolve(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    if handle[].gsms_cap > 0:
        var sd = handle[].scene_descriptor()
        handle[].ctx.enqueue_function[resolve_gsms_gpu[False]](sd, _gsms_queue(handle), grid_dim=GSMS_GROUPS, block_dim=GSMS_GROUP)
        handle[].ctx.enqueue_function[resolve_gsms_gpu[True]](sd, _gsms_queue(handle), grid_dim=GSMS_GROUPS, block_dim=GSMS_GROUP)
        handle[].ctx.enqueue_function[finish_gsms_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd, _gsms_queue(handle), grid_dim=(handle[].gsms_cap + 255) // 256, block_dim=256,
        )

# Trace-timing bench mode: wait for the queue, charge the time since the last mark to a stage slot.
def _bench_stage(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], slot: Int, count_index: Int = -1, count_slot: Int = 0) raises:
    if handle[].bench[unsafe_offset=3] != 2:
        return
    if count_index >= 0:
        handle[].bench[unsafe_offset=count_slot] += read_counter(handle[].ctx, handle[].active_count_buf, count_index)
    handle[].ctx.synchronize()
    var now = Int(perf_counter_ns())
    if handle[].bench[unsafe_offset=8] != 0:
        handle[].bench[unsafe_offset=slot] += now - handle[].bench[unsafe_offset=8]
    handle[].bench[unsafe_offset=8] = now

# GONZALES_TRAVERSE_COUNT: re-trace the round's rays with step counters, print the means per ray, stop after six rounds.
def _count_steps(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], sd: SceneView, n: Int, max_depth: Int32, alpha: Bool,
                 live_idx: Pointer[Int32, MutUntrackedOrigin], live_count: Pointer[Int32, MutUntrackedOrigin],
                 grid_dim: Int, block_size: Int) raises:
    var scratch = handle[].ctx.enqueue_create_buffer[DType.uint8](n * size_of[Intersection]())
    handle[].ctx.enqueue_memset(scratch, UInt8(0))
    var res = scratch.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var paths = handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    handle[].ctx.synchronize()
    var t0 = perf_counter_ns()
    if alpha:
        handle[].ctx.enqueue_function[traverse_paths_gpu[True, True, False]](sd, paths, res, handle[].curves.cand_prim_ptr(),
            handle[].curves.cand_count_ptr(), Int64(n), max_depth, Int32(0), live_idx, live_count, grid_dim=grid_dim, block_dim=block_size)
    else:
        handle[].ctx.enqueue_function[traverse_paths_gpu[True, False, False]](sd, paths, res, handle[].curves.cand_prim_ptr(),
            handle[].curves.cand_count_ptr(), Int64(n), max_depth, Int32(0), live_idx, live_count, grid_dim=grid_dim, block_dim=block_size)
    handle[].ctx.synchronize()
    var trace_ms = Float64(Int(perf_counter_ns() - t0)) / 1.0e6
    if alpha:
        handle[].ctx.enqueue_function[traverse_paths_gpu[True, True, True]](sd, paths, res, handle[].curves.cand_prim_ptr(),
            handle[].curves.cand_count_ptr(), Int64(n), max_depth, Int32(0), live_idx, live_count, grid_dim=grid_dim, block_dim=block_size)
    else:
        handle[].ctx.enqueue_function[traverse_paths_gpu[True, False, True]](sd, paths, res, handle[].curves.cand_prim_ptr(),
            handle[].curves.cand_count_ptr(), Int64(n), max_depth, Int32(0), live_idx, live_count, grid_dim=grid_dim, block_dim=block_size)
    var host = unsafe_alloc[UInt8](len(scratch))
    handle[].ctx.enqueue_copy(host, scratch)
    handle[].ctx.synchronize()
    var w = host.unsafe_bitcast[Int32]()
    var sums = unsafe_alloc[Int](7)
    var maxs = unsafe_alloc[Int](7)
    for k in range(7):
        sums[unsafe_offset=k] = 0; maxs[unsafe_offset=k] = 0
    var rays = 0
    for i in range(n):
        if w[unsafe_offset=i * 12 + 11] != Int32(2):
            continue
        rays += 1
        for k in range(7):
            var v = Int(w[unsafe_offset=i * 12 + k])
            sums[unsafe_offset=k] += v
            maxs[unsafe_offset=k] = max(maxs[unsafe_offset=k], v)
    host.unsafe_free()
    var r = Float64(max(rays, 1))
    print("steps round", handle[].bench[unsafe_offset=11], "trace ms", trace_ms, "ns/ray", trace_ms * 1.0e6 / r)
    print("steps round", handle[].bench[unsafe_offset=11], "rays", rays,
          "top nodes", Float64(sums[unsafe_offset=0]) / r, "top tris", Float64(sums[unsafe_offset=1]) / r,
          "inst nodes", Float64(sums[unsafe_offset=2]) / r, "inst entered", Float64(sums[unsafe_offset=3]) / r,
          "blas nodes", Float64(sums[unsafe_offset=4]) / r, "blas tris", Float64(sums[unsafe_offset=5]) / r, "curve prims", Float64(sums[unsafe_offset=6]) / r)
    print("steps max: top nodes", maxs[unsafe_offset=0], "top tris", maxs[unsafe_offset=1], "inst nodes", maxs[unsafe_offset=2], "inst entered", maxs[unsafe_offset=3],
          "blas nodes", maxs[unsafe_offset=4], "blas tris", maxs[unsafe_offset=5], "curve prims", maxs[unsafe_offset=6])
    sums.unsafe_free(); maxs.unsafe_free()
    handle[].bench[unsafe_offset=11] += 1
    if handle[].bench[unsafe_offset=11] >= 6:
        _ = external_call["exit", NoneType, Int32](Int32(0))

def _gpu_bounce_kernels(
    handle: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    n: Int, grid_full: Int,
    max_depth: Int32,
    use_vulkan_rt: Bool = False,
    interop_scene: VulkanInteropRtSceneHandle = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
    interop_rays_buf: Optional[DeviceBuffer[DType.float32]] = None,
    interop_results_buf: Optional[DeviceBuffer[DType.float32]] = None,
    mesh_material_idx_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    mesh_al_idx_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    n_meshes_vk: Int = 0,
    # ReSTIR DI: only gpu_render_sample passes these (one path per pixel, so
    # tid is a valid pixel index). gpu_render_wavefront leaves them inert.
    use_restir: Bool = False,
    restir_read: Pointer[DIReservoir, MutUntrackedOrigin] = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling(),
    restir_write: Pointer[DIReservoir, MutUntrackedOrigin] = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling(),
    # Phase 7.3: same "only gpu_render_sample passes these" contract as
    # use_restir/restir_read/restir_write above, for volume-scatter vertices.
    use_vol_restir_reuse: Bool = False,
    restir_vol_read: Pointer[VolReservoir, MutUntrackedOrigin] = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling(),
    restir_vol_write: Pointer[VolReservoir, MutUntrackedOrigin] = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling(),
    # Per-pixel "already combined this frame" guard, reset by
    # gpu_render_sample before the bounce-round loop starts -- see
    # _sample_medium_core's own comment on vol_used for the bug this fixes.
    restir_vol_used: Pointer[Int8, MutUntrackedOrigin] = Pointer[Int8, MutUntrackedOrigin].unsafe_dangling(),
    # Spatial reuse (2026-09-08): same G-buffers DI's own spatial reuse
    # already reads, harmless to pass unconditionally (see
    # _sample_medium_core's matching comment).
    restir_vol_gbuf_depth: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    restir_vol_gbuf_world_pos: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    restir_vol_frame_w: Int32 = Int32(0),
    restir_vol_frame_h: Int32 = Int32(0),
    # Object-instancing decode for Vulkan RT hits (see
    # vulkaninterop_unpack_results_kernel) -- None for scenes with no
    # instancing, matching every other Optional buffer above.
    instance_base_mesh_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    # --rt-hardware: the deferred shadow tasks are freed by their resolve pass, so only the first round of a batch resets them.
    round: Int = 0,
    prev_live: Int = 0,
) raises -> Int:
    comptime block_size = 256
    var grid_dim = grid_full
    var sd = handle[].scene_descriptor()
    var rt_compact = use_vulkan_rt and hw_rt_active()
    var live_paths = n
    # The CUDA traversal kernel does the max-depth marking itself, and the
    # cone growth too unless a curve pass still has to rewrite tHit.
    var fuse_cone = (not use_vulkan_rt) and handle[].curves.n_curves == 0
    # Path index lists in active_idx_buf: the paths live this round (the RT pack's list, else compacted here) and the paths of
    # the material kind being shaded; counts in active_count_buf at [0] and [1 + kind].
    var ids_base = handle[].active_idx_buf.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var live_idx = ids_base.unsafe_offset((round % 2) * n if rt_compact else 0)
    var live_count = handle[].active_count_buf.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var kind_idx = ids_base.unsafe_offset(3 * n)
    var path_ptr_c = handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    if not use_vulkan_rt:
        handle[].ctx.enqueue_memset(handle[].active_count_buf, UInt8(0))
        handle[].ctx.enqueue_function[compact_active_paths_gpu](
            path_ptr_c, Int64(n), live_idx, live_count,
            grid_dim=grid_dim, block_dim=block_size,
        )
    if use_vulkan_rt and not rt_compact:
        handle[].ctx.enqueue_function[deactivate_paths_past_maxdepth_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            Int64(n), max_depth,
            grid_dim=grid_dim, block_dim=block_size,
        )
    if rt_compact:
        live_paths = rtcore_closest_hit_gpu(
            handle[].ctx, handle[].path_buf, handle[].inter_buf, sd,
            interop_rays_buf.value(), interop_results_buf.value(), handle[].rt_scratch_buf,
            handle[].active_idx_buf, handle[].active_count_buf,
            mesh_material_idx_buf.value(), mesh_al_idx_buf.value(), n_meshes_vk, n, max_depth, instance_base_mesh_buf,
            handle[].spheres_buf.unsafe_ptr().unsafe_bitcast[Sphere](), handle[].n_spheres, round, prev_live, handle[].bench,
        )
        if live_paths == 0:
            return 0                                    # every path is finished: the remaining kernels would be no-ops
        grid_dim = ceildiv(live_paths, block_size)     # the kernels below walk the live list or its subsets
        _bench_stage(handle, 4)
    elif use_vulkan_rt:
        vulkaninterop_rt_traverse_paths_gpu(
            handle[].ctx,
            handle[].path_buf,
            handle[].inter_buf,
            sd,
            interop_scene,
            interop_rays_buf.value(),
            interop_results_buf.value(),
            mesh_material_idx_buf.value(),
            mesh_al_idx_buf.value(),
            n_meshes_vk,
            n,
            instance_base_mesh_buf,
            handle[].spheres_buf.unsafe_ptr().unsafe_bitcast[Sphere](),
            handle[].n_spheres,
            handle[].rt_scratch_buf,
            handle[].meshes.has_alpha,
        )
    else:
        # Curve, instance and alpha code halves the kernel's occupancy; compile it out when the scene has none.
        var rare = handle[].curves.n_curves > 0 or handle[].n_instances > 0
        var alpha = handle[].meshes.has_alpha
        if rare and alpha:
            _enqueue_traverse[True, True](handle, sd, n, max_depth, fuse_cone, live_idx, live_count, grid_dim, block_size)
        elif rare:
            _enqueue_traverse[True, False](handle, sd, n, max_depth, fuse_cone, live_idx, live_count, grid_dim, block_size)
        elif alpha:
            _enqueue_traverse[False, True](handle, sd, n, max_depth, fuse_cone, live_idx, live_count, grid_dim, block_size)
        else:
            _enqueue_traverse[False, False](handle, sd, n, max_depth, fuse_cone, live_idx, live_count, grid_dim, block_size)
        _bench_stage(handle, 4, 0, 0)
        if handle[].bench[unsafe_offset=10] != 0 and rare:
            _count_steps(handle, sd, n, max_depth, alpha, live_idx, live_count, grid_dim, block_size)
    # Both traversal branches converge here: grow the texture-footprint cone
    # by the segment just traced, before any material shading reads it.
    if not fuse_cone and not rt_compact:
        handle[].ctx.enqueue_function[accumulate_cone_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            Int64(n),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    # Deferred-candidate curve resolution only applies to the CUDA-native
    # intersection path (traverse_paths_gpu above, which defers candidates
    # into handle[]'s own curve_cand_* buffers). A Vulkan-RT render never
    # populates those buffers at all -- intersect_batch.comp resolves curve
    # hits itself, inline, as part of the SAME dispatch that traces meshes
    # (see vulkaninterop_rt_traverse_paths_gpu / vulkaninterop_unpack_
    # results_kernel's hitFlag==2 branch) -- so this whole compact+resolve
    # pass is CUDA-native-only.
    if handle[].curves.n_curves > 0 and not use_vulkan_rt:
        handle[].ctx.enqueue_function[reset_curve_counter_gpu](
            handle[].curves.compact_counter_ptr(),
            grid_dim=1, block_dim=1,
        )
        handle[].ctx.enqueue_function[compact_curve_paths_gpu](
            handle[].curves.cand_count_ptr(),
            Int64(n),
            handle[].curves.compact_path_ptr(),
            handle[].curves.compact_counter_ptr(),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[resolve_curve_candidates_gpu](
            handle[].curves.compact_path_ptr(),
            handle[].curves.compact_counter_ptr(),
            handle[].curves.cand_prim_ptr(),
            handle[].curves.cand_count_ptr(),
            handle[].curves.cand_offset_ptr(),
            sd,
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            Int64(n),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    if use_vulkan_rt and not rt_compact:
        handle[].ctx.enqueue_memset(handle[].active_count_buf, UInt8(0))
        handle[].ctx.enqueue_function[compact_active_paths_gpu](
            path_ptr_c, Int64(n), live_idx, live_count,
            grid_dim=grid_dim, block_dim=block_size,
        )
    if handle[].has_sss_walk:
        # Count slot 14 is free (15 counts the software shadow tasks); the per-kind list is refilled only by the shading below.
        handle[].ctx.enqueue_function[compact_walking_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(14),
            grid_dim=grid_dim, block_dim=block_size)
        var inter_ptr = handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
        if rt_compact and env_str["GONZALES_SSS_RT"]() != "0":
            var instance_base = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
            if instance_base_mesh_buf:
                instance_base = instance_base_mesh_buf.value().unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
            rtcore_sss_walk_gpu(handle[].ctx, path_ptr_c, inter_ptr, sd, interop_rays_buf.value(), interop_results_buf.value(),
                                handle[].active_idx_buf, handle[].active_count_buf, mesh_material_idx_buf.value(), mesh_al_idx_buf.value(),
                                n_meshes_vk, instance_base, 14, n)
        else:
            handle[].ctx.enqueue_function[sss_walk_gpu](path_ptr_c, inter_ptr, sd, kind_idx, live_count.unsafe_offset(14),
                                                        grid_dim=grid_dim, block_dim=block_size)
        _bench_stage(handle, 12, 14, 13)
    if handle[].media.n_mediums > 0 or handle[].has_interface_material:
        handle[].ctx.enqueue_function[sample_medium_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            Int64(n), live_idx, live_count,
            Int32(1) if use_vol_restir_reuse else Int32(0),
            restir_vol_read,
            restir_vol_write,
            restir_vol_used,
            restir_vol_gbuf_depth,
            restir_vol_gbuf_world_pos,
            restir_vol_frame_w,
            restir_vol_frame_h,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
        _bench_stage(handle, 12)
    var suppress_tasks = Pointer[SuppressTask, MutUntrackedOrigin].unsafe_dangling()
    if handle[].has_glass_material:
        suppress_tasks = handle[].suppress_buf.unsafe_ptr().unsafe_bitcast[SuppressTask]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    handle[].ctx.enqueue_function[shade_nee_preamble_gpu](
        handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        sd,
        handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
        Int64(n), live_idx, live_count,
        suppress_tasks,
        grid_dim=grid_dim,
        block_dim=block_size,
    )
    if handle[].has_glass_material:
        handle[].ctx.enqueue_function[resolve_suppress_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            suppress_tasks,
            Int64(n), live_idx, live_count,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    # mix is a pure selector (see shade_mix_gpu's docstring) -- enqueued
    # FIRST among the per-material kernels so its pending_mat/materialIndex
    # redirect is visible to whichever real kernel the sub-material resolves
    # to, later in this SAME launch-ordered sequence.
    _bench_stage(handle, 16)
    if handle[].has_material(MatKind.mix):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.mix)), Int32(MatKind.mix),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_mix_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.mix)),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    # Phase 0.4 (docs/A2_restir_migration_plan.md): reset_shadow_tasks_gpu
    # and the shadow resolve call below are real, verified
    # machinery -- built, buffer-sized correctly (shadow_buf now matches
    # path_buf/inter_buf's n_pixels × WAVEFRONT_BATCH sizing), and confirmed
    # via render comparison against inline NEE for a single deferred shadow
    # ray per pixel per bounce. But every per-material kernel below is left
    # at enqueue_shadow=False (shadow_tasks is threaded through as a real
    # pointer and ready, not removed) rather than flipped on, because of a
    # real, structural mismatch discovered while verifying this: ShadowTask
    # holds ONE task per pixel, while _shade_diffuse_nee/_nee_area_lights/
    # _shade_conductor_nee/etc. (shading.mojo) each loop over MULTIPLE light
    # types per bounce (area, sphere, distant, point, infinite), calling
    # _shadow_contribute once per candidate. Under enqueue_shadow=True that
    # write is `ctx.shadow_tasks[ctx.path_idx] = ShadowTask(...)` --  an
    # OVERWRITE, not an accumulation -- so only the last light type resolved
    # this bounce survives; every earlier one silently vanishes. Measured on
    # real scenes: glass-of-water (mean radiance dropped 88%), curly-hair
    # (91%), material-testball (9%) -- cornell-box (single area light, one
    # NEE candidate per pixel) was the only scene unaffected, which is what
    # hid this until a multi-light comparison render caught it.
    # This single-slot design IS correct for its actual intended consumer:
    # Phase 2 (ReSTIR DI)'s reservoir winner is BY CONSTRUCTION exactly one
    # light candidate per pixel after resampling. Do not flip any of these 6
    # kernels' enqueue_shadow to True for today's multi-candidate NEE loops
    # without first either (a) giving ShadowTask N slots (N = max
    # simultaneous light types, currently 5) with accumulate semantics, or
    # (b) restricting deferral to a genuinely single-candidate call site.
    # --rt-hardware: the shade kernels defer their shadow rays (SHADOW_SLOTS per path) and the RT cores trace them after
    # the last material kernel. Without it shadow_ptr is dangling and every shadow ray is traced inline, as before.
    _bench_stage(handle, 17 + Int(MatKind.mix))
    var hw_shadow = use_vulkan_rt and hw_shadow_slots() > 0 and Int(handle[].shadow_slots) == SHADOW_SLOTS
    var usable_slots = hw_shadow_slots() if hw_shadow else 0
    var shadow_slots = SHADOW_SLOTS if hw_shadow else 1
    # Software BVH: the diffuse and coated kernels only queue their shadow rays and sw_resolve_shadow_gpu traces them after
    # the last material kernel. Needs the task buffer (no media), no guiding/ReSTIR, and no live MNEE (its probe wants the
    # shadow result inline).
    var sw_shadow_ok = (not use_vulkan_rt) and Int(handle[].shadow_slots) == SHADOW_SLOTS and handle[].media.n_mediums == 0 \
        and not use_restir and not guide_is_active(handle[].guide_write) and not env_on["GONZALES_NO_SW_SHADOW"]()
    var sw_shadow = sw_shadow_ok and not handle[].has_glass_material
    # Hair NEE has no MNEE probe, so its shadow rays are deferred with glass in the scene too (the fur's rays dominate).
    var sw_shadow_hair = sw_shadow_ok and handle[].has_material(MatKind.hair)
    var shadow_ptr = Pointer[ShadowTask, MutUntrackedOrigin].unsafe_dangling()
    if hw_shadow or sw_shadow:
        shadow_ptr = handle[].shadow_buf.unsafe_ptr().unsafe_bitcast[ShadowTask]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var hair_shadow_ptr = shadow_ptr
    if sw_shadow_hair:
        hair_shadow_ptr = handle[].shadow_buf.unsafe_ptr().unsafe_bitcast[ShadowTask]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    # Software shading queues tasks only when sw_shadow (cleared once at allocation, freed by sw_resolve_shadow_gpu); the
    # reset below is --rt-hardware's.
    if hw_shadow and round == 0 and usable_slots == SHADOW_SLOTS:
        handle[].ctx.enqueue_memset(handle[].shadow_buf, UInt8(0))      # every slot free (active == 0)
    elif hw_shadow and round == 0:
        handle[].ctx.enqueue_function[reset_shadow_tasks_gpu](
            handle[].shadow_buf.unsafe_ptr().unsafe_bitcast[ShadowTask](),
            Int64(n),
            Int64(shadow_slots),
            Int64(usable_slots),
            grid_dim=grid_full, block_dim=block_size,
        )
    var path_base = handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var shared_ctx = shared_shade_context(sd, handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](), path_base, use_restir, shadow_ptr)
    if handle[].ad.nparam > 0:
        shared_ctx.ad = ADRecorder(handle[].ad.verts, handle[].ad.nee, handle[].ad.scratch, handle[].ad.dparams,
                                   Int(path_base), handle[].ad.replay, handle[].ad.no_rr)
    shared_ctx.ad.no_rr = handle[].ad.no_rr
    shared_ctx.guide = handle[].guide_read
    shared_ctx.guide_write = handle[].guide_write
    if xert_active():
        shared_ctx.xe = xert_scene()
        shared_ctx.xe.alpha = Int32(1) if xert_alpha() else Int32(0)
        if instance_base_mesh_buf:
            shared_ctx.xe.base_mesh = instance_base_mesh_buf.value().unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    comptime assert size_of[ShadeContext]() <= 1024, "grow GpuSceneHandle.shade_ctx_buf"
    handle[].ctx.enqueue_copy(handle[].shade_ctx_buf, Pointer(to=shared_ctx).unsafe_bitcast[UInt8]())
    if handle[].has_glass_material:
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse)), Int32(MatKind.diffuse),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_diffuse_gpu[True]](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse)),
            Int32(1) if use_restir else Int32(0),
            restir_read,
            restir_write,
            handle[].atrous_normals_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].atrous_depth_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].gbuf_material_id_buf.unsafe_ptr().unsafe_bitcast[Int32](),
            handle[].gbuf_worldpos_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].film.width,
            handle[].film.height,
            shadow_ptr,
            handle[].shade_ctx_buf.unsafe_ptr().unsafe_bitcast[ShadeContext]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    else:
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse)), Int32(MatKind.diffuse),
            grid_dim=grid_dim, block_dim=block_size,
        )
        if sw_shadow:
                handle[].ctx.enqueue_function[shade_diffuse_gpu[False, True]](
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                sd,
                handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse)),
                Int32(1) if use_restir else Int32(0),
                restir_read,
                restir_write,
                handle[].atrous_normals_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].atrous_depth_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].gbuf_material_id_buf.unsafe_ptr().unsafe_bitcast[Int32](),
                handle[].gbuf_worldpos_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].film.width,
                handle[].film.height,
                shadow_ptr,
                handle[].shade_ctx_buf.unsafe_ptr().unsafe_bitcast[ShadeContext]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
        else:
                handle[].ctx.enqueue_function[shade_diffuse_gpu[False]](
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                sd,
                handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse)),
                Int32(1) if use_restir else Int32(0),
                restir_read,
                restir_write,
                handle[].atrous_normals_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].atrous_depth_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].gbuf_material_id_buf.unsafe_ptr().unsafe_bitcast[Int32](),
                handle[].gbuf_worldpos_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].film.width,
                handle[].film.height,
                shadow_ptr,
                handle[].shade_ctx_buf.unsafe_ptr().unsafe_bitcast[ShadeContext]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
    _bench_stage(handle, 17 + Int(MatKind.diffuse))
    if handle[].has_material(MatKind.coated_diffuse):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.coated_diffuse)), Int32(MatKind.coated_diffuse),
            grid_dim=grid_dim, block_dim=block_size,
        )
        if sw_shadow:
            handle[].ctx.enqueue_function[shade_coated_diffuse_gpu[True]](
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                sd,
                handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.coated_diffuse)),
                shadow_ptr,
                handle[].shade_ctx_buf.unsafe_ptr().unsafe_bitcast[ShadeContext]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
        else:
            handle[].ctx.enqueue_function[shade_coated_diffuse_gpu[False]](
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                sd,
                handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.coated_diffuse)),
                shadow_ptr,
                handle[].shade_ctx_buf.unsafe_ptr().unsafe_bitcast[ShadeContext]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
    _bench_stage(handle, 17 + Int(MatKind.coated_diffuse))
    if handle[].has_material(MatKind.diffuse_transmit):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse_transmit)), Int32(MatKind.diffuse_transmit),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_diffuse_transmit_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.diffuse_transmit)),
            shadow_ptr,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.diffuse_transmit))
    if handle[].has_material(MatKind.conductor):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.conductor)), Int32(MatKind.conductor),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_conductor_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.conductor)),
            shadow_ptr,
            _gsms_queue(handle),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.conductor))
    if handle[].has_material(MatKind.measured):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.measured)), Int32(MatKind.measured),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_measured_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.measured)),
            shadow_ptr,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.measured))
    if handle[].has_material(MatKind.dielectric):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.dielectric)), Int32(MatKind.dielectric),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_dielectric_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.dielectric)),
            shadow_ptr,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.dielectric))
    if handle[].has_material(MatKind.thin_dielectric):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.thin_dielectric)), Int32(MatKind.thin_dielectric),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_thin_dielectric_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.thin_dielectric)),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.thin_dielectric))
    if handle[].has_material(MatKind.coated_conductor):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.coated_conductor)), Int32(MatKind.coated_conductor),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_coated_conductor_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.coated_conductor)),
            shadow_ptr,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.coated_conductor))
    if handle[].has_material(MatKind.interface) or handle[].media.n_mediums > 0:
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.interface)), Int32(MatKind.interface),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_interface_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.interface)),
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    if handle[].media.n_mediums > 0 or handle[].has_interface_material:
        handle[].ctx.enqueue_function[update_medium_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            Int64(n), live_idx, live_count,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.interface))
    if handle[].has_material(MatKind.hair):
        handle[].ctx.enqueue_function[compact_by_kind_gpu](
            path_ptr_c, live_idx, live_count, kind_idx, live_count.unsafe_offset(1 + Int(MatKind.hair)), Int32(MatKind.hair),
            grid_dim=grid_dim, block_dim=block_size,
        )
        handle[].ctx.enqueue_function[shade_hair_gpu](
            handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].inter_buf.unsafe_ptr().unsafe_bitcast[Intersection]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            sd,
            handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
            Int64(n), kind_idx, live_count.unsafe_offset(1 + Int(MatKind.hair)),
            hair_shadow_ptr,
            grid_dim=grid_dim,
            block_dim=block_size,
        )
    _bench_stage(handle, 17 + Int(MatKind.hair))
    _bench_stage(handle, 5)
    if sw_shadow or sw_shadow_hair:
        shadow_ptr = hair_shadow_ptr
        var sw_ids = ids_base.unsafe_offset(n)      # [n, 3n) is unused without the RT cores and holds a task per slot
        var sw_count = live_count.unsafe_offset(15)     # zeroed with the other counters at the start of the round
        var task_grid = ceildiv(n * SHADOW_SLOTS, block_size)
        handle[].ctx.enqueue_function[sw_pack_shadow_tasks_gpu](
            shadow_ptr, live_idx, live_count, sw_ids, sw_count,
            grid_dim=task_grid, block_dim=block_size,
        )
        var rare = handle[].curves.n_curves > 0 or handle[].n_instances > 0
        var alpha = handle[].meshes.has_alpha
        if rare and alpha:
            handle[].ctx.enqueue_function[sw_resolve_shadow_gpu[True, True]](sd, shadow_ptr, sw_ids, sw_count, grid_dim=task_grid, block_dim=block_size)
        elif rare:
            handle[].ctx.enqueue_function[sw_resolve_shadow_gpu[True, False]](sd, shadow_ptr, sw_ids, sw_count, grid_dim=task_grid, block_dim=block_size)
        elif alpha:
            handle[].ctx.enqueue_function[sw_resolve_shadow_gpu[False, True]](sd, shadow_ptr, sw_ids, sw_count, grid_dim=task_grid, block_dim=block_size)
        else:
            handle[].ctx.enqueue_function[sw_resolve_shadow_gpu[False, False]](sd, shadow_ptr, sw_ids, sw_count, grid_dim=task_grid, block_dim=block_size)
        handle[].ctx.enqueue_function[sw_add_shadow_gpu](path_ptr_c, shadow_ptr, live_idx, live_count, shared_ctx.ad.nee, shared_ctx.ad.dparams, Int64(1) if shared_ctx.ad.replay else Int64(0), grid_dim=grid_dim, block_dim=block_size)
        _bench_stage(handle, 6, 15, 1)
    # Phase 0.4: resolve whatever shadow rays this bounce's per-material
    # kernels deferred above. Currently a verified no-op in production --
    # every per-material kernel above still enqueues with enqueue_shadow=
    # False (see that block's own comment for why), so reset_shadow_tasks_gpu
    # zeroed every slot and nothing here ever finds task.active != 0. Kept
    # enqueued (not removed) because Phase 2 (ReSTIR DI) is expected to be
    # this resolve kernel's first real, single-candidate-per-pixel consumer.
    # Software BVH only, even when use_vulkan_rt is set -- this machinery isn't
    # wired to Vulkan RT yet.
    if hw_shadow:
        var shadow_instance_base = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        if instance_base_mesh_buf:
            shadow_instance_base = instance_base_mesh_buf.value().unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
        rtcore_shadow_rays_compact_gpu(handle[].ctx, handle[].path_buf, handle[].shadow_buf,
            interop_rays_buf.value(), interop_results_buf.value(), handle[].active_idx_buf, handle[].active_count_buf, n,
            sd, handle[].n_spheres,
            handle[].rt_scratch_buf, n_meshes_vk, shadow_instance_base, round, live_paths, handle[].bench)
        _bench_stage(handle, 6)
    return live_paths


# Render one sample pass into the persistent film buffer.
# Ray generation runs on GPU — no CPU-side path buffer or PCIe upload needed.
def gpu_render_sample[Oc: Origin[mut=True]](
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    c2w: Pointer[Float32, Oc],
    si: Int32, log2spp: Int32, n_base4: Int32,
    seed_dim0: UInt32, seed_dim1: UInt32,
    rng_seed_lo: UInt32, rng_seed_hi: UInt32,
    n: Int64,
    maxDepth: Int32,
    sample_clamp: Float32 = Float32(0.0),   # pbrt's per-sample maxcomponentvalue, iso-divided
    use_restir: Bool = False,
    frame_index: Int = 0,
    use_vol_restir_reuse: Bool = False,
):
    var n_int = Int(n)
    if n_int == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            # Update c2w for this frame
            handle[].ctx.enqueue_copy(handle[].c2w_buf, c2w.unsafe_bitcast[UInt8]())
            comptime block_size = 256
            var grid_dim = ceildiv(n_int, block_size)
            # Generate primary rays on GPU
            handle[].ctx.enqueue_function[gen_primary_rays_gpu](
                handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                handle[].r2c_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].c2w_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                Int64(handle[].film.width), Int64(handle[].film.height),
                si, log2spp, n_base4,
                seed_dim0, seed_dim1,
                rng_seed_lo, rng_seed_hi,
                handle[].filter.sigma, handle[].filter.norm_x, handle[].filter.support_x,
                handle[].filter.norm_y, handle[].filter.support_y,
                handle[].filter.type,
                Int64(n_int),
                handle[].lens.radius, handle[].lens.focal_distance, handle[].lens.shutter[0], handle[].lens.shutter[1],
                Int32(1) if handle[].lens.timed else Int32(0),
                handle[].scene_descriptor().motion,
                grid_dim=grid_dim,
                block_dim=block_size,
            )
            # ReSTIR reservoir ping-pong. Spatial reuse reads neighbouring
            # pixels, which other threads are writing this frame, so the read
            # side must be the PREVIOUS frame's finished buffer. Alternating on
            # frame parity gives that without any copy.
            var restir_rd = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
            var restir_wr = Pointer[DIReservoir, MutUntrackedOrigin].unsafe_dangling()
            if use_restir:
                var buf_a = handle[].restir_a_buf.unsafe_ptr().unsafe_bitcast[DIReservoir]()
                var buf_b = handle[].restir_b_buf.unsafe_ptr().unsafe_bitcast[DIReservoir]()
                if frame_index % 2 == 0:
                    restir_rd = buf_a; restir_wr = buf_b
                else:
                    restir_rd = buf_b; restir_wr = buf_a
            # Phase 7.3: same ping-pong rule as DI's above, own buffer pair.
            # Temporal-only (no spatial neighbour reads), so the same-frame
            # in-flight-write race spatial reuse would need to worry about
            # doesn't apply here, but ping-ponging costs nothing and keeps
            # this consistent with every other reservoir buffer in the file.
            var vol_rd = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
            var vol_wr = Pointer[VolReservoir, MutUntrackedOrigin].unsafe_dangling()
            var vol_used_ptr = Pointer[Int8, MutUntrackedOrigin].unsafe_dangling()
            var vol_gbuf_depth_ptr = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            var vol_gbuf_world_pos_ptr = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            var vol_fw = Int32(0)
            var vol_fh = Int32(0)
            if use_vol_restir_reuse:
                var vbuf_a = handle[].restir_vol_a_buf.unsafe_ptr().unsafe_bitcast[VolReservoir]()
                var vbuf_b = handle[].restir_vol_b_buf.unsafe_ptr().unsafe_bitcast[VolReservoir]()
                if frame_index % 2 == 0:
                    vol_rd = vbuf_a; vol_wr = vbuf_b
                else:
                    vol_rd = vbuf_b; vol_wr = vbuf_a
                vol_used_ptr = handle[].restir_vol_used_buf.unsafe_ptr().unsafe_bitcast[Int8]()
                handle[].ctx.enqueue_function[reset_vol_used_gpu](
                    vol_used_ptr, Int64(n_int), grid_dim=grid_dim, block_dim=block_size,
                )
                # Spatial reuse: the SAME G-buffers DI's own spatial reuse
                # already reads (gen_aux_buffers_gpu populates them
                # unconditionally every frame, see gpu_gen_aux_buffers).
                vol_gbuf_depth_ptr = handle[].atrous_depth_buf.unsafe_ptr().unsafe_bitcast[Float32]()
                vol_gbuf_world_pos_ptr = handle[].gbuf_worldpos_buf.unsafe_ptr().unsafe_bitcast[Float32]()
                vol_fw = handle[].film.width
                vol_fh = handle[].film.height
            # See geometry.mojo's TERMINAL_SEGMENT_GRACE_ROUNDS: a maxdepth-
            # capped path still needs one more round to trace the ray from
            # its last real scatter and collect whatever it lands on or
            # escapes to. UNCONDITIONAL and universal, unlike the two
            # conditional margins below (a different reason: free null-
            # interface rounds / the SSS walk), which stay scene-gated.
            var gpu_max_rounds = Int(maxDepth) + TERMINAL_SEGMENT_GRACE_ROUNDS
            # Padding beyond the +1 above is CONDITIONAL on the scene
            # containing a medium or an `interface` material -- the only
            # things that make a null crossing -- because there is no
            # per-round host sync here (unlike the CPU loop's cheap
            # `anyActive` early-exit) to make extra rounds free: each one is a
            # real, unconditional dispatch of every kernel in
            # _gpu_bounce_kernels. Gating on media alone starved paths through
            # medium-free interface glass (pavilion interior 0.945x pbrt).
            comptime _MEDIUM_INTERFACE_MARGIN = 8
            # An SSS interior is walked one scattering event per round and
            # those steps are not charged to maxDepth (Medium.is_sss), so
            # the round count is what actually bounds the walk. Unlike the
            # margin above this is a large budget, and unlike the CPU loop
            # there is no `anyActive` early exit here -- every round is a real
            # dispatch. Gated on the scene actually containing an SSS medium
            # so no other scene pays for it.
            comptime _SSS_WALK_ROUNDS = 256
            if handle[].media.n_mediums > 0 or handle[].has_interface_material:
                gpu_max_rounds += _MEDIUM_INTERFACE_MARGIN
            if handle[].media.has_sss_medium or handle[].has_sss_walk:
                gpu_max_rounds += _SSS_WALK_ROUNDS
            _bench_stage(handle, 9)
            _gsms_begin(handle)
            for _ in range(gpu_max_rounds):
                _ = _gpu_bounce_kernels(handle, n_int, grid_dim, maxDepth,
                                    use_restir=use_restir,
                                    restir_read=restir_rd, restir_write=restir_wr,
                                    use_vol_restir_reuse=use_vol_restir_reuse,
                                    restir_vol_read=vol_rd, restir_vol_write=vol_wr,
                                    restir_vol_used=vol_used_ptr,
                                    restir_vol_gbuf_depth=vol_gbuf_depth_ptr,
                                    restir_vol_gbuf_world_pos=vol_gbuf_world_pos_ptr,
                                    restir_vol_frame_w=vol_fw, restir_vol_frame_h=vol_fh)
            _gsms_resolve(handle)
            handle[].ctx.enqueue_function[accumulate_film_gpu](
                handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].albedo_film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                handle[].film_sq_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                Int64(n_int), sample_clamp,
                        handle[].spectral.coeffs_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        Int64(handle[].spectral.res),
        handle[].spectral.cie_x_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_y_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_z_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.d65_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        grid_dim=grid_dim,
                block_dim=block_size,
            )
            if handle[].bench[unsafe_offset=3] != 0:
                handle[].ctx.synchronize()
        except e:
            print("GPU render sample failed: " + String(e))
            _stop_if_out_of_memory(String(e))


# Wavefront render: generates actual_batch samples worth of primary rays for all pixels,
# runs the full bounce loop over n_pixels × actual_batch paths together, then accumulates.
# Caller loops over spp in steps of WAVEFRONT_BATCH; progress reporting is up to the caller.
def gpu_render_wavefront(
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    c2w: Pointer[Float32, MutUntrackedOrigin],
    si_start: Int32, actual_batch: Int32,
    log2spp: Int32, n_base4: Int32,
    seed_dim0: UInt32, seed_dim1: UInt32,
    rng_seed_lo: UInt32, rng_seed_hi: UInt32,
    n: Int64,
    maxDepth: Int32,
    sample_clamp: Float32 = Float32(0.0),   # pbrt's per-sample maxcomponentvalue, iso-divided
    # Task #163 stage 3: when use_vulkan_rt, every bounce's primary
    # intersection test is routed through the CUDA/Vulkan interop RT
    # backend (vulkaninterop_rt_traverse_paths_gpu, zero CPU sync) instead
    # of the traverse_paths_gpu CUDA kernel below -- caller must only set
    # this for scenes with no curves/spheres (object instancing IS
    # supported now -- see vulkaninterop_rt_create_scene/
    # vulkaninterop_rt_traverse_paths_gpu's docstrings). The interop_*/
    # mesh_*_buf/n_meshes_vk params are ignored when use_vulkan_rt is False.
    use_vulkan_rt: Bool = False,
    interop_scene: VulkanInteropRtSceneHandle = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
    interop_rays_buf: Optional[DeviceBuffer[DType.float32]] = None,
    interop_results_buf: Optional[DeviceBuffer[DType.float32]] = None,
    mesh_material_idx_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    mesh_al_idx_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    n_meshes_vk: Int = 0,
    instance_base_mesh_buf: Optional[DeviceBuffer[DType.uint8]] = None,
    # Ptex demand paging: 1 = withhold the samples that met a face not loaded yet and mark them in
    # handle.ptex_redo_buf; 2 = the same, rendering the samples handle.ptex_redo_si_buf lists per slot.
    ptex_mode: Int32 = Int32(0),
):
    # --restir batch rendering does not go through this function at all
    # (docs/A2_restir_migration_plan.md, pipeline.mojo's batch GPU branch):
    # WAVEFRONT_BATCH (8) concurrent samples per pixel per dispatch made
    # reservoir reuse either meaningless (plain RIS, no persistence) or
    # actively wrong (an attempted "N readers, 1 writer" reservoir-sharing
    # scheme measured a real, unexplained divergence and was reverted --
    # see project memory). Batch --restir instead loops gpu_render_sample
    # (1 sample/pixel/dispatch, same proven-correct path
    # --interactive-frames uses) so there is only ever one reader/writer
    # per pixel. This function is unconditionally RIS-and-reuse-free.
    var n_pix = Int(n)
    var batch  = Int(actual_batch)
    var n_total = n_pix * batch
    if n_total == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            # Adaptive sampling: converged pixels take no paths (gpu_adaptive_update).
            var px_active = handle[].px_active_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]() if handle[].adaptive_threshold > Float32(0) else Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            handle[].ctx.enqueue_copy(handle[].c2w_buf, c2w.unsafe_bitcast[UInt8]())
            comptime block_size = 256
            var grid_total = ceildiv(n_total, block_size)
            var grid_pix   = ceildiv(n_pix, block_size)
            # A gradient render replays the batch from the same seeds (integrators/pt/prb.mojo).
            var ad_on = handle[].ad.nparam > 0
            for ad_pass in range(2 if ad_on else 1):
                handle[].ctx.enqueue_function[gen_primary_rays_wavefront_gpu](
                    handle[].sobol_buf.unsafe_ptr().unsafe_bitcast[UInt32](),
                    handle[].r2c_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                    handle[].c2w_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                    handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                    Int64(handle[].film.width), Int64(handle[].film.height),
                    si_start, log2spp, n_base4,
                    seed_dim0, seed_dim1, rng_seed_lo, rng_seed_hi,
                    handle[].filter.sigma, handle[].filter.norm_x, handle[].filter.support_x,
                    handle[].filter.norm_y, handle[].filter.support_y,
                    handle[].filter.type,
                    Int64(n_total), Int64(n_pix),
                    handle[].filter_lut_buf.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]() if handle[].filter.type == Int32(0) else Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    handle[].lens.radius, handle[].lens.focal_distance, handle[].lens.shutter[0], handle[].lens.shutter[1],
                    Int32(1) if handle[].lens.timed else Int32(0),
                    handle[].scene_descriptor().motion,
                    handle[].ptex_redo_si_buf.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), ptex_mode,
                    px_active,
                    grid_dim=grid_total,
                    block_dim=block_size,
                )
                # See geometry.mojo's TERMINAL_SEGMENT_GRACE_ROUNDS: a maxdepth-
                # capped path still needs one more round to trace the ray from
                # its last real scatter and collect whatever it lands on or
                # escapes to. UNCONDITIONAL and universal, unlike the two
                # conditional margins below (a different reason: free null-
                # interface rounds / the SSS walk), which stay scene-gated.
                var gpu_max_rounds = Int(maxDepth) + TERMINAL_SEGMENT_GRACE_ROUNDS
                # Padding beyond the +1 above is CONDITIONAL on the scene
                # containing a medium or an `interface` material -- the only
                # things that make a null crossing -- because there is no
                # per-round host sync here (unlike the CPU loop's cheap
                # `anyActive` early-exit) to make extra rounds free: each one is a
                # real, unconditional dispatch of every kernel in
                # _gpu_bounce_kernels. Gating on media alone starved paths through
                # medium-free interface glass (pavilion interior 0.945x pbrt).
                comptime _MEDIUM_INTERFACE_MARGIN = 8
                # An SSS interior is walked one scattering event per round and
                # those steps are not charged to maxDepth (Medium.is_sss), so
                # the round count is what actually bounds the walk. Unlike the
                # margin above this is a large budget, and unlike the CPU loop
                # there is no `anyActive` early exit here -- every round is a real
                # dispatch. Gated on the scene actually containing an SSS medium
                # so no other scene pays for it.
                comptime _SSS_WALK_ROUNDS = 256
                if handle[].media.n_mediums > 0 or handle[].has_interface_material:
                    gpu_max_rounds += _MEDIUM_INTERFACE_MARGIN
                if handle[].media.has_sss_medium or handle[].has_sss_walk:
                    gpu_max_rounds += _SSS_WALK_ROUNDS
                var live_paths = n_total
                var round_log = env_on["GONZALES_ROUND_LOG"]()
                var log_line = String("rounds live:")
                _gsms_begin(handle)
                for round in range(gpu_max_rounds):
                    if ad_pass == 1:
                        _ad_flush(handle, n_total, grid_total)
                    live_paths = _gpu_bounce_kernels(
                        handle, n_total, grid_total, maxDepth,
                        use_vulkan_rt, interop_scene, interop_rays_buf, interop_results_buf,
                        mesh_material_idx_buf, mesh_al_idx_buf, n_meshes_vk,
                        instance_base_mesh_buf=instance_base_mesh_buf,
                        round=round, prev_live=live_paths,
                    )
                    handle[].bench[unsafe_offset=14] += 1   # rounds, for the session report
                    if live_paths == n_total and not use_vulkan_rt:
                        live_paths = read_counter(handle[].ctx, handle[].active_count_buf, 0)   # the software path's compacted count
                    if round_log:
                        log_line += " " + String(live_paths)
                    if live_paths == 0:
                        break
                if round_log:
                    print(log_line, "of", n_total)
                _gsms_resolve(handle)
                if ad_pass == 0:
                    handle[].ctx.enqueue_function[accumulate_film_wavefront_gpu](
                    handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                    handle[].film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                    handle[].albedo_film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                    handle[].film_sq_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                    Int64(n_pix), Int64(batch), sample_clamp,
                            handle[].spectral.coeffs_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            Int64(handle[].spectral.res),
            handle[].spectral.cie_x_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].spectral.cie_y_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].spectral.cie_z_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].spectral.d65_buf.unsafe_ptr().unsafe_bitcast[Float32](),
            handle[].ptex_redo_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), ptex_mode,
            handle[].aux_film_buf.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            px_active, si_start,
            grid_dim=grid_pix,
                    block_dim=block_size,
                )
                if ad_on and ad_pass == 0:
                    _ad_replay_begin(handle, n_total, n_pix, grid_total)
                    handle[].ad.replay = True
                elif ad_pass == 1:
                    _ad_flush(handle, n_total, grid_total)
                    handle[].ad.replay = False
            if handle[].bench[unsafe_offset=3] != 0:
                handle[].ctx.synchronize()
        except e:
            print("GPU wavefront render failed: " + String(e))
            _stop_if_out_of_memory(String(e))


def _ad_replay_begin(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], n_total: Int, n_pix: Int, grid: Int) raises:
    handle[].ctx.enqueue_function[ad_replay_begin_gpu](
        handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        handle[].ad.verts, handle[].ad.finals, handle[].ad.scratch, handle[].ad.resid, Int64(n_total), Int64(n_pix),
        handle[].spectral.coeffs_buf.unsafe_ptr().unsafe_bitcast[Float32](), Int64(handle[].spectral.res),
        handle[].spectral.cie_x_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_y_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_z_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.d65_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        grid_dim=grid, block_dim=256)


def _ad_flush(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], n_total: Int, grid: Int) raises:
    handle[].ctx.enqueue_function[ad_flush_gpu](
        handle[].path_buf.unsafe_ptr().unsafe_bitcast[PathState]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        handle[].ad.verts, handle[].ad.nee, handle[].ad.finals, handle[].ad.scratch, handle[].ad.dparams, Int64(n_total),
        handle[].spectral.coeffs_buf.unsafe_ptr().unsafe_bitcast[Float32](), Int64(handle[].spectral.res),
        handle[].spectral.cie_x_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_y_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.cie_z_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        handle[].spectral.d65_buf.unsafe_ptr().unsafe_bitcast[Float32](),
        grid_dim=grid, block_dim=256)


def gpu_download_albedo[Of: Origin[mut=True]](
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    film: Pointer[Float32, Of],
    n: Int64,
):
    var n_int = Int(n)
    if n_int == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            handle[].ctx.enqueue_copy(film.unsafe_bitcast[UInt8](), handle[].albedo_film_buf)
            handle[].ctx.synchronize()
        except e:
            print("GPU download albedo failed: " + String(e))


# ── À-trous wavelet denoiser (Dammertz et al. 2010) ─────────────────────────
# Three kernels: normalize, variance estimate, one à-trous pass (5× ping-pong).

def gpu_clear_film(
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    n: Int64,
):
    var n_int = Int(n)
    if n_int == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            comptime block_size = 256
            var grid_dim = ceildiv(n_int, block_size)
            handle[].ctx.enqueue_function[clear_film_gpu](
                handle[].film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                Int64(n_int),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
            handle[].ctx.enqueue_function[clear_film_gpu](
                handle[].albedo_film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                Int64(n_int),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
            handle[].ctx.enqueue_function[clear_scalar_film_gpu](
                handle[].film_sq_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                Int64(n_int),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
            handle[].ctx.enqueue_function[clear_film_gpu](
                handle[].aux_film_buf.unsafe_ptr().unsafe_bitcast[Float32](),
                Int64(n_int),
                grid_dim=grid_dim,
                block_dim=block_size,
            )
            handle[].ctx.enqueue_memset(handle[].px_active_buf, UInt8(1))
            handle[].ctx.synchronize()
        except e:
            print("GPU clear film failed: " + String(e))


def gpu_clear_restir(
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    n: Int64,
):
    """Reset both ReSTIR reservoir buffers. Call wherever gpu_clear_film is
    called: identity reprojection assumes the stored reservoir belongs to this
    pixel's shading point, which a camera move invalidates. Both buffers are
    cleared because which one is "read" this frame depends on frame parity."""
    var n_int = Int(n)
    if n_int == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            comptime block_size = 256
            var grid_dim = ceildiv(n_int, block_size)
            handle[].ctx.enqueue_function[reset_restir_reservoirs_gpu](
                handle[].restir_a_buf.unsafe_ptr().unsafe_bitcast[DIReservoir](),
                Int64(n_int), grid_dim=grid_dim, block_dim=block_size,
            )
            handle[].ctx.enqueue_function[reset_restir_reservoirs_gpu](
                handle[].restir_b_buf.unsafe_ptr().unsafe_bitcast[DIReservoir](),
                Int64(n_int), grid_dim=grid_dim, block_dim=block_size,
            )
            handle[].ctx.synchronize()
        except e:
            print("GPU clear restir failed: " + String(e))


def gpu_clear_restir_vol(
    handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin],
    n: Int64,
):
    """Reset both volume ReSTIR reservoir buffers (Phase 7.3). Call wherever
    gpu_clear_restir is called -- same identity-reprojection invalidation
    rule, same both-buffers-cleared reason (frame parity)."""
    var n_int = Int(n)
    if n_int == 0:
        return
    comptime if has_accelerator():
        try:
            var handle = handlePtr
            comptime block_size = 256
            var grid_dim = ceildiv(n_int, block_size)
            handle[].ctx.enqueue_function[reset_restir_vol_reservoirs_gpu](
                handle[].restir_vol_a_buf.unsafe_ptr().unsafe_bitcast[VolReservoir](),
                Int64(n_int), grid_dim=grid_dim, block_dim=block_size,
            )
            handle[].ctx.enqueue_function[reset_restir_vol_reservoirs_gpu](
                handle[].restir_vol_b_buf.unsafe_ptr().unsafe_bitcast[VolReservoir](),
                Int64(n_int), grid_dim=grid_dim, block_dim=block_size,
            )
            handle[].ctx.synchronize()
        except e:
            print("GPU clear restir vol failed: " + String(e))


def gpu_adaptive_update(handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin], spp: Int) raises:
    """After `spp` samples: stop the pixels that converged, keeping their neighbours' neighbours sampling (Cycles)."""
    comptime if has_accelerator():
        var handle = handlePtr
        comptime block_size = 256
        var n = handle[].n_pixels
        var grid_dim = ceildiv(n, block_size)
        var active = handle[].px_active_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
        var tmp = handle[].px_active_tmp_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
        handle[].ctx.enqueue_function[adaptive_converge_gpu](
            handle[].film_buf.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            handle[].aux_film_buf.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            active, Int64(n), Int32(spp), handle[].adaptive_threshold,
            grid_dim=grid_dim, block_dim=block_size)
        var w = Int64(handle[].film.width)
        var h = Int64(handle[].film.height)
        handle[].ctx.enqueue_function[adaptive_dilate_gpu](active, tmp, w, h, Int32(0), grid_dim=grid_dim, block_dim=block_size)
        handle[].ctx.enqueue_function[adaptive_dilate_gpu](tmp, active, w, h, Int32(1), grid_dim=grid_dim, block_dim=block_size)
        handle[].ctx.synchronize()
