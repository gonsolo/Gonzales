from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.utils import StaticTuple
from gonzales.scene.accel.bvh import BVH2Node, BVH4, SceneView, build_bvh2
from max.algorithm import parallelize
from gonzales.scene.shapes.curves import CURVE_DEFER_K, Curve, CurveBvh, CurveSeg, curve_piece_endpoints
from gonzales.scene.accel.curve_bvh import CurveBvhDev
from gonzales.core.geometry import Point3f, _is_real_ptr, Resolution
from gonzales.transport.guide import GuideGrid, null_guide
from gonzales.transport.glossy_sms import gsms_queue_bytes
from gonzales.scene.appearance.light_tree import light_tree_words
from gonzales.scene.appearance.lights import AreaLight, DistantLight, InfiniteLight, PointLight, LightSampler, env_build_cdf, env_downsample
from gonzales.scene.appearance.materials import MatKind, Material, MeasuredBRDF
from gonzales.scene.appearance.footprint import CameraFootprint
from gonzales.scene.appearance.media import Grid, MediumInterface, Medium, NvdbGrid
from gonzales.scene.shapes.primitives import Instance, Intersection, PrimId, Sphere, TriangleMesh, mesh_points_floats, mesh_pos, mesh_vi
from gonzales.core.sampling import FILTER_LUT_N, fill_filter_lut, ThinLens
from gonzales.transport.render_state import FilterParams, PathState, ShadowTask, SHADOW_SLOTS
from gonzales.scene.appearance.materials import GpuTexture, NormalSlopeMap
from gonzales.core.env import env_str, env_on, env_int, DebugSwitches
from std.os.path import exists, getsize
from gonzales.core.spectrum import SpectralHandle
from gonzales.scene.accel.rtcore import rtcore_device_free, rtcore_host_register, rtcore_device_total
from gonzales.scene.accel.xert import xert_alignment, xert_heat_path, xert_instance_bytes
from gonzales.scene.description.pbrt_parser import ParsedScene_Mojo
from gonzales.scene.appearance.host_textures import decode_host_textures, set_tex_maps
from gonzales.scene.shapes.displacement import DisplacedMesh, DisplacedTri, Rmip
from gonzales.scene.shapes.patches import BezierPatch
from gonzales.scene.shapes.displaced_patches import SubdivSurface
from gonzales.scene.description.disp_build import upload_subdiv
from gonzales.scene.appearance.ptex_cache import PtexCache, PTEX_QUEUE_CAP
from gonzales.scene.appearance.tile_cache import TileCache, TILE_REQ_MAX, TILE_STAGE_CHUNK, PTEX_SLOT_BYTES, TILE_REQ_COUNT, TILE_REQS
from gonzales.transport.restir_di import DIReservoir
from gonzales.integrators.pt.restir_vol import VolReservoir
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from gonzales.scene.accel.dev_buf import dev_buf, dev_requested
from std.ffi import external_call
from std.math import ceildiv
from std.memory import bitcast, unsafe_memcpy
from std.builtin.sort import sort
from std.memory.alloc import unsafe_alloc
from std.sys import has_accelerator, get_defined_int
from std.sys.info import size_of
from gonzales.scene.shapes.primitives import PrimKind
from gonzales.scene.shapes.motion import MotionTable, InstanceMotion


# Concurrent samples a pixel; build with -D WAVEFRONT_BATCH=2 where the per-pixel buffers must shrink (the whole island).
comptime WAVEFRONT_BATCH: Int = get_defined_int["WAVEFRONT_BATCH", 8]()

@always_inline
def typed_ptr[T: AnyType](mut buf: DeviceBuffer[DType.uint8]) -> Pointer[T, MutUntrackedOrigin]:
    """Reinterpret a type-erased byte DeviceBuffer's pointer as Pointer[T]
    with an origin that can escape the caller (unsafe_ptr() alone ties the
    origin to the buffer's local scope; MutUntrackedOrigin is required for
    GpuSceneHandle's buffer accessor methods, whose return values are used
    well past that scope). Collapses the buf.unsafe_ptr().unsafe_bitcast[T]()
    .unsafe_origin_cast[MutUntrackedOrigin]() chain repeated at every
    GpuSceneHandle sub-struct's accessor into one call."""
    return buf.unsafe_ptr().unsafe_bitcast[T]().unsafe_origin_cast[MutUntrackedOrigin]()

@fieldwise_init
struct SpectralBuffers(Movable):
    """Device-side twin of the host SpectralHandle -- see spectrum.mojo's
    long comment on the confirmed by-value SpectralHandle miscompilation for
    why these stay separate DeviceBuffer/Int fields (not a SpectralHandle)
    on GpuSceneHandle itself; this struct only bundles them for the ONE
    place they're all constructed/read together, GpuSceneHandle, which is
    always accessed by pointer -- never passed by value."""
    var coeffs_buf: DeviceBuffer[DType.uint8]
    var cie_x_buf:  DeviceBuffer[DType.uint8]
    var cie_y_buf:  DeviceBuffer[DType.uint8]
    var cie_z_buf:  DeviceBuffer[DType.uint8]
    var d65_buf:    DeviceBuffer[DType.uint8]
    var res: Int

    @always_inline
    def unsafe_ptrs(mut self) -> Tuple[
        Pointer[Float32, MutUntrackedOrigin], Int,
        Pointer[Float32, MutUntrackedOrigin],
        Pointer[Float32, MutUntrackedOrigin],
        Pointer[Float32, MutUntrackedOrigin],
        Pointer[Float32, MutUntrackedOrigin],
    ]:
        """(coeffs, res, cie_x, cie_y, cie_z, d65) -- the individual-pointer
        shape rgb_illuminant_to_spectral_sample/spectral_sample_to_rgb/etc.
        need (never a SpectralHandle by value, see spectrum.mojo's
        miscompilation comment), collapsing the usual 6-line unpack at each
        call site to one line."""
        return (
            typed_ptr[Float32](self.coeffs_buf), self.res,
            typed_ptr[Float32](self.cie_x_buf),
            typed_ptr[Float32](self.cie_y_buf),
            typed_ptr[Float32](self.cie_z_buf),
            typed_ptr[Float32](self.d65_buf),
        )

    @staticmethod
    def upload(
        ctx: DeviceContext,
        spectral_coeffs: Pointer[Float32, MutUntrackedOrigin], spectral_res: Int,
        spectral_cie_x: Pointer[Float32, MutUntrackedOrigin],
        spectral_cie_y: Pointer[Float32, MutUntrackedOrigin],
        spectral_cie_z: Pointer[Float32, MutUntrackedOrigin],
        spectral_d65: Pointer[Float32, MutUntrackedOrigin],
    ) raises -> Self:
        # Upload the spectral (Jakob-Hanika) coefficient table + CIE
        # X/Y/Z/D65 tables, if a real one was loaded (spectral.res > 0)
        # — Stage 2c-1, see project_spectral_rendering memory. Dummy
        # 1-element buffers otherwise (BDPT/SPPM GPU dispatch don't wire
        # spectral yet — Stage 3/4 — same "at least 1 elem" convention
        # already used above for zero-size scene data).
        comptime CIE_N = 95
        var spec_coeffs_count = (3 * spectral_res * spectral_res * spectral_res * 3) if spectral_res > 0 else 0
        var spec_cie_count = CIE_N if spectral_res > 0 else 0
        var spec_coeffs_gpu_buf = _gpu_upload_array[Float32](ctx, spectral_coeffs, spec_coeffs_count)
        var spec_cie_x_gpu_buf = _gpu_upload_array[Float32](ctx, spectral_cie_x, spec_cie_count)
        var spec_cie_y_gpu_buf = _gpu_upload_array[Float32](ctx, spectral_cie_y, spec_cie_count)
        var spec_cie_z_gpu_buf = _gpu_upload_array[Float32](ctx, spectral_cie_z, spec_cie_count)
        var spec_d65_gpu_buf   = _gpu_upload_array[Float32](ctx, spectral_d65, spec_cie_count)
        return Self(coeffs_buf=spec_coeffs_gpu_buf^, cie_x_buf=spec_cie_x_gpu_buf^, cie_y_buf=spec_cie_y_gpu_buf^,
                    cie_z_buf=spec_cie_z_gpu_buf^, d65_buf=spec_d65_gpu_buf^, res=spectral_res)


def _gpu_prim_count(ref s: ParsedScene_Mojo) -> Int:
    """The PrimIds the device keeps: with the curves apart, only the clusters reach theirs (CurveBvh.refs)."""
    return Int(s.curve_first) if s.curve_first >= Int32(0) else Int(s.prim_count_cpu)

@fieldwise_init
struct BvhBuffers(Movable):
    var nodes_buf: DeviceBuffer[DType.uint8]
    var prim_ids_buf: DeviceBuffer[DType.uint8]

    @always_inline
    def nodes_ptr(mut self) -> Pointer[BVH2Node, MutUntrackedOrigin]:
        return typed_ptr[BVH2Node](self.nodes_buf)

    @always_inline
    def prim_ids_ptr(mut self) -> Pointer[PrimId, MutUntrackedOrigin]:
        return typed_ptr[PrimId](self.prim_ids_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        # Upload BVH nodes and prim IDs (copy only the real bytes; the
        # buffer may be a 1-element placeholder when the scene has no
        # geometry).
        # Pruned on Intel: the hardware traces triangles and curves (procedural leaves), so the device gets an empty BVH.
        var hw_only = env_str["GONZALES_RT_PRUNE"]() == "1" and Int(s.instance_count) > 0 and xert_alignment() > 0
        if hw_only:
            print("GPU: pruned for Intel RT, the software BVH (" + String(Int(s.bvh_node_count_cpu)) + " nodes) stays on the host")
            var empty = unsafe_alloc[UInt8](size_of[BVH2Node]() + size_of[PrimId]())
            for i in range(size_of[BVH2Node]() + size_of[PrimId]()):
                empty[unsafe_offset=i] = UInt8(0)
            var nb = _gpu_upload_array[BVH2Node](ctx, empty.unsafe_bitcast[BVH2Node](), 1)
            var pb = _gpu_upload_array[PrimId](ctx, empty.unsafe_offset(size_of[BVH2Node]()).unsafe_bitcast[PrimId](), 1)
            ctx.synchronize()
            empty.unsafe_free()
            return Self(nodes_buf=nb^, prim_ids_buf=pb^)
        var bvh_buf = _gpu_upload_array[BVH2Node](ctx, s.bvh_nodes_cpu, max(Int(s.bvh_node_count_cpu), 1))   # an empty BVH still has its zero root
        var prim_buf = _gpu_upload_array[PrimId](ctx, s.prim_ids_cpu, _gpu_prim_count(s))
        return Self(nodes_buf=bvh_buf^, prim_ids_buf=prim_buf^)

@fieldwise_init
struct BlasBuffers(Movable):
    """Object instancing (see [[project_object_instancing]]/geometry.mojo's
    Instance docs): one device buffer per BLAS (kept alive here), plus two
    small "array of device pointers" buffers so a kernel's
    blasNodesArr[i]/blasPrimIdsArr[i] resolves to the right BLAS's buffer."""
    var nodes_bufs: List[DeviceBuffer[DType.uint8]]
    var primids_bufs: List[DeviceBuffer[DType.uint8]]
    var nodes_ptrs_buf: DeviceBuffer[DType.uint8]
    var primids_ptrs_buf: DeviceBuffer[DType.uint8]
    var n_blas: Int

    @always_inline
    def nodes_arr(mut self) -> Pointer[Pointer[BVH2Node, MutUntrackedOrigin], MutUntrackedOrigin]:
        return typed_ptr[Pointer[BVH2Node, MutUntrackedOrigin]](self.nodes_ptrs_buf)

    @always_inline
    def primids_arr(mut self) -> Pointer[Pointer[PrimId, MutUntrackedOrigin], MutUntrackedOrigin]:
        return typed_ptr[Pointer[PrimId, MutUntrackedOrigin]](self.primids_ptrs_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        # Upload object-instancing data: one device buffer per BLAS (its
        # nodes + primids), then two small "array of device pointers"
        # buffers so a kernel's blasNodesArr[i]/blasPrimIdsArr[i] resolves
        # to the right BLAS — same two-level indirection as the CPU side
        # (see bvh.mojo's _traverse_instances).
        # One BLAS a template, then the BVH over the instances, then the templates' curve BVHs (pbrt_parser).
        var n_blas_int = Int(s.blas_total)
        var blas_nodes_bufs = List[DeviceBuffer[DType.uint8]]()
        var blas_primids_bufs = List[DeviceBuffer[DType.uint8]]()
        var blas_nodes_ptrs_host = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(n_blas_int, 1))
        var blas_primids_ptrs_host = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(n_blas_int, 1))
        for bi in range(n_blas_int):
            blas_nodes_ptrs_host[unsafe_offset=bi] = _gpu_upload_owned[BVH2Node](
                ctx, blas_nodes_bufs, s.blas_nodes_arr[unsafe_offset=bi], Int(s.blas_node_counts[unsafe_offset=bi])).unsafe_bitcast[UInt8]()
            blas_primids_ptrs_host[unsafe_offset=bi] = _gpu_upload_owned[PrimId](
                ctx, blas_primids_bufs, s.blas_primids_arr[unsafe_offset=bi], Int(s.blas_primid_counts[unsafe_offset=bi])).unsafe_bitcast[UInt8]()

        var blas_nodes_ptrs_buf = _gpu_upload_array[Pointer[UInt8, MutUntrackedOrigin]](
            ctx, blas_nodes_ptrs_host, n_blas_int)
        var blas_primids_ptrs_buf = _gpu_upload_array[Pointer[UInt8, MutUntrackedOrigin]](
            ctx, blas_primids_ptrs_host, n_blas_int)
        ctx.synchronize()   # the host pointer arrays are freed next
        blas_nodes_ptrs_host.unsafe_free(); blas_primids_ptrs_host.unsafe_free()
        return Self(nodes_bufs=blas_nodes_bufs^, primids_bufs=blas_primids_bufs^, nodes_ptrs_buf=blas_nodes_ptrs_buf^,
                    primids_ptrs_buf=blas_primids_ptrs_buf^, n_blas=n_blas_int)

@fieldwise_init
struct WalkBvhBuffers(Movable):
    """One BVH per mesh whose material has a subsurface walk: the walk meets only its own mesh, as Cycles' walk meets
    only its object, and the scene BVH around a furred skin is dense with hair (the lion's walk took 75 s in it)."""
    var nodes_bufs: List[DeviceBuffer[DType.uint8]]
    var prims_bufs: List[DeviceBuffer[DType.uint8]]
    var nodes_ptrs_buf: DeviceBuffer[DType.uint8]
    var prims_ptrs_buf: DeviceBuffer[DType.uint8]
    var of_mesh_buf: DeviceBuffer[DType.uint8]   # Int32 per mesh: its walk BVH, or -1
    var n: Int

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        var n_mesh = max(Int(s.mesh_count), 1)
        var of_mesh = unsafe_alloc[Int32](n_mesh)
        for i in range(n_mesh):
            of_mesh[unsafe_offset=i] = Int32(-1)
        var groups = List[List[PrimId]]()
        for k in range(Int(s.prim_count_cpu)):
            var p = s.prim_ids_cpu[unsafe_offset=k]
            if p.type != PrimKind.triangle or p.instanceIdx >= Int32(0) or s.materials[unsafe_offset=Int(p.materialIndex)].sss_walk == Int8(0):
                continue
            var mi = Int(p.id1)
            if of_mesh[unsafe_offset=mi] < Int32(0):
                of_mesh[unsafe_offset=mi] = Int32(len(groups))
                groups.append(List[PrimId]())
            groups[Int(of_mesh[unsafe_offset=mi])].append(p)
        var nodes_bufs = List[DeviceBuffer[DType.uint8]]()
        var prims_bufs = List[DeviceBuffer[DType.uint8]]()
        var nodes_ptrs = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(len(groups), 1))
        var prims_ptrs = unsafe_alloc[Pointer[UInt8, MutUntrackedOrigin]](max(len(groups), 1))
        for gi in range(len(groups)):
            var n = len(groups[gi])
            var bounds = unsafe_alloc[Float32](n * 6)
            for k in range(n):
                var p = groups[gi][k]
                var mesh = s.meshes[unsafe_offset=Int(p.id1)]
                var a = mesh_pos(mesh, mesh_vi(mesh, Int(p.id2)))
                var b = mesh_pos(mesh, mesh_vi(mesh, Int(p.id2) + 1))
                var c = mesh_pos(mesh, mesh_vi(mesh, Int(p.id2) + 2))
                bounds[unsafe_offset=k * 6 + 0] = min(a.x, min(b.x, c.x)); bounds[unsafe_offset=k * 6 + 3] = max(a.x, max(b.x, c.x))
                bounds[unsafe_offset=k * 6 + 1] = min(a.y, min(b.y, c.y)); bounds[unsafe_offset=k * 6 + 4] = max(a.y, max(b.y, c.y))
                bounds[unsafe_offset=k * 6 + 2] = min(a.z, min(b.z, c.z)); bounds[unsafe_offset=k * 6 + 5] = max(a.z, max(b.z, c.z))
            var nodes = unsafe_alloc[BVH2Node](max(2 * n, 1))
            var order = unsafe_alloc[Int32](max(n, 1))
            var n_nodes = build_bvh2(bounds, Int32(n), nodes, order, min_leaf=4)
            var prims = unsafe_alloc[PrimId](max(n, 1))
            for k in range(n):
                prims[unsafe_offset=k] = groups[gi][Int(order[unsafe_offset=k])]
            nodes_ptrs[unsafe_offset=gi] = _gpu_upload_owned[BVH2Node](ctx, nodes_bufs, nodes, max(Int(n_nodes), 1)).unsafe_bitcast[UInt8]()
            prims_ptrs[unsafe_offset=gi] = _gpu_upload_owned[PrimId](ctx, prims_bufs, prims, n).unsafe_bitcast[UInt8]()
            ctx.synchronize()
            bounds.unsafe_free(); nodes.unsafe_free(); order.unsafe_free(); prims.unsafe_free()
        var nodes_ptrs_buf = _gpu_upload_array[Pointer[UInt8, MutUntrackedOrigin]](ctx, nodes_ptrs, len(groups))
        var prims_ptrs_buf = _gpu_upload_array[Pointer[UInt8, MutUntrackedOrigin]](ctx, prims_ptrs, len(groups))
        var of_mesh_buf = _gpu_upload_array[Int32](ctx, of_mesh, n_mesh)
        ctx.synchronize()
        nodes_ptrs.unsafe_free(); prims_ptrs.unsafe_free(); of_mesh.unsafe_free()
        return Self(nodes_bufs=nodes_bufs^, prims_bufs=prims_bufs^, nodes_ptrs_buf=nodes_ptrs_buf^,
                    prims_ptrs_buf=prims_ptrs_buf^, of_mesh_buf=of_mesh_buf^, n=len(groups))

@fieldwise_init
struct MeshBuffers(Movable):
    var meshes_buf: DeviceBuffer[DType.uint8]
    var mesh_count: Int
    # Keep all per-mesh device buffers alive
    var points_bufs: List[DeviceBuffer[DType.uint8]]
    var faceIndices_bufs: List[DeviceBuffer[DType.uint8]]
    var vertexIndices_bufs: List[DeviceBuffer[DType.uint8]]
    var uv_bufs: List[DeviceBuffer[DType.uint8]]
    var nrm_bufs: List[DeviceBuffer[DType.uint8]]
    var alpha_bufs: List[DeviceBuffer[DType.uint8]]   # one per distinct alpha mask
    var host_bufs: List[HostBuffer[DType.uint8]]      # arrays placed in host memory (_gpu_place)
    var has_alpha: Bool   # some mesh is alpha-cut (mask or constant < 1)
    var host_kb: Int      # arrays of at least this many KB went to host memory (0: none)

    # Copies the host-memory arrays of the meshes in keep to the card and points the mesh table at them; returns the bytes.
    def move_to_device(mut self, ctx: DeviceContext, ref s: ParsedScene_Mojo, keep: List[Bool]) raises -> Int:
        var n = self.mesh_count
        var structs = unsafe_alloc[TriangleMesh](max(n, 1))
        ctx.enqueue_copy(structs.unsafe_bitcast[UInt8](), self.meshes_buf)
        ctx.synchronize()
        var moved = 0
        for i in range(n):
            if not keep[i] or Int(s.mesh_n_tris[unsafe_offset=i]) == 0:
                continue
            var c = _mesh_array_counts(s, i)
            ref m = structs[unsafe_offset=i]
            if _on_host(c[0], self.host_kb):
                m.points = _gpu_upload_owned[Float32](ctx, self.points_bufs, m.points, Int(c[0])); moved += 4 * Int(c[0])
            if _on_host(c[1], self.host_kb):
                m.faceIndices = _gpu_upload_owned[Int32](ctx, self.faceIndices_bufs, m.faceIndices, Int(c[1])); moved += 4 * Int(c[1])
            if _on_host(c[2], self.host_kb):
                m.vertexIndices = _gpu_upload_owned[Int32](ctx, self.vertexIndices_bufs, m.vertexIndices, Int(c[2])); moved += 4 * Int(c[2])
            if _on_host(c[3], self.host_kb):
                m.uvs = _gpu_upload_owned[Float32](ctx, self.uv_bufs, m.uvs, Int(c[3])); moved += 4 * Int(c[3])
            if _on_host(c[4], self.host_kb):
                m.normals = _gpu_upload_owned[Float32](ctx, self.nrm_bufs, m.normals, Int(c[4])); moved += 4 * Int(c[4])
            if _on_host(c[5], self.host_kb):
                m.materials = _gpu_upload_owned[Int32](ctx, self.faceIndices_bufs, m.materials, Int(c[5])); moved += 4 * Int(c[5])
        ctx.enqueue_copy(self.meshes_buf, structs.unsafe_bitcast[UInt8]())
        ctx.synchronize()
        structs.unsafe_free()
        return moved

    @always_inline
    def meshes_ptr(mut self) -> Pointer[TriangleMesh, MutUntrackedOrigin]:
        return typed_ptr[TriangleMesh](self.meshes_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo, host_kb: Int = 0) raises -> Self:
        # Upload per-mesh vertex/index/uv data and build device-side mesh structs
        var points_bufs = List[DeviceBuffer[DType.uint8]]()
        var face_bufs = List[DeviceBuffer[DType.uint8]]()
        var vert_bufs = List[DeviceBuffer[DType.uint8]]()
        var uv_bufs   = List[DeviceBuffer[DType.uint8]]()
        var nrm_bufs  = List[DeviceBuffer[DType.uint8]]()
        # Alpha masks are shared between meshes on the host (one per
        # file); upload each once, keyed by its host address.
        var alpha_bufs = List[DeviceBuffer[DType.uint8]]()
        var host_bufs = List[HostBuffer[DType.uint8]]()
        var alpha_host_keys = List[Int]()
        var alpha_dev_ptrs = List[Pointer[UInt8, MutUntrackedOrigin]]()

        var mesh_structs_host = unsafe_alloc[TriangleMesh](max(Int(s.mesh_count), 1))
        # Displacement: height maps shared between meshes on the host, keyed like the alpha masks
        var disp_host_keys = List[Int]()
        var disp_dev = List[Rmip]()
        var disp_temps = List[Pointer[DisplacedMesh, MutUntrackedOrigin]]()
        var subdiv_keys = List[Int]()
        var subdiv_dev = List[Pointer[SubdivSurface, MutUntrackedOrigin]]()
        var disp_temps_sub = List[Pointer[SubdivSurface, MutUntrackedOrigin]]()
        var has_alpha = False
        var keep = _meshes_on_device(s, host_kb)

        for i in range(Int(s.mesh_count)):
            var host_mesh = s.meshes[unsafe_offset=i]
            var kb = 0 if keep[i] else host_kb
            if Int(s.mesh_n_tris[unsafe_offset=i]) == 0:
                # Emptied by the template merge (or just empty): nothing refers to it, so it gets no buffers.
                mesh_structs_host[unsafe_offset=i] = host_mesh
                continue
            if host_mesh.alpha_w > Int32(0) or host_mesh.alpha_const < Float32(1.0):
                has_alpha = True

            # Points (Float32), face and vertex indices (Int32), then UVs (2 floats
            # per vertex) and shading normals (3 per vertex), each a zeroed
            # 4-byte buffer when the mesh has none.
            # points are padded to 4 floats per vertex
            var pts_dptr = _gpu_place[Float32](ctx, points_bufs, host_bufs, host_mesh.points, mesh_points_floats(Int(s.mesh_n_verts[unsafe_offset=i]), host_mesh.quads), kb)
            # A quad soup has no vertex indices and one face id and material a quad (TriangleMesh.quads).
            var is_quads = host_mesh.quads != Int32(0)
            var n_per_face = Int(s.mesh_n_tris[unsafe_offset=i]) // 2 if is_quads else Int(s.mesh_n_tris[unsafe_offset=i])
            var fi_dptr = _gpu_place[Int32](ctx, face_bufs, host_bufs, host_mesh.faceIndices, n_per_face, kb)
            var vi_dptr = _gpu_place[Int32](ctx, vert_bufs, host_bufs, host_mesh.vertexIndices,
                                                   1 if is_quads else Int(s.mesh_n_tris[unsafe_offset=i]) * 3, kb)
            var uv_n = Int(s.mesh_uv_n_verts[unsafe_offset=i])
            # No UVs: no pointer, so mesh_has_uvs holds on the GPU (a dummy buffer was read out of bounds).
            var uv_dptr = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            if uv_n > 0:
                uv_dptr = _gpu_place[Float32](ctx, uv_bufs, host_bufs, host_mesh.uvs, uv_n * 2, kb)
            var nrm_n = Int(s.mesh_nrm_n_verts[unsafe_offset=i])
            var nrm_dptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=1)   # "no normals"
            if nrm_n > 0:
                nrm_dptr = _gpu_place[Float32](ctx, nrm_bufs, host_bufs, host_mesh.normals, nrm_n, kb)   # one encoded word a vertex
            else:
                _ = _gpu_zeros_owned[Float32](ctx, nrm_bufs, 1)

            var alpha_dptr = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
            if host_mesh.alpha_w > Int32(0):
                var key = Int(host_mesh.alpha)
                var found = -1
                for ai in range(len(alpha_host_keys)):
                    if alpha_host_keys[ai] == key:
                        found = ai
                        break
                if found < 0:
                    found = len(alpha_host_keys)
                    alpha_host_keys.append(key)
                    alpha_dev_ptrs.append(_gpu_upload_owned[UInt8](ctx, alpha_bufs, host_mesh.alpha,
                        Int(host_mesh.alpha_w) * Int(host_mesh.alpha_h)))
                alpha_dptr = alpha_dev_ptrs[found]
            mesh_structs_host[unsafe_offset=i] = TriangleMesh(pts_dptr, fi_dptr, vi_dptr, uv_dptr, nrm_dptr,
                alpha_dptr, host_mesh.alpha_w, host_mesh.alpha_h, host_mesh.alpha_const)
            mesh_structs_host[unsafe_offset=i].emit_two_sided = host_mesh.emit_two_sided
            mesh_structs_host[unsafe_offset=i].uv_corners = host_mesh.uv_corners
            mesh_structs_host[unsafe_offset=i].quads = host_mesh.quads
            if _is_real_ptr(host_mesh.materials):
                mesh_structs_host[unsafe_offset=i].materials = _gpu_place[Int32](
                    ctx, face_bufs, host_bufs, host_mesh.materials, n_per_face, kb)
            if _is_real_ptr(host_mesh.disp):
                var dm = host_mesh.disp[unsafe_offset=0]
                var key = Int(dm.rm.h)
                var found = -1
                for di in range(len(disp_host_keys)):
                    if disp_host_keys[di] == key:
                        found = di
                if found < 0:
                    found = len(disp_host_keys)
                    disp_host_keys.append(key)
                    var r = dm.rm
                    r.h = _gpu_upload_owned[Float32](ctx, alpha_bufs, dm.rm.h, Int(r.w) * Int(r.hh))
                    r.tab = _gpu_upload_owned[Float32](ctx, alpha_bufs, dm.rm.tab, 2 * Int(r.rx) * Int(r.ry) * Int(r.lx) * Int(r.ly))
                    disp_dev.append(r)
                var tmp = unsafe_alloc[DisplacedMesh](1)
                tmp[unsafe_offset=0] = DisplacedMesh(
                    _gpu_upload_owned[DisplacedTri](ctx, alpha_bufs, dm.tris, Int(s.mesh_n_tris[unsafe_offset=i])), disp_dev[found])
                disp_temps.append(tmp)
                mesh_structs_host[unsafe_offset=i].disp = _gpu_upload_owned[DisplacedMesh](ctx, alpha_bufs, tmp, 1)
            if _is_real_ptr(host_mesh.patches):
                mesh_structs_host[unsafe_offset=i].patches = _gpu_upload_owned[BezierPatch](
                    ctx, alpha_bufs, host_mesh.patches, Int(s.mesh_n_tris[unsafe_offset=i]))
            if _is_real_ptr(host_mesh.subdiv):   # its arrays once per Ptex, however many meshes share it
                var hs = host_mesh.subdiv[unsafe_offset=0]
                var key = Int(hs.d.chain)
                var found = -1
                for si in range(len(subdiv_keys)):
                    if subdiv_keys[si] == key:
                        found = si
                if found < 0:
                    found = len(subdiv_keys)
                    subdiv_keys.append(key)
                    var tmp = unsafe_alloc[SubdivSurface](1)
                    tmp[unsafe_offset=0] = upload_subdiv(ctx, alpha_bufs, hs)
                    disp_temps_sub.append(tmp)
                    subdiv_dev.append(_gpu_upload_owned[SubdivSurface](ctx, alpha_bufs, tmp, 1))
                mesh_structs_host[unsafe_offset=i].subdiv = subdiv_dev[found]

        # Upload mesh struct array
        var meshes_buf = _gpu_upload_array[TriangleMesh](ctx, mesh_structs_host, Int(s.mesh_count))
        ctx.synchronize()   # mesh_structs_host is freed next
        mesh_structs_host.unsafe_free()
        for t in disp_temps: t.unsafe_free()
        for t in disp_temps_sub: t.unsafe_free()
        return Self(meshes_buf=meshes_buf^, mesh_count=Int(s.mesh_count), points_bufs=points_bufs^,
                    faceIndices_bufs=face_bufs^, vertexIndices_bufs=vert_bufs^, uv_bufs=uv_bufs^,
                    nrm_bufs=nrm_bufs^, alpha_bufs=alpha_bufs^, host_bufs=host_bufs^, has_alpha=has_alpha, host_kb=host_kb)

@fieldwise_init
struct TextureBuffers(Movable):
    var tex_data_bufs: List[DeviceBuffer[DType.uint8]]
    var textures_buf: DeviceBuffer[DType.uint8]  # array of GpuTexture
    var lut_buf: DeviceBuffer[DType.float32]     # uint8 decode tables: linear at 0, sRGB at 256
    var n_textures: Int
    # Ptex demand paging: the device copy of the cache's pool, and each paged file's tex_data_bufs index.
    var ptex_pool_buf: DeviceBuffer[DType.uint8]
    var ptex_cache: PtexCache
    var ptex_bufs: List[Int]
    var ptex_tables_buf: DeviceBuffer[DType.uint64]
    var tiled: Bool               # paged files are tiled (tile_cache.mojo); ptex_cache then holds only the header byte
    var tile_cache: TileCache
    var tile_staging_buf: DeviceBuffer[DType.uint8]
    var free0: Int                # device bytes free, and bytes Gonzales had asked for, when the textures went up
    var acct0: Int

    @always_inline
    def textures_ptr(mut self) -> Pointer[GpuTexture, MutUntrackedOrigin]:
        return typed_ptr[GpuTexture](self.textures_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        # Decode on the host (host_textures.mojo), then upload here in texture
        # order, so the GPU receives exactly the buffers a serial loop would build.
        var n_textures_int = Int(s.tex_count)
        var decoded = decode_host_textures(s.tex_filenames, n_textures_int, s.materials, Int(s.material_count), s.tex_prefetch)
        var dup_of = decoded.dup_of
        var host_tex = decoded.tex
        var tex_data_bufs = List[DeviceBuffer[DType.uint8]]()
        var gpu_textures_host = unsafe_alloc[GpuTexture](max(n_textures_int, 1))
        var lut_buf = ctx.enqueue_create_buffer[DType.float32](768)
        ctx.enqueue_copy(lut_buf, decoded.lut)
        var lut_dev = lut_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        var pool_bytes = Int(external_call["ptex_pool_size", Int64]())
        var tiled = external_call["ptex_tiled_on", Int32]() != Int32(0)
        var free0 = Int(ctx.get_memory_info()[0])
        var acct0 = dev_requested()
        if tiled:
            pool_bytes = TILE_REQS + TILE_REQ_MAX * 8 + 256   # sized when paging starts (gpu_tiles_size_pool)
        var ptex_pool_buf = dev_buf(ctx, max(pool_bytes, 1))
        var pool_dev = ptex_pool_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ptex_cache = PtexCache(0 if tiled else pool_bytes)
        var tile_cache = TileCache(pool_bytes if tiled else 0)
        if tiled:   # the header, and no slot used yet
            var hdr = tile_cache.header()
            var hsub = ptex_pool_buf.create_sub_buffer[DType.uint8](0, len(hdr))
            ctx.enqueue_copy(hsub, hdr.unsafe_ptr())
            if tile_cache.n_slots > 0:
                ctx.enqueue_memset(ptex_pool_buf.create_sub_buffer[DType.uint8](tile_cache.used_off, tile_cache.n_slots), UInt8(0))
            ctx.synchronize()
        var ptex_bufs = List[Int]()

        # The GPU reads an environment light's own pixels, never its texture: no upload unless a material shares it.
        var env_only = List[Bool](length=n_textures_int, fill=False)
        for li in range(Int(s.infinite_count)):
            var t = Int(s.infinite_lights[unsafe_offset=li].tex_idx)
            if t >= 0 and t < n_textures_int:
                env_only[t] = True
        for ti in range(n_textures_int):
            if dup_of[unsafe_offset=ti] != Int32(-1):
                env_only[Int(dup_of[unsafe_offset=ti])] = False

        var tex_bytes = 0
        for ti in range(n_textures_int):
            if dup_of[unsafe_offset=ti] != Int32(-1):
                gpu_textures_host[unsafe_offset=ti] = gpu_textures_host[unsafe_offset=Int(dup_of[unsafe_offset=ti])]
                continue
            var ht = host_tex[unsafe_offset=ti]
            if ht.n_bytes == 0 or env_only[ti]:
                gpu_textures_host[unsafe_offset=ti] = GpuTexture(Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(), pool_dev,
                    Int32(0), Int32(0), Int32(0), Int32(0), Int32(GpuTexture.FORMAT_F32), GpuTexture.UV_IDENTITY)
                continue
            var lut = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            if Int(ht.format) == GpuTexture.FORMAT_U8 or Int(ht.format) == GpuTexture.FORMAT_PTEX:
                lut = lut_dev.unsafe_offset(Int(ht.lut_off))
            var height = ht.height   # a paged Ptex: its index in the cache, which the request queue names
            if Int(ht.format) == GpuTexture.FORMAT_PTEX and ht.height >= Int32(0):
                if tiled:
                    height = Int32(tile_cache.add_file(s.tex_filenames[unsafe_offset=ti], ht.data, Int(ht.width), ht.n_bytes))
                else:
                    height = Int32(ptex_cache.add_file(s.tex_filenames[unsafe_offset=ti], ht.data, Int(ht.width)))
                ptex_bufs.append(len(tex_data_bufs))
            gpu_textures_host[unsafe_offset=ti] = GpuTexture(_gpu_upload_owned[UInt8](ctx, tex_data_bufs, ht.data, ht.n_bytes),
                lut, pool_dev, ht.width, height, ht.n_levels, ht.channels, ht.format, GpuTexture.UV_IDENTITY)
            tex_bytes += ht.n_bytes
        set_tex_maps(gpu_textures_host, s.tex_map, n_textures_int)
        var textures_gpu_buf = _gpu_upload_array[GpuTexture](ctx, gpu_textures_host, n_textures_int)
        # The uploads above are asynchronous; free their host sources once they're done.
        ctx.synchronize()
        var n_unique_tex = 0
        for ti in range(n_textures_int):
            if dup_of[unsafe_offset=ti] == Int32(-1):
                n_unique_tex += 1
        decoded.free_pixels()
        decoded.free_tables()
        gpu_textures_host.unsafe_free()
        print("GPU: " + String(n_textures_int) + " texture(s) uploaded ("
              + String(n_unique_tex) + " unique file(s) loaded, "
              + String(tex_bytes // (1024 * 1024)) + " MB)")
        # Each paged file's face table on the device, for the kernel that writes changed entries.
        var ptex_tables_buf = ctx.enqueue_create_buffer[DType.uint64](max(len(ptex_bufs), 1))
        if len(ptex_bufs) > 0:
            var addrs = List[UInt64](capacity=len(ptex_bufs))
            for k in range(len(ptex_bufs)): addrs.append(UInt64(Int(tex_data_bufs[ptex_bufs[k]].unsafe_ptr())))
            ctx.enqueue_copy(ptex_tables_buf, addrs.unsafe_ptr())
            ctx.synchronize()
        return Self(tex_data_bufs=tex_data_bufs^, textures_buf=textures_gpu_buf^, lut_buf=lut_buf^, n_textures=n_textures_int,
                    ptex_pool_buf=ptex_pool_buf^, ptex_cache=ptex_cache^, ptex_bufs=ptex_bufs^, ptex_tables_buf=ptex_tables_buf^,
                    tiled=tiled, tile_cache=tile_cache^, tile_staging_buf=dev_buf(ctx, 1), free0=free0, acct0=acct0)

@fieldwise_init
struct LightBuffers(Movable):
    var area_lights_buf: DeviceBuffer[DType.uint8]  # n_lights × sizeof(AreaLight)
    var n_area_lights: Int
    var area_light_cdf_bufs: List[DeviceBuffer[DType.uint8]]   # each mesh light's tri_cdf
    var distant_lights_buf: DeviceBuffer[DType.uint8]  # n_distant × sizeof(DistantLight) = 32
    var n_distant_lights: Int
    var point_lights_buf: DeviceBuffer[DType.uint8]    # n_point × sizeof(PointLight)
    var n_point_lights: Int
    var light_sampler_buf: DeviceBuffer[DType.uint8]   # (n_area+1) × sizeof(Float32) CDF
    var n_light_sampler: Int                           # n_area lights (CDF has n+1 entries)
    var light_tree_buf: DeviceBuffer[DType.uint8]      # light_tree.mojo's blob
    var light_pick_buf: DeviceBuffer[DType.uint8]      # (n_all+1) × Float32, _light_pick_cdf
    var n_light_pick: Int
    var infinite_lights_buf: DeviceBuffer[DType.uint8]  # n_infinite × sizeof(InfiniteLight) (grew when the portal fields were added, see lights.mojo)
    var il_pixels_bufs: List[DeviceBuffer[DType.uint8]] # per-light HDR pixel data on GPU
    var il_host_bufs: List[HostBuffer[DType.uint8]]     # or in host memory (_gpu_place)
    var il_cdf_bufs: List[DeviceBuffer[DType.uint8]]    # per-light 2D CDF on GPU
    var il_w2l_bufs: List[DeviceBuffer[DType.uint8]]    # per-light world_to_light matrix on GPU
    var n_infinite_lights: Int

    @always_inline
    def area_lights_ptr(mut self) -> Pointer[AreaLight, MutUntrackedOrigin]:
        return typed_ptr[AreaLight](self.area_lights_buf)

    @always_inline
    def distant_lights_ptr(mut self) -> Pointer[DistantLight, MutUntrackedOrigin]:
        return typed_ptr[DistantLight](self.distant_lights_buf)

    @always_inline
    def point_lights_ptr(mut self) -> Pointer[PointLight, MutUntrackedOrigin]:
        return typed_ptr[PointLight](self.point_lights_buf)

    @always_inline
    def light_sampler_ptr(mut self) -> Pointer[Float32, MutUntrackedOrigin]:
        return typed_ptr[Float32](self.light_sampler_buf)

    def light_pick_ptr(mut self) -> Pointer[Float32, MutUntrackedOrigin]:
        return typed_ptr[Float32](self.light_pick_buf)

    @always_inline
    def infinite_lights_ptr(mut self) -> Pointer[InfiniteLight, MutUntrackedOrigin]:
        return typed_ptr[InfiniteLight](self.infinite_lights_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo, host_kb: Int = 0, env_down: Bool = False) raises -> Self:
        # Upload area lights. tri_cdf is a HOST pointer in the parsed
        # lights, so each mesh light's CDF goes up on its own and the
        # device copy of the struct points at that.
        var al_cdf_bufs = List[DeviceBuffer[DType.uint8]]()
        var al_host = unsafe_alloc[AreaLight](max(Int(s.area_light_count), 1))
        for ali in range(Int(s.area_light_count)):
            var al_i = s.area_lights[unsafe_offset=ali]
            if al_i.kind == Int8(0) and _is_real_ptr(al_i.tri_cdf) and al_i.n_tris > Int32(0):
                al_i.tri_cdf = _gpu_upload_owned[Float32](ctx, al_cdf_bufs, al_i.tri_cdf, Int(al_i.n_tris))
            else:
                al_i.tri_cdf = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling()
            al_host[unsafe_offset=ali] = al_i
        var al_buf = _gpu_upload_array[AreaLight](ctx, al_host, Int(s.area_light_count))
        ctx.synchronize()   # al_host is freed next
        al_host.unsafe_free()
        # Upload distant (directional) lights
        var dl_buf = _gpu_upload_array[DistantLight](ctx, s.distant_lights, Int(s.distant_count))

        # Upload point lights
        var pl_buf = _gpu_upload_array[PointLight](ctx, s.point_lights, Int(s.point_count))

        # Upload light sampler CDF (n+1 Float32 entries), in a buffer of at
        # least 2 entries: pad a host copy, since enqueue_copy copies the whole
        # buffer. (No map_to_host anywhere here: its first use pins a ~1.3 GiB
        # host pool, ~1 s of page faults.)
        var ls_entries = Int(s.light_sampler.n) + 1
        var ls_host = unsafe_alloc[Float32](max(ls_entries, 2))
        ls_host[unsafe_offset=1] = Float32(0)
        unsafe_memcpy(dest=ls_host, src=s.light_sampler.cdf, count=ls_entries)
        var ls_buf = _gpu_upload_array[Float32](ctx, ls_host, max(ls_entries, 2))
        ctx.synchronize()   # ls_host is freed next
        ls_host.unsafe_free()
        var lt_buf = _gpu_upload_array[UInt32](ctx, s.light_sampler.tree, light_tree_words(s.light_sampler.tree))
        ctx.synchronize()
        # The parse-time power pick (pbrt_parser's _light_pick_cdf), >= 2 entries.
        var n_pick = Int(s.light_pick_n)
        var lp_buf = _gpu_upload_array[Float32](ctx, s.light_pick_cdf, max(n_pick + 1, 2))
        ctx.synchronize()

        # Upload infinite/environment lights with GPU-resident pixel/CDF data
        var il_count = Int(s.infinite_count)
        var il_pixels_bufs = List[DeviceBuffer[DType.uint8]]()
        var il_host_bufs = List[HostBuffer[DType.uint8]]()
        var il_cdf_bufs    = List[DeviceBuffer[DType.uint8]]()
        var il_w2l_bufs    = List[DeviceBuffer[DType.uint8]]()
        var il_patched = unsafe_alloc[InfiniteLight](max(il_count, 1))
        for ii in range(il_count):
            var il = s.infinite_lights[unsafe_offset=ii]
            # world_to_light matrix (16 floats), then pixels + CDF when textured.
            il.world_to_light = _gpu_upload_owned[Float32](ctx, il_w2l_bufs, il.world_to_light, 16)
            if il.cdf_w > Int32(0) and _is_real_ptr(il.pixels_ptr):
                var iw = Int(il.cdf_w); var ih = Int(il.cdf_h)
                var src_px = il.pixels_ptr
                var src_cdf = il.cdf_ptr
                if env_down:      # a quarter of the texels: the sampling table is rebuilt from the averaged map
                    src_px = env_downsample(il.pixels_ptr, iw, ih)
                    iw = iw // 2; ih = ih // 2
                    src_cdf = env_build_cdf(src_px, iw, ih)
                    il.cdf_w = Int32(iw); il.cdf_h = Int32(ih)
                # Pixels: iw × ih × 3 floats. CDF: (ih+1) marginal rows + ih×(iw+1) conditional entries.
                # The pixels go up as Float16 (half the memory), scaled into its range; the light's scale takes the factor back.
                var npx = iw * ih * 3
                var top = Float32(0)
                for k in range(npx):
                    top = max(top, src_px[unsafe_offset=k])
                var down = max(top / Float32(60000), Float32(1))
                var half = unsafe_alloc[Float16](npx)
                for k in range(npx):
                    half[unsafe_offset=k] = Float16(src_px[unsafe_offset=k] / down)
                il.scale = il.scale * down
                var half_dev = _gpu_place[Float16](ctx, il_pixels_bufs, il_host_bufs, half, npx, host_kb)
                il.pixels_ptr = half_dev.unsafe_bitcast[Float32]()
                il.pixels_half = Int32(1)
                ctx.synchronize()
                if Int(half_dev) != Int(half):      # uploaded; a host-placed copy stays alive
                    half.unsafe_free()
                il.cdf_ptr = _gpu_upload_owned[Float32](ctx, il_cdf_bufs, src_cdf, (ih + 1) + ih * (iw + 1))
                ctx.synchronize()
                if env_down:
                    src_px.unsafe_free(); src_cdf.unsafe_free()   # dependent reads: too slow over PCIe
            il_patched[unsafe_offset=ii] = il
        var il_buf = _gpu_upload_array[InfiniteLight](ctx, il_patched, il_count)
        ctx.synchronize()   # il_patched is freed next
        il_patched.unsafe_free()
        print("GPU: " + String(il_count) + " infinite light(s) uploaded")
        return Self(area_lights_buf=al_buf^, area_light_cdf_bufs=al_cdf_bufs^, n_area_lights=Int(s.area_light_count),
                    distant_lights_buf=dl_buf^, n_distant_lights=Int(s.distant_count),
                    point_lights_buf=pl_buf^, n_point_lights=Int(s.point_count),
                    light_sampler_buf=ls_buf^, n_light_sampler=Int(s.light_sampler.n), light_tree_buf=lt_buf^,
                    light_pick_buf=lp_buf^, n_light_pick=n_pick,
                    infinite_lights_buf=il_buf^, il_pixels_bufs=il_pixels_bufs^, il_host_bufs=il_host_bufs^, il_cdf_bufs=il_cdf_bufs^,
                    il_w2l_bufs=il_w2l_bufs^, n_infinite_lights=Int(s.infinite_count))

@fieldwise_init
struct CurveBuffers(Movable):
    var curves_buf: DeviceBuffer[DType.uint8]    # n_curves Curves, or CurveSegs when every curve is one piece
    var n_curves: Int
    var segs: Bool
    # Curve-divergence-mitigation scratch (see traverse_bvh2_core_defer_curves).
    # Only meaningfully sized when n_curves > 0; otherwise 1-byte dummies.
    var cand_prim_buf: DeviceBuffer[DType.uint8]      # n_pixels×WAVEFRONT_BATCH×CURVE_DEFER_K × Int32
    var cand_count_buf: DeviceBuffer[DType.uint8]     # n_pixels×WAVEFRONT_BATCH × Int32
    # Each ray's start offset into cand_prim_buf. The CUDA-native path
    # (traverse_bvh2_core_defer_curves) always writes tid*CURVE_DEFER_K-
    # strided candidates, so this is initialized ONCE to that same formula
    # (init_curve_cand_offset_gpu) and never touched again for CUDA-only
    # rendering. The Vulkan RT path OVERWRITES it every bounce with real,
    # uncapped pool offsets from its own count-then-place scheme (see
    # intersect_batch.comp) -- resolve_curve_candidates_gpu always reads
    # through this indirection so one indexing scheme serves both backends.
    var cand_offset_buf: DeviceBuffer[DType.uint8]    # n_pixels×WAVEFRONT_BATCH × Int32
    var compact_path_buf: DeviceBuffer[DType.uint8]   # n_pixels×WAVEFRONT_BATCH × Int32
    var compact_counter_buf: DeviceBuffer[DType.uint8] # 1 × Int32

    @always_inline
    def curves_ptr(mut self) -> Pointer[Curve, MutUntrackedOrigin]:
        """The device curves, as curves.curve_at reads them (CurveSegs: bit 0 set)."""
        var p = typed_ptr[Curve](self.curves_buf)
        return Pointer[Curve, MutUntrackedOrigin](unsafe_from_address=Int(p) + 1) if self.segs else p

    @always_inline
    def cand_prim_ptr(mut self) -> Pointer[Int32, MutUntrackedOrigin]:
        return typed_ptr[Int32](self.cand_prim_buf)

    @always_inline
    def cand_count_ptr(mut self) -> Pointer[Int32, MutUntrackedOrigin]:
        return typed_ptr[Int32](self.cand_count_buf)

    @always_inline
    def cand_offset_ptr(mut self) -> Pointer[Int32, MutUntrackedOrigin]:
        return typed_ptr[Int32](self.cand_offset_buf)

    @always_inline
    def compact_path_ptr(mut self) -> Pointer[Int32, MutUntrackedOrigin]:
        return typed_ptr[Int32](self.compact_path_buf)

    @always_inline
    def compact_counter_ptr(mut self) -> Pointer[Int32, MutUntrackedOrigin]:
        return typed_ptr[Int32](self.compact_counter_buf)

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo, n_pix: Int) raises -> Self:
        # Upload curves (native hair/fur primitives — control points only, no tessellation). One-piece curves, as
        # Blender's hair, go up as their pieces (CurveSeg, 40 bytes instead of 68).
        var n = Int(s.curve_count)
        var one_piece = n > 0
        for i in range(n):
            if s.curves[unsafe_offset=i].n_pieces != Int32(1):
                one_piece = False
                break
        var curve_buf: DeviceBuffer[DType.uint8]
        if one_piece:
            var segs = unsafe_alloc[CurveSeg](n)
            var src = s.curves
            def seg_chunk(k: Int) {imm}:
                for i in range(k * 65536, min(k * 65536 + 65536, n)):
                    var c = src[unsafe_offset=i]
                    var e = curve_piece_endpoints(c, 0)
                    segs[unsafe_offset=i] = CurveSeg(Point3f(e[0][0], e[0][1], e[0][2]), Point3f(e[1][0], e[1][1], e[1][2]),
                                                     c.width0, c.width1, c.materialIndex, c.flat)
            parallelize(seg_chunk, (n + 65535) // 65536)
            curve_buf = _gpu_upload_array[CurveSeg](ctx, segs, n)
            ctx.synchronize()
            segs.unsafe_free()
        else:
            curve_buf = _gpu_upload_array[Curve](ctx, s.curves, n)
        var c = Self(curves_buf=curve_buf^, n_curves=n, segs=one_piece, cand_prim_buf=_gpu_placeholder(ctx),
                     cand_count_buf=_gpu_placeholder(ctx), cand_offset_buf=_gpu_placeholder(ctx),
                     compact_path_buf=_gpu_placeholder(ctx), compact_counter_buf=dev_buf(ctx, 4))
        c.alloc_paths(ctx, n_pix * WAVEFRONT_BATCH)
        return c^

    def alloc_paths(mut self, ctx: DeviceContext, n_curve_paths: Int) raises:
        # Curve-divergence-mitigation scratch. curve_cand_prim/curve_cand_count
        # are indexed by every path's tid unconditionally inside
        # traverse_paths_gpu (curve_cand_count[tid] = 0 runs for every active
        # path regardless of whether the scene has curves — it's the reset
        # before that ray's BVH walk), so they must always be sized for the
        # full n_pix×WAVEFRONT_BATCH path range. Sizing them to a 1-element
        # dummy for non-curve scenes (as a memory-saving measure) was an
        # out-of-bounds GPU write for every tid > 0 on every one of the ~57
        # non-curve scenes in the comparison suite — corrupting whatever
        # else the allocator happened to place nearby, hence the scene-
        # dependent dark/wrong-color regression this fixes.
        # curve_compact_path_buf/curve_compact_counter_buf are only ever
        # touched by compact_curve_paths_gpu/resolve_curve_candidates_gpu,
        # both gated behind `if handle[].curves.n_curves > 0` at the dispatch site,
        # so those two are still safe to leave dummy-sized.
        self.cand_prim_buf   = dev_buf(ctx, n_curve_paths * CURVE_DEFER_K * 4)
        self.cand_count_buf  = dev_buf(ctx, n_curve_paths * 4)
        self.cand_offset_buf = dev_buf(ctx, n_curve_paths * 4)
        ctx.enqueue_function[init_curve_cand_offset_gpu](
            self.cand_offset_buf.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            Int64(n_curve_paths),
            grid_dim=ceildiv(n_curve_paths, 256), block_dim=256,
        )
        var n_curve_compact_paths = n_curve_paths if self.n_curves > 0 else 1
        self.compact_path_buf = dev_buf(ctx, n_curve_compact_paths * 4)

@fieldwise_init
struct MediaBuffers(Movable):
    var mediums_buf: DeviceBuffer[DType.uint8]        # n_mediums × sizeof(Medium)
    var n_mediums: Int
    var has_sss_medium: Bool
    var medium_ifaces_buf: DeviceBuffer[DType.uint8]  # n_medium_ifaces × sizeof(MediumInterface)
    var n_medium_ifaces: Int
    var grids_buf: DeviceBuffer[DType.uint8]          # n_grids × sizeof(Grid); Grid.density points into grid_density_bufs
    var n_grids: Int
    var grid_density_bufs: List[DeviceBuffer[DType.uint8]]  # kept alive; one per grid's density array
    var nvdb_grids_buf: DeviceBuffer[DType.uint8]     # n_nvdb_grids × sizeof(NvdbGrid); NvdbGrid.blob points into nvdb_blob_bufs
    var n_nvdb_grids: Int
    var nvdb_blob_bufs: List[DeviceBuffer[DType.uint8]]  # kept alive; one per grid's decompressed .nvdb blob

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        # Upload participating media (small array; >= 1 elem to avoid zero-size buffer)
        var med_buf = _gpu_upload_array[Medium](ctx, s.mediums, Int(s.medium_count))
        # Read the SSS flag off the host copy while it is still in reach --
        # the round-budget decision this feeds is made on the host, and
        # reading it back off the device later would need a sync.
        var has_sss_med = False
        for mi in range(Int(s.medium_count)):
            if s.mediums[unsafe_offset=mi].is_sss != Int32(0):
                has_sss_med = True
                break

        # Upload medium interfaces
        var miface_buf = _gpu_upload_array[MediumInterface](ctx, s.medium_ifaces, Int(s.medium_iface_count))

        # Upload heterogeneous density grids ("uniformgrid" media). Each
        # grid's (potentially large) density array gets its own device
        # buffer, mirroring the per-mesh points_bufs pattern; the Grid
        # struct array embeds device-resident pointers into those buffers.
        var grid_density_bufs = List[DeviceBuffer[DType.uint8]]()
        var n_grids_int = Int(s.grid_count)
        var grid_structs_host = unsafe_alloc[Grid](max(n_grids_int, 1))
        for gi in range(n_grids_int):
            var host_grid = s.grids[unsafe_offset=gi]
            var n_voxels = Int(host_grid.nx) * Int(host_grid.ny) * Int(host_grid.nz)
            grid_structs_host[unsafe_offset=gi] = Grid(
                _gpu_upload_owned[Float32](ctx, grid_density_bufs, host_grid.density, n_voxels),
                host_grid.nx, host_grid.ny, host_grid.nz,
                host_grid.p0, host_grid.p1,
                host_grid.world_to_medium, host_grid.max_density)
        var grids_buf = _gpu_upload_array[Grid](ctx, grid_structs_host, n_grids_int)
        ctx.synchronize()   # grid_structs_host is freed next
        grid_structs_host.unsafe_free()
        if n_grids_int > 0:
            print("GPU: " + String(n_grids_int) + " heterogeneous density grid(s) uploaded")

        # Upload sparse density grids ("nanovdb" media). Same shape as
        # the dense-grid upload just above: each grid's decompressed
        # blob gets its own device buffer, and the NvdbGrid struct
        # array embeds device-resident pointers into those buffers.
        var nvdb_blob_bufs = List[DeviceBuffer[DType.uint8]]()
        var n_nvdb_grids_int = Int(s.nvdb_grid_count)
        var nvdb_structs_host = unsafe_alloc[NvdbGrid](max(n_nvdb_grids_int, 1))
        for gi in range(n_nvdb_grids_int):
            var host_nvdb = s.nvdb_grids[unsafe_offset=gi]
            nvdb_structs_host[unsafe_offset=gi] = NvdbGrid(
                _gpu_upload_owned[UInt8](ctx, nvdb_blob_bufs, host_nvdb.blob, Int(host_nvdb.blob_size)),
                host_nvdb.blob_size,
                host_nvdb.world_to_medium, host_nvdb.inv_map, host_nvdb.map_vec,
                host_nvdb.index_min, host_nvdb.index_max, host_nvdb.max_density)
        var nvdb_grids_buf = _gpu_upload_array[NvdbGrid](ctx, nvdb_structs_host, n_nvdb_grids_int)
        ctx.synchronize()   # nvdb_structs_host is freed next
        nvdb_structs_host.unsafe_free()
        if n_nvdb_grids_int > 0:
            print("GPU: " + String(n_nvdb_grids_int) + " sparse (nanovdb) density grid(s) uploaded")
        return Self(mediums_buf=med_buf^, n_mediums=Int(s.medium_count), has_sss_medium=has_sss_med,
                    medium_ifaces_buf=miface_buf^, n_medium_ifaces=Int(s.medium_iface_count),
                    grids_buf=grids_buf^, n_grids=n_grids_int, grid_density_bufs=grid_density_bufs^,
                    nvdb_grids_buf=nvdb_grids_buf^, n_nvdb_grids=n_nvdb_grids_int, nvdb_blob_bufs=nvdb_blob_bufs^)


@fieldwise_init
struct MeasuredBuffers(Movable):
    var brdfs_buf: DeviceBuffer[DType.uint8]  # n_brdfs × sizeof(MeasuredBRDF); each entry's 12 pointer fields point into field_bufs
    var n_brdfs: Int
    var field_bufs: List[DeviceBuffer[DType.uint8]]  # kept alive; 12 sub-array buffers per measured material

    @staticmethod
    def upload(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises -> Self:
        # Upload MeasuredBxDF tabulated-BRDF tensors ("measured" material,
        # see project_measured_bxdf memory / lovely-dazzling-meteor plan
        # Stage 3). Each measured material owns 12 flat Float32 arrays
        # (theta_i/phi_i/wavelengths + ndf/sigma/vndf/luminance/spectra
        # data+CDFs); each gets its own device buffer, mirroring the
        # per-mesh points_bufs / per-grid grid_density_bufs pattern. The
        # patched MeasuredBRDF struct array embeds device-resident
        # pointers into those buffers -- loaded from the array *inside*
        # the GPU kernel (a load, not a cross-call by-value pass) and
        # handed only to @always_inline helpers, per the by-value
        # pointer-struct hazard already documented on MeasuredBRDF.
        var measured_field_bufs = List[DeviceBuffer[DType.uint8]]()
        var n_measured_int = Int(s.measured_count)
        var measured_structs_host = unsafe_alloc[MeasuredBRDF](max(n_measured_int, 1))
        for mi in range(n_measured_int):
            var hm = s.measured_brdfs[unsafe_offset=mi]
            var slices2 = Int(hm.n_phi_i) * Int(hm.n_theta_i)
            var slices3 = slices2 * Int(hm.n_wavelengths)
            var vndf_n = slices2 * Int(hm.vndf_xs) * Int(hm.vndf_ys)
            var lum_n = slices2 * Int(hm.lum_xs) * Int(hm.lum_ys)
            var theta_i_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.theta_i, Int(hm.n_theta_i))
            var phi_i_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.phi_i, Int(hm.n_phi_i))
            var wavelengths_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.wavelengths, Int(hm.n_wavelengths))
            var ndf_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.ndf_data, Int(hm.ndf_xs) * Int(hm.ndf_ys))
            var sigma_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.sigma_data, Int(hm.sigma_xs) * Int(hm.sigma_ys))
            var vndf_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.vndf_data, vndf_n)
            var vndf_marg_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.vndf_marg, slices2 * Int(hm.vndf_ys))
            var vndf_cond_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.vndf_cond, vndf_n)
            var lum_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.lum_data, lum_n)
            var lum_marg_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.lum_marg, slices2 * Int(hm.lum_ys))
            var lum_cond_dptr = _gpu_upload_owned[Float32](ctx, measured_field_bufs, hm.lum_cond, lum_n)
            var spectra_dptr = _gpu_upload_owned[Float32](
                ctx, measured_field_bufs, hm.spectra_data, slices3 * Int(hm.spectra_xs) * Int(hm.spectra_ys))

            measured_structs_host[unsafe_offset=mi] = MeasuredBRDF(
                hm.isotropic, hm.n_theta_i, hm.n_phi_i, hm.n_wavelengths,
                theta_i_dptr, phi_i_dptr, wavelengths_dptr,
                ndf_dptr, hm.ndf_xs, hm.ndf_ys,
                sigma_dptr, hm.sigma_xs, hm.sigma_ys,
                vndf_dptr, vndf_marg_dptr, vndf_cond_dptr, hm.vndf_xs, hm.vndf_ys,
                lum_dptr, lum_marg_dptr, lum_cond_dptr, hm.lum_xs, hm.lum_ys,
                hm.stride2_phi, hm.stride2_theta,
                spectra_dptr, hm.spectra_xs, hm.spectra_ys,
                hm.stride3_phi, hm.stride3_theta, hm.stride3_lambda,
            )
        var measured_brdfs_buf = _gpu_upload_array[MeasuredBRDF](ctx, measured_structs_host, n_measured_int)
        ctx.synchronize()   # measured_structs_host is freed next
        measured_structs_host.unsafe_free()
        if n_measured_int > 0:
            print("GPU: " + String(n_measured_int) + " measured BRDF(s) uploaded")
        return Self(brdfs_buf=measured_brdfs_buf^, n_brdfs=n_measured_int, field_bufs=measured_field_bufs^)


# GPU scene handle — holds DeviceContext and device-resident scene buffers.
# Allocated on the heap, returned as an opaque pointer.
@fieldwise_init
struct GpuSceneHandle(Movable):
    var ctx: DeviceContext[]
    var bvh: BvhBuffers
    var blas: BlasBuffers
    var walk_bvh: WalkBvhBuffers
    var instances_buf: DeviceBuffer[DType.uint8]
    var n_instances: Int
    var instances_ext: Int          # device address of instance records kept elsewhere (the RT-core TLAS); 0: instances_buf
    var motion_index_buf: DeviceBuffer[DType.uint8]   # MotionTable.index, .sphere_index and .records
    var motion_sphere_buf: DeviceBuffer[DType.uint8]
    var motion_point_buf: DeviceBuffer[DType.uint8]
    var motion_distant_buf: DeviceBuffer[DType.uint8]
    var motion_buf: DeviceBuffer[DType.uint8]
    var motion_moving_buf: DeviceBuffer[DType.uint8]
    var motion: MotionTable         # its count and TransformTimes; the pointers are the two buffers above
    var meshes: MeshBuffers
    var materials_buf: DeviceBuffer[DType.uint8]
    var material_count: Int
    var has_glass_material: Bool
    var bench: Pointer[Int, MutUntrackedOrigin]      # closest rays, shadow rays, trace ns, mode (1 frame sync, 2 trace timing)
    # one parked glass-chain emitter hit per path (SuppressTask), resolved by resolve_suppress_gpu; 32 bytes when unused
    var suppress_buf: DeviceBuffer[DType.uint8]
    # glossy SMS roots parked by the conductor kernel for resolve_gsms_gpu (glossy_sms.gsms_park); gsms_cap of them
    var gsms_buf: DeviceBuffer[DType.uint8]
    var gsms_cap: Int
    # One bit per MatKind present in the scene's material table. The bounce
    # loop launches one kernel per kind; a kind the scene does not contain
    # would still cost a full-grid launch every round.
    var mat_kind_mask: Int32
    # A null `interface` material can sit in a scene with no medium at all
    # (glass stubbed out as "interface"); its crossings still need rounds.
    var has_interface_material: Bool
    var has_sss_walk: Bool   # a random-walk subsurface base: walk steps in the medium kernel, exits in the diffuse one
    # Set by each render driver for its own spp (footprint.camera_footprint).
    var cam_fp: CameraFootprint
    var textures: TextureBuffers
    var lights: LightBuffers
    var spheres_buf: DeviceBuffer[DType.uint8]   # n_spheres × sizeof(Sphere) = 36
    var n_spheres: Int
    var n_sphere_lights: Int
    var curves: CurveBuffers
    var media: MediaBuffers
    var measured: MeasuredBuffers
    # Persistent render buffers — sized for n_pixels × WAVEFRONT_BATCH (wavefront pass)
    # gpu_render_sample (interactive) only uses the first n_pixels slots.
    var path_buf: DeviceBuffer[DType.uint8]   # n_pixels × WAVEFRONT_BATCH × size_of[PathState]()
    var ptex_redo_buf: DeviceBuffer[DType.uint8]   # Ptex paging: one byte per path_buf slot, 1 = sample withheld
    var ptex_redo_si_buf: DeviceBuffer[DType.uint8]   # Ptex paging: one Int32 per path_buf slot, the sample to render again
    var inter_buf: DeviceBuffer[DType.uint8]  # n_pixels × WAVEFRONT_BATCH × 48
    var film_buf: DeviceBuffer[DType.uint8]          # n_pixels × 3 × Float32 = 12 bytes
    var albedo_film_buf: DeviceBuffer[DType.uint8]   # n_pixels × 3 × Float32 = 12 bytes
    var film_sq_buf: DeviceBuffer[DType.uint8]       # n_pixels × Float32: sum of per-sample luma^2, for the denoiser's variance
    # Adaptive sampling as Cycles: twice the sum of every other sample, and per pixel 1 while it still takes samples.
    var aux_film_buf: DeviceBuffer[DType.uint8]      # n_pixels × 3 Float32
    var px_active_buf: DeviceBuffer[DType.uint8]     # n_pixels × UInt8
    var px_active_tmp_buf: DeviceBuffer[DType.uint8] # n_pixels × UInt8, for the neighbour filter
    var adaptive_threshold: Float32                  # Cycles' threshold times 5; 0 = off
    var adaptive_min: Int                            # samples before the first convergence test
    # Temporal denoiser history (previous frame's output, its depth and camera).
    var hist_color_buf: DeviceBuffer[DType.uint8]    # n_pixels × 12
    var hist_len_buf: DeviceBuffer[DType.uint8]      # n_pixels × 4 — frames of history behind each pixel
    var hist_len_tmp_buf: DeviceBuffer[DType.uint8]  # n_pixels × 4
    var prev_depth_buf: DeviceBuffer[DType.uint8]    # n_pixels × 4
    var prev_c2w_buf: DeviceBuffer[DType.uint8]      # 64
    # À-trous wavelet denoiser buffers (interactive GPU path)
    var atrous_ping_buf: DeviceBuffer[DType.uint8]     # n_pixels × 12 — beauty ping, input to pass 0
    var atrous_pong_buf: DeviceBuffer[DType.uint8]     # n_pixels × 12 — ping-pong working buffer
    var atrous_albedo_buf: DeviceBuffer[DType.uint8]   # n_pixels × 12 — normalized albedo, constant across passes
    var atrous_variance_buf: DeviceBuffer[DType.uint8] # n_pixels × 4  — spatial luminance variance
    var atrous_normals_buf: DeviceBuffer[DType.uint8]  # n_pixels × 12 — unjittered geometric normals
    var atrous_depth_buf: DeviceBuffer[DType.uint8]    # n_pixels × 4  — unjittered first-hit depth
    var atrous_curve_mask_buf: DeviceBuffer[DType.uint8] # n_pixels × 4 — 1.0 if first hit was a curve (hair), else 0.0
    # G-buffer extension (Phase 0.3, docs/A2_restir_migration_plan.md): world
    # position + material ID at the primary hit. Not consumed anywhere yet --
    # normals+depth alone accept too many invalid shift-mapping candidates for
    # future ReSTIR spatial/temporal reuse, which is what these are for.
    var gbuf_worldpos_buf: DeviceBuffer[DType.uint8]     # n_pixels × 12 — world-space hit point; meaningless where depth==1e38 (miss)
    var gbuf_material_id_buf: DeviceBuffer[DType.uint8]  # n_pixels × 4  — Int32 material index of first hit, -1 on miss
    # ReSTIR DI reservoirs (Phase 2, --restir). Double-buffered and
    # ping-ponged per frame: spatial reuse reads NEIGHBOUR pixels, which other
    # threads are concurrently writing, so reads must come from the previous
    # frame's finished buffer. Same rule the CPU path follows, for the same
    # reason -- see pipeline.mojo's restir_buf_a/b.
    var restir_a_buf: DeviceBuffer[DType.uint8]     # n_pixels × sizeof(DIReservoir)
    var restir_b_buf: DeviceBuffer[DType.uint8]     # n_pixels × sizeof(DIReservoir)
    # Phase 7.3 (docs/A2_restir_migration_plan.md, project_restir_migration
    # memory): volume-scatter temporal reuse, TEMPORAL-ONLY (no spatial --
    # gbuf pointers are never wired to VolReservoirIO here, which self-
    # disables vol_temporal_spatial_combine's spatial pass). Same ping-pong
    # rule as restir_a_buf/b above.
    var restir_vol_a_buf: DeviceBuffer[DType.uint8] # n_pixels × sizeof(VolReservoir)
    var restir_vol_b_buf: DeviceBuffer[DType.uint8] # n_pixels × sizeof(VolReservoir)
    # Per-pixel "already combined this frame" guard (one Int8/pixel), reset
    # to 0 every gpu_render_sample call before its bounce-round loop starts
    # -- NOT ping-ponged, NOT persisted across frames, unlike the pair
    # above. See _sample_medium_core's vol_used comment for why this exists.
    var restir_vol_used_buf: DeviceBuffer[DType.uint8] # n_pixels × sizeof(Int8)
    var rt_scratch_buf: DeviceBuffer[DType.uint8]   # --rt-hardware alpha passes: one 32-byte result per ray (n_pixels × WAVEFRONT_BATCH), else 32 bytes
    # --guide: the SD-tree the current training iteration reads and the shard it records into, in device memory
    # (gpu_guide.mojo). The GuideGrids hold device pointers into these buffers; null_guide() when guiding is off.
    var guide_read: GuideGrid
    var guide_write: GuideGrid
    var guide_bufs: List[DeviceBuffer[DType.uint8]]
    var filter_lut_buf: DeviceBuffer[DType.uint8]    # inverse Gaussian filter CDF per axis (sampling.fill_filter_lut); unused for other filters
    var shade_ctx_buf: DeviceBuffer[DType.uint8]    # one ShadeContext shared by all threads of a shade kernel (see gpu_shade.shared_shade_context)
    var shadow_slots: Int                           # ShadowTask slots per path in shadow_buf (SHADOW_SLOTS with --rt-hardware, else 1)
    var shadow_buf: DeviceBuffer[DType.uint8]       # n_pixels × WAVEFRONT_BATCH × sizeof(ShadowTask) = 48 -- must match path_buf/inter_buf sizing (gpu_render_sample only uses the first n_pixels slots; gpu_render_wavefront's _gpu_bounce_kernels call indexes up to n_pixels × WAVEFRONT_BATCH)
    var active_count_buf: DeviceBuffer[DType.uint8] # live count, then one count per MatKind (16 × Int32)
    var active_idx_buf: DeviceBuffer[DType.uint8]   # 4 lists of n_pixels × WAVEFRONT_BATCH Int32: live (even/odd round), RT shadow rays, paths of one material kind
    var n_pixels: Int
    var batch: Int      # concurrent samples a pixel the path buffers hold
    # Camera and sampling data for GPU-side ray generation
    var sobol_buf: DeviceBuffer[DType.uint8]  # 1024 dims × 52 UInt32 = 212992 bytes
    var r2c_buf: DeviceBuffer[DType.uint8]    # raster_to_camera: 16 Float32 = 64 bytes
    var c2w_buf: DeviceBuffer[DType.uint8]    # camera_to_world: 16 Float32 = 64 bytes (updated each frame)
    var filter: FilterParams
    var lens: ThinLens
    var filter_glossy: Float32
    var clamp: SIMD[DType.float32, 2]           # SceneView.clamp
    var cycles: SIMD[DType.int32, 4]            # SceneView.cycles
    var dbg: DebugSwitches                      # SceneView.dbg
    var curve_root: Int32
    var curve_bvh: CurveBvh
    var curve_bvh_bufs: List[DeviceBuffer[DType.uint8]]
    var film: Resolution
    # Staged spectral rendering rollout (Stage 2c-1, see
    # project_spectral_rendering memory) — device-side twin of the host
    # SpectralHandle; spectral_res=0 means no real table was uploaded (dummy
    # 1-element buffers, BDPT/SPPM GPU dispatch, Stage 3/4 not wired yet).
    var spectral: SpectralBuffers

    def has_material(self, kind: MatKind) -> Bool:
        return (self.mat_kind_mask >> Int32(kind.index())) & Int32(1) != Int32(0)

    def scene_descriptor(mut self) -> SceneView:
        """The whole device-resident scene as ONE kernel argument. Kernels
        take this by value instead of ~40 decomposed pointer/count params."""
        var (sc, sres, sx, sy, sz, sd65) = self.spectral.unsafe_ptrs()
        return SceneView(
            bvh2Nodes=self.bvh.nodes_ptr(), primIds=self.bvh.prim_ids_ptr(),
            meshes=self.meshes.meshes_ptr(), meshCount=Int64(self.meshes.mesh_count),
            materials=typed_ptr[Material](self.materials_buf), materialCount=Int64(self.material_count),
            areaLights=self.lights.area_lights_ptr(), areaLightCount=Int64(self.lights.n_area_lights),
            textures=Pointer[Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling(),
            textureCount=Int64(0),
            distantLights=self.lights.distant_lights_ptr(), distantLightCount=Int64(self.lights.n_distant_lights),
            pointLights=self.lights.point_lights_ptr(), pointLightCount=Int64(self.lights.n_point_lights),
            infiniteLights=self.lights.infinite_lights_ptr(), infiniteLightCount=Int64(self.lights.n_infinite_lights),
            spheres=typed_ptr[Sphere](self.spheres_buf), sphereCount=Int64(self.n_spheres),
            curves=self.curves.curves_ptr(), curveCount=Int64(self.curves.n_curves),
            mediums=typed_ptr[Medium](self.media.mediums_buf), mediumCount=Int64(self.media.n_mediums),
            mediumInterfaces=typed_ptr[MediumInterface](self.media.medium_ifaces_buf), mediumIfaceCount=Int64(self.media.n_medium_ifaces),
            grids=typed_ptr[Grid](self.media.grids_buf), gridCount=Int64(self.media.n_grids),
            nvdbGrids=typed_ptr[NvdbGrid](self.media.nvdb_grids_buf), nvdbGridCount=Int64(self.media.n_nvdb_grids),
            lightSampler=LightSampler(cdf=self.lights.light_sampler_ptr(), n=Int32(self.lights.n_light_sampler), tree=typed_ptr[UInt32](self.lights.light_tree_buf)),
            blasNodesArr=self.blas.nodes_arr(), blasPrimIdsArr=self.blas.primids_arr(), blasCount=Int64(self.blas.n_blas),
            instances=Pointer[Instance, MutUntrackedOrigin](unsafe_from_address=self.instances_ext) if self.instances_ext != 0 else typed_ptr[Instance](self.instances_buf), instanceCount=Int64(self.n_instances),
            measuredBrdfs=typed_ptr[MeasuredBRDF](self.measured.brdfs_buf), measuredBrdfCount=Int64(self.measured.n_brdfs),
            spectral=SpectralHandle(sc, sres, sx, sy, sz, sd65),
            gpuTextures=self.textures.textures_ptr(), gpuTextureCount=Int64(self.textures.n_textures),
            normalSlopeMaps=Pointer[NormalSlopeMap, MutUntrackedOrigin].unsafe_dangling(),
            vcmKeepCounts=Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
            vcmKeepInvCell=Float32(0), vcmKeepScale=Float32(1), vcmMaxDepth=Int32(9),
            vcmCamX=Float32(0), vcmCamY=Float32(0), vcmCamZ=Float32(0),
            vcmFootprint=Float32(0), vcmMergeR=Float32(0),
            vcmExitMerge=Int32(0) if env_on["GONZALES_VCM_NO_EXIT"]() else Int32(1),
            camFp=self.cam_fp,
            sphereLightCount=Int64(self.n_sphere_lights),
            lightPickCdf=self.lights.light_pick_ptr(),
            vcmStatIn=Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
            vcmStatOut=Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
            vcmLambda=Float32(0),
            vcmShrink=Float32(1),
            vcmBucketCap=Int32(0),
            hasGlass=Int32(3) if self.has_glass_material else Int32(0),
            lens=self.lens,
            filterGlossy=self.filter_glossy,
            clamp=self.clamp,
            cycles=self.cycles,
            curveRoot=self.curve_root,
            curveBvh=self.curve_bvh,
            walkNodesArr=typed_ptr[Pointer[BVH2Node, MutUntrackedOrigin]](self.walk_bvh.nodes_ptrs_buf),
            walkPrimsArr=typed_ptr[Pointer[PrimId, MutUntrackedOrigin]](self.walk_bvh.prims_ptrs_buf),
            walkBvhOfMesh=typed_ptr[Int32](self.walk_bvh.of_mesh_buf) if self.walk_bvh.n > 0 else Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
            bvh4=BVH4.none(),
            sharedCtx=self.shade_ctx_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            motion=MotionTable(typed_ptr[Int32](self.motion_index_buf), typed_ptr[Int32](self.motion_sphere_buf),
                               typed_ptr[Int32](self.motion_point_buf), typed_ptr[Int32](self.motion_distant_buf),
                               typed_ptr[InstanceMotion](self.motion_buf),
                               typed_ptr[Int32](self.motion_moving_buf), self.motion.n_moving,
                               self.motion.count, self.motion.camera, self.motion.t0, self.motion.t1, Float32(0)) if self.motion.count > 0 else MotionTable.none(),
            dbg=self.dbg,
        )

def gpu_available() -> Bool:
    return has_accelerator()

def _bench_counters() -> Pointer[Int, MutUntrackedOrigin]:
    var b = unsafe_alloc[Int](32)       # 16: shade preamble, 17 + kind: that material's shade kernels
    for i in range(32):
        b[unsafe_offset=i] = 0
    if env_on["GONZALES_BENCH"]():
        b[unsafe_offset=3] = 2 if env_on["GONZALES_BENCH_TRACE"]() else 1
    if env_on["GONZALES_TRAVERSE_COUNT"]():
        b[unsafe_offset=10] = 1
    return b

def _gpu_free_log(tag: String):
    if env_on["GONZALES_GPU_LOG"]():
        print("GPU free after " + tag + ": " + String(Int(rtcore_device_free()) // (1024 * 1024)) + " MB")
        print("GPU requested after " + tag + ": " + String(dev_requested()) + " B")

# Uploads count elements of T from a host array into a fresh device buffer
# (>= 1 elem so a zero-count scene never creates a 0-byte device buffer,
# which crashes on use/free). enqueue_copy copies straight from the host
# pointer; map_to_host would first copy the device buffer to host pages and
# back on exit, which cost San Miguel ~1.2 s of page faults across its
# per-mesh uploads. The copy is asynchronous: `src` must stay valid until the
# next ctx.synchronize().
def _gpu_upload_array[T: AnyType](
    ctx: DeviceContext,
    src: Pointer[T, MutUntrackedOrigin],
    count: Int,
) raises -> DeviceBuffer[DType.uint8]:
    var nbytes = max(count, 1) * size_of[T]()
    if nbytes >= (8 if env_on["GONZALES_GPU_LOG"]() else 128) * 1024 * 1024:
        print("GPU: uploading " + String(nbytes // (1024 * 1024)) + " MB (" + String(count) + " x " + String(size_of[T]()) + " B)")
    var buf = dev_buf(ctx, nbytes)
    if count > 0:
        ctx.enqueue_copy(buf, src.unsafe_bitcast[UInt8]())
    return buf^

# _gpu_upload_array into a buffer that `bufs` keeps alive; returns its device
# pointer typed as T.
def _gpu_upload_owned[T: AnyType](
    ctx: DeviceContext,
    mut bufs: List[DeviceBuffer[DType.uint8]],
    src: Pointer[T, MutUntrackedOrigin],
    count: Int,
) raises -> Pointer[T, MutUntrackedOrigin]:
    var buf = _gpu_upload_array[T](ctx, src, count)
    var dptr = typed_ptr[T](buf)
    bufs.append(buf^)
    return dptr

# Mesh arrays of at least host_kb KB stay in page-locked host memory and are read over PCIe (about +10% frame time), which
# keeps them off a card that is short of memory; smaller ones, and failures, are uploaded as usual.
def _gpu_place[T: AnyType](
    ctx: DeviceContext,
    mut bufs: List[DeviceBuffer[DType.uint8]],
    mut host_bufs: List[HostBuffer[DType.uint8]],
    src: Pointer[T, MutUntrackedOrigin],
    count: Int,
    host_kb: Int,
) raises -> Pointer[T, MutUntrackedOrigin]:
    if host_kb > 0 and count * size_of[T]() >= host_kb * 1024:
        if xert_alignment() == 0 and Int(rtcore_host_register(UInt64(Int(src)), UInt64(count * size_of[T]()))) == 1:
            return src
        # No registering malloc'd memory (Level Zero): a copy in a host allocation, which kernels reach as well.
        var hb = ctx.enqueue_create_host_buffer[DType.uint8](count * size_of[T]())
        ctx.synchronize()
        var dst = Pointer[T, MutUntrackedOrigin](unsafe_from_address=Int(hb.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=count)
        host_bufs.append(hb^)
        return dst
    return _gpu_upload_owned[T](ctx, bufs, src, count)

# The 4-byte words of mesh i's arrays as MeshBuffers.upload places them: points, face indices, vertex indices, uvs,
# normals and per-face materials (0: none).
def _mesh_array_counts(ref s: ParsedScene_Mojo, i: Int) -> SIMD[DType.int64, 8]:
    var quads = s.meshes[unsafe_offset=i].quads
    var n_tris = Int(s.mesh_n_tris[unsafe_offset=i])
    var per_face = n_tris // 2 if quads != Int32(0) else n_tris
    var c = SIMD[DType.int64, 8](0)
    c[0] = Int64(mesh_points_floats(Int(s.mesh_n_verts[unsafe_offset=i]), quads))
    c[1] = Int64(per_face)
    c[2] = Int64(1 if quads != Int32(0) else n_tris * 3)
    c[3] = Int64(Int(s.mesh_uv_n_verts[unsafe_offset=i]) * 2)
    c[4] = Int64(Int(s.mesh_nrm_n_verts[unsafe_offset=i]))
    c[5] = Int64(per_face) if _is_real_ptr(s.meshes[unsafe_offset=i].materials) else Int64(0)
    return c

@always_inline
def _on_host(words: Int64, host_kb: Int) -> Bool:
    return host_kb > 0 and Int(words) * 4 >= host_kb * 1024

# Bytes of mesh i that _gpu_place put in host memory.
def mesh_host_bytes(ref s: ParsedScene_Mojo, i: Int, host_kb: Int) -> Int:
    var c = _mesh_array_counts(s, i)
    var bytes = 0
    for k in range(6):
        if _on_host(c[k], host_kb):
            bytes += 4 * Int(c[k])
    return bytes

def _mesh_bytes(ref s: ParsedScene_Mojo, i: Int) -> Int:
    var quads = s.meshes[unsafe_offset=i].quads
    var per_face = Int(s.mesh_n_tris[unsafe_offset=i]) // 2 if quads != Int32(0) else Int(s.mesh_n_tris[unsafe_offset=i])
    return 4 * (mesh_points_floats(Int(s.mesh_n_verts[unsafe_offset=i]), quads) + per_face * 2
                + (0 if quads != Int32(0) else Int(s.mesh_n_tris[unsafe_offset=i]) * 3)
                + Int(s.mesh_uv_n_verts[unsafe_offset=i]) * 2 + Int(s.mesh_nrm_n_verts[unsafe_offset=i]))

# Intel Xe2: a template of a few instances, over 16 pieces' worth of triangles and without curves, is built as pieces so heat
# placement can keep its visible part on the card (smaller ones fit whole; pieces' boxes overlap and slow traversal): triangle ranges lo ..< hi of each big mesh, median splits of the centres
# of the other meshes. Piece instance j is piece entry_piece[j] of instance record entry_rec[j]; the pieces of template t
# are first[t] ..< first[t + 1].
comptime XERT_PIECE_TRIS = 1 << 20

struct XertPieces(Movable):
    var of_mesh: List[Int]      # the piece of each mesh (a big one's first range), -1: none
    var tmpl: List[Int]
    var mesh: List[Int]         # the big mesh a range piece cuts, -1: a piece of whole meshes
    var lo: List[Int]
    var hi: List[Int]
    var first: List[Int]
    var entry_rec: List[Int32]
    var entry_piece: List[Int]

    def __init__(out self, ref s: ParsedScene_Mojo):
        var nt = Int(s.blas_count)
        self.of_mesh = List[Int](length=max(Int(s.mesh_count), 1), fill=-1)
        self.tmpl = List[Int]()
        self.mesh = List[Int]()
        self.lo = List[Int]()
        self.hi = List[Int]()
        self.first = List[Int](length=nt + 1, fill=0)
        self.entry_rec = List[Int32]()
        self.entry_piece = List[Int]()
        var n_inst = List[Int](length=max(nt, 1), fill=0)
        for k in range(Int(s.instance_count)):
            var b = Int(s.instances[unsafe_offset=k].blasIdx)
            if b >= 0 and b < nt:
                n_inst[b] += 1
        for t in range(nt):
            self.first[t] = len(self.tmpl)
            var m0 = Int(s.template_mesh_start[unsafe_offset=t])
            var m1 = Int(s.template_mesh_end[unsafe_offset=t])
            var tris = 0
            for i in range(m0, m1):
                tris += Int(s.mesh_n_tris[unsafe_offset=i])
            var rec = s.blas_primids_arr[unsafe_offset=t][unsafe_offset=0]
            var curves = Int(s.blas_primid_counts[unsafe_offset=t]) > 0 and rec.type == PrimKind.merged_blas and rec.id2 > Int64(0)
            var disp = False
            for i in range(m0, m1):
                disp = disp or _is_real_ptr(s.meshes[unsafe_offset=i].disp) or _is_real_ptr(s.meshes[unsafe_offset=i].patches) or _is_real_ptr(s.meshes[unsafe_offset=i].subdiv)
            if n_inst[t] == 0 or n_inst[t] > 4 or tris <= 16 * XERT_PIECE_TRIS or curves or disp:   # pieces hold no procedural leaves
                continue
            var rest = 0
            for i in range(m0, m1):
                var n = Int(s.mesh_n_tris[unsafe_offset=i])
                if n <= XERT_PIECE_TRIS:
                    rest += n
                    continue
                var k = ceildiv(n, XERT_PIECE_TRIS)
                self.of_mesh[i] = len(self.tmpl)
                for r in range(k):
                    self._add(t, i, r * n // k, (r + 1) * n // k)
            if rest > 0:
                self._split(s, t, m0, m1)
        self.first[nt] = len(self.tmpl)
        if len(self.tmpl) > 0:
            for k in range(Int(s.instance_count)):
                var b = Int(s.instances[unsafe_offset=k].blasIdx)
                if b >= 0 and b < nt:
                    for p in range(self.first[b], self.first[b + 1]):
                        self.entry_rec.append(Int32(k)); self.entry_piece.append(p)

    def _add(mut self, t: Int, mesh: Int, lo: Int, hi: Int):
        self.tmpl.append(t); self.mesh.append(mesh); self.lo.append(lo); self.hi.append(hi)

    def split(self, t: Int) -> Bool:
        return self.first[t + 1] > self.first[t]

    def _split(mut self, ref s: ParsedScene_Mojo, t: Int, m0: Int, m1: Int):
        var cen = List[Float32](length=3 * (m1 - m0), fill=0)
        var idx = List[Int]()
        for i in range(m0, m1):
            if Int(s.mesh_n_tris[unsafe_offset=i]) > XERT_PIECE_TRIS:
                continue
            var mesh = s.meshes[unsafe_offset=i]
            var lo = SIMD[DType.float32, 4](1e30)
            var hi = SIMD[DType.float32, 4](-1e30)
            for v in range(Int(s.mesh_n_verts[unsafe_offset=i])):
                var q = mesh_pos(mesh, v)
                var w = SIMD[DType.float32, 4](q.x, q.y, q.z, 0)
                lo = min(lo, w); hi = max(hi, w)
            for a in range(3):
                cen[3 * (i - m0) + a] = 0.5 * (lo[a] + hi[a])
            idx.append(i)
        var todo: List[Tuple[Int, Int]] = [(0, len(idx))]
        while len(todo) > 0:
            var r = todo.pop()
            var a = r[0]
            var b = r[1]
            var tris = 0
            var lo = SIMD[DType.float32, 4](1e30)
            var hi = SIMD[DType.float32, 4](-1e30)
            for j in range(a, b):
                tris += Int(s.mesh_n_tris[unsafe_offset=idx[j]])
                var c = 3 * (idx[j] - m0)
                var w = SIMD[DType.float32, 4](cen[c], cen[c + 1], cen[c + 2], 0)
                lo = min(lo, w); hi = max(hi, w)
            if tris <= XERT_PIECE_TRIS or b - a < 2:
                for j in range(a, b):
                    self.of_mesh[idx[j]] = len(self.tmpl)
                self._add(t, -1, 0, 0)
                continue
            var e = hi - lo
            var axis = 0 if e[0] >= e[1] and e[0] >= e[2] else (1 if e[1] >= e[2] else 2)
            var keys = List[UInt64]()
            for j in range(a, b):
                var bits = bitcast[DType.uint32](cen[3 * (idx[j] - m0) + axis])
                bits = ~bits if bits >> 31 != 0 else bits | 0x80000000    # float order as integers
                keys.append((UInt64(bits) << 32) | UInt64(idx[j] - m0))
            sort(Span(keys))
            var m = a
            var acc = 0
            for j in range(a, b):
                idx[j] = m0 + Int(keys[j - a] & 0xFFFFFFFF)
                acc += Int(s.mesh_n_tris[unsafe_offset=idx[j]])
                if acc <= tris // 2:
                    m = j + 1
            m = min(max(m, a + 1), b - 1)
            todo.append((a, m)); todo.append((m, b))

# The Intel BLAS of each mesh: its template, else nt + its place among the ordinary meshes (-1: empty). The ordinary curves,
# if any, have the BLAS after the last ordinary mesh, the template pieces the BLASes after those.
def xert_mesh_blas(ref s: ParsedScene_Mojo, ref pieces: XertPieces, mut of: List[Int]) -> Int:
    var nm = Int(s.mesh_count)
    var nt = Int(s.blas_count)
    of = List[Int](length=max(nm, 1), fill=-1)
    for t in range(nt):
        for i in range(Int(s.template_mesh_start[unsafe_offset=t]), Int(s.template_mesh_end[unsafe_offset=t])):
            of[i] = t
    var n_blas = nt
    for i in range(nm):
        if of[i] < 0:
            of[i] = n_blas
            n_blas += 1
    for j in range(Int(s.prim_count)):
        if s.prim_ids[unsafe_offset=j].type == PrimKind.curve:
            n_blas += 1
            break
    for i in range(nm):
        if pieces.of_mesh[i] >= 0:
            of[i] = n_blas + pieces.of_mesh[i]
    return n_blas + len(pieces.tmpl)

# Hits per Intel BLAS from the per-instance counts in xert_heat_path() (written by a run without that file; the ordinary
# BLASes' identity instances follow the scene's, the template pieces' those), else instance counts. True when profiled.
def xert_heat(ref s: ParsedScene_Mojo, ref pieces: XertPieces, n_blas: Int, mut heat: List[Float64]) raises -> Bool:
    var nt = Int(s.blas_count)
    var ni = Int(s.instance_count)
    var path = xert_heat_path()
    var counts = List[UInt8]()
    if path != "" and exists(path):
        with open(path, "r") as f:
            counts = f.read_bytes()
    var n_base = n_blas - len(pieces.tmpl)
    var n_users = ni + n_base - nt
    var profiled = len(counts) == 4 * (n_users + len(pieces.entry_rec))
    var cp = counts.unsafe_ptr().unsafe_bitcast[UInt32]()
    heat = List[Float64](length=max(n_blas, 1), fill=0)
    for k in range(ni):
        var b = Int(s.instances[unsafe_offset=k].blasIdx)
        if b >= 0 and b < nt:
            heat[b] += Float64(cp[unsafe_offset=k]) if profiled else 1.0
    for b in range(nt, n_base):
        heat[b] += Float64(cp[unsafe_offset=ni + b - nt]) if profiled else 1.0
    for j in range(len(pieces.entry_rec)):
        heat[n_base + pieces.entry_piece[j]] += Float64(cp[unsafe_offset=n_users + j]) if profiled else 1.0
    return profiled

# Greedy fill of budget bytes with the items of most heat per byte, marked in placed; returns the heat they hold.
def heat_fill(heat: List[Float64], bytes: List[Int], budget: Int, mut placed: List[Bool]) -> Float64:
    var n = len(bytes)
    var keys = List[UInt64]()
    for b in range(n):
        var d = Float32(heat[b] / Float64(max(bytes[b], 1)) * 1048576.0)
        keys.append((UInt64(bitcast[DType.uint32](d)) << 32) | UInt64(b))    # positive float bits order as integers
    sort(Span(keys))
    placed = List[Bool](length=max(n, 1), fill=False)
    var used = 0
    var held = 0.0
    for j in range(n - 1, -1, -1):
        var b = Int(keys[j] & 0xFFFFFFFF)
        if used + bytes[b] <= budget:
            placed[b] = True; used += bytes[b]; held += heat[b]
    return held

# GONZALES_MESH_VRAM_MB: of the mesh arrays that host_kb sends to host memory, those of the BLASes with the most hits per
# byte (xert_heat) stay on the card up to that many MiB.
def _meshes_on_device(ref s: ParsedScene_Mojo, host_kb: Int) raises -> List[Bool]:
    var nm = Int(s.mesh_count)
    var keep = List[Bool](length=max(nm, 1), fill=False)
    if host_kb == 0 or not env_on["GONZALES_MESH_VRAM_MB"]():
        return keep^
    var blas_of = List[Int]()
    var pieces = XertPieces(s)
    var n_blas = xert_mesh_blas(s, pieces, blas_of)
    var heat = List[Float64]()
    _ = xert_heat(s, pieces, n_blas, heat)
    var bytes = List[Int](length=max(n_blas, 1), fill=0)
    for i in range(nm):
        if blas_of[i] >= 0:
            bytes[blas_of[i]] += _mesh_bytes(s, i)
    var placed = List[Bool]()
    var held = heat_fill(heat, bytes, atol(env_str["GONZALES_MESH_VRAM_MB"]()) * 1048576, placed)
    var used = 0
    var total = 0.0
    for b in range(n_blas):
        total += heat[b]
        if placed[b]:
            used += bytes[b]
    for i in range(nm):
        keep[i] = blas_of[i] >= 0 and placed[blas_of[i]]
    print("GPU: mesh arrays of", Int(100.0 * held / max(total, 1.0)), "% of the hits on the card,", used // 1048576, "MiB")
    return keep^

# Which arrays stay in host memory, as KB thresholds (0: none): (mesh arrays, environment-light pixels).
# GONZALES_MESH_HOST / GONZALES_ENV_HOST force them. Unset: a pruned scene whose RT structures, mesh arrays and per-pixel buffers
# would not fit the card moves its mesh arrays (about +10% frame time); if it still would not fit, the environment pixels as well
# (+8% for half a GB) -- first the environment map drops to half resolution (a quarter of the texels, no frame cost). The environment's sampling table stays on the card: its dependent reads are far too slow over PCIe.
def _host_plan(ctx: DeviceContext, ref s: ParsedScene_Mojo, n_pixels: Int) raises -> Tuple[Int, Int, Bool]:
    var mesh_env = env_str["GONZALES_MESH_HOST"]()
    var env_env = env_str["GONZALES_ENV_HOST"]()
    var forced_mesh = -1
    var forced_env = -1
    try:
        if mesh_env != "":
            forced_mesh = Int(mesh_env)
        if env_env != "":
            forced_env = Int(env_env)
    except:
        pass
    var mesh_kb = max(forced_mesh, 0)
    var env_kb = max(forced_env, 0)
    var env_down = env_str["GONZALES_ENV_DOWN"]() == "1"
    if (forced_mesh >= 0 and forced_env >= 0) or not env_on["GONZALES_RT_PRUNE"]():
        return (mesh_kb, env_kb, env_down)
    var path = env_str["GONZALES_RT_CACHE"]()
    if path == "" and env_on["GONZALES_SCENE_CACHE"]():
        path = env_str["GONZALES_SCENE_CACHE"]() + ".rt"
    var rt_bytes = 0
    try:
        if path != "":
            rt_bytes = getsize(path)
    except:
        pass
    var intel = xert_alignment() > 0
    if rt_bytes == 0 or intel:    # no cache yet (the cache holds NVIDIA structures): estimate what the build will need
        var tris = 0
        for i in range(Int(s.mesh_count)):
            tris += Int(s.mesh_n_tris[unsafe_offset=i])
        rt_bytes = 41 * tris + xert_instance_bytes() * Int(s.instance_count) if intel else 30 * tris + 90 * Int(s.instance_count)
    var mesh_bytes = 0
    for i in range(Int(s.mesh_count)):
        mesh_bytes += _mesh_bytes(s, i)
    var env_bytes = 0
    for ii in range(Int(s.infinite_count)):
        env_bytes += Int(s.infinite_lights[unsafe_offset=ii].cdf_w) * Int(s.infinite_lights[unsafe_offset=ii].cdf_h) * 6
    var total = Int(ctx.get_memory_info()[1]) if intel else Int(rtcore_device_total())
    if total == 0:
        return (mesh_kb, env_kb, env_down)
    var budget = total * 95 // 100
    var need = rt_bytes + mesh_bytes + n_pixels * 600 + 2900 * 1024 * 1024    # textures, nodes, lights, allocator slack (calibrated on measured peaks)
    if forced_mesh < 0 and need > budget:
        mesh_kb = 1024
        need -= mesh_bytes
        print("GPU: mesh arrays (", mesh_bytes // (1024 * 1024), "MiB) stay in host memory (the scene needs about", (need + mesh_bytes) // (1024 * 1024), "MB of", total // (1024 * 1024), "MB)")
    if forced_env < 0 and need > budget and env_bytes > 0 and not env_on["GONZALES_ENV_DOWN"]():
        env_down = True
        need -= env_bytes * 5 // 4       # pixels 6 B and table 4 B a texel, three quarters gone
        print("GPU: environment map at half resolution (still about", need // (1024 * 1024), "MB)")
    if forced_env < 0 and need > budget and env_bytes > 0:
        env_kb = 1024
        print("GPU: environment pixels stay in host memory as well (still about", need // (1024 * 1024), "MB)")
    return (mesh_kb, env_kb, env_down)

# A zero-filled device buffer of `count` elements of T that `bufs` keeps alive;
# returns its device pointer typed as T.
def _gpu_zeros_owned[T: AnyType](
    ctx: DeviceContext,
    mut bufs: List[DeviceBuffer[DType.uint8]],
    count: Int,
) raises -> Pointer[T, MutUntrackedOrigin]:
    var buf = dev_buf(ctx, max(count, 1) * size_of[T]())
    ctx.enqueue_memset(buf, UInt8(0))
    var dptr = typed_ptr[T](buf)
    bufs.append(buf^)
    return dptr

def _report_gpu_memory(ctx: DeviceContext, ref s: ParsedScene_Mojo) raises:
    # Check GPU memory
    var mem_info = ctx.get_memory_info()
    var free_bytes = mem_info[0]

    # Guard against zero-size device buffers (scene with no geometry):
    # a 0-byte enqueue_create_buffer yields a misaligned/invalid device
    # pointer that crashes on use and on free. Allocate at least 1 elem.
    var bvh_bytes = max(Int(s.bvh_node_count_cpu), 1) * size_of[BVH2Node]()
    var prim_bytes = max(_gpu_prim_count(s), 1) * size_of[PrimId]()
    var mesh_struct_bytes = max(Int(s.mesh_count), 1) * size_of[TriangleMesh]()

    # Estimate total mesh data
    var mesh_data_bytes = 0
    for i in range(Int(s.mesh_count)):
        mesh_data_bytes += Int(s.mesh_n_verts[unsafe_offset=i]) * 4 * 4       # Float32
        mesh_data_bytes += Int(s.mesh_n_tris[unsafe_offset=i]) * 8  # Int64
        mesh_data_bytes += Int(s.mesh_n_tris[unsafe_offset=i]) * 3 * 8 # Int64

    var total_scene_bytes = bvh_bytes + prim_bytes + mesh_struct_bytes + mesh_data_bytes
    var free_mb = free_bytes // (1024 * 1024)
    var scene_mb = total_scene_bytes // (1024 * 1024)

    print("GPU: " + String(ctx.device().get_name()) + " — " + String(free_mb) + " MB free")

    if total_scene_bytes > Int(free_bytes):
        print("WARNING: Scene (" + String(scene_mb) + " MB) may exceed available GPU memory (" + String(free_mb) + " MB)!")


def gpu_upload_scene(
    psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin],
    sobol_matrices: Pointer[UInt32, MutUntrackedOrigin],
    n_pixels: Int,
    # Decomposed rather than one by-value SpectralHandle: passing it by value
    # here once read spectral_res back as 0 and coeffs as a garbage address.
    # Never reproduced since (modular#6759 was closed unreproducible), but the
    # decomposed form costs nothing.
    spectral_coeffs: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    spectral_res: Int = 0,
    spectral_cie_x: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    spectral_cie_y: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    spectral_cie_z: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    spectral_d65: Pointer[Float32, MutUntrackedOrigin] = Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
    ctx_in: Optional[DeviceContext[]] = None,   # a context created ahead of the scene parse
    restir_di: Bool = True,    # False: no per-pixel ReSTIR reservoirs (a pixel's worth is kept so the buffers exist)
    restir_vol: Bool = True,
    instances_external: Bool = False,   # the instances will be the RT-core TLAS records (see pipeline._share_instances)
    verbose: Bool = True,
    batch: Int = WAVEFRONT_BATCH,
) -> Pointer[GpuSceneHandle, MutUntrackedOrigin]:
    comptime if has_accelerator():
        try:
            var ctx = ctx_in.value().copy() if ctx_in else DeviceContext()
            ref s = psc[]
            if verbose:
                _report_gpu_memory(ctx, s)
            var bvh = BvhBuffers.upload(ctx, s)
            var blas = BlasBuffers.upload(ctx, s)
            var walk_bvh = WalkBvhBuffers.upload(ctx, s)
            ctx.synchronize()
            _gpu_free_log("bvh+blas")
            # Intel: more than 1 GiB of instance records (the unculled island: 2.4 GB) stays in host memory, read once a hit.
            var n_inst = Int(s.instance_count)
            var inst_host = not instances_external and xert_alignment() > 0 and n_inst * size_of[Instance]() > 1 << 30
            var instances_gpu_buf = _gpu_upload_array[Instance](ctx, s.instances, 1 if instances_external or inst_host else n_inst)
            var motion = s.motion_table()
            if motion.count > 0 and (instances_external or inst_host):
                print("Warning: motion blur needs the instance records on the GPU; moving instances stay at their start.")
                motion = MotionTable.none()
            var motion_index_buf = _gpu_upload_array[Int32](ctx, s.instance_motion, n_inst if motion.count > 0 else 0)
            var motion_sphere_buf = _gpu_upload_array[Int32](ctx, s.sphere_motion, Int(s.sphere_count) if motion.count > 0 else 0)
            var motion_point_buf = _gpu_upload_array[Int32](ctx, s.point_motion, Int(s.point_count) if motion.count > 0 else 0)
            var motion_distant_buf = _gpu_upload_array[Int32](ctx, s.distant_motion, Int(s.distant_count) if motion.count > 0 else 0)
            var motion_buf = _gpu_upload_array[InstanceMotion](ctx, s.motions, Int(motion.count))
            var motion_moving_buf = _gpu_upload_array[Int32](ctx, s.moving_instances, Int(motion.n_moving))
            var host_plan = _host_plan(ctx, s, n_pixels)
            var meshes = MeshBuffers.upload(ctx, s, host_plan[0])
            var instances_ext = 0
            if inst_host:
                var hb = ctx.enqueue_create_host_buffer[DType.uint8](n_inst * size_of[Instance]())
                ctx.synchronize()
                instances_ext = Int(hb.unsafe_ptr())
                unsafe_memcpy(dest=Pointer[Instance, MutUntrackedOrigin](unsafe_from_address=instances_ext), src=s.instances, count=n_inst)
                meshes.host_bufs.append(hb^)
                print("GPU: instance records in host memory,", n_inst * size_of[Instance]() // 1048576, "MiB")
            ctx.synchronize()
            _gpu_free_log("meshes")
            # >= 1 elem to avoid a zero-size buffer
            var mat_buf = _gpu_upload_array[Material](ctx, s.materials, Int(s.material_count))
            var has_iface_mat = False
            var has_glass_mat = False
            var kind_mask = Int32(0)
            var has_walk = False
            for mi in range(Int(s.material_count)):
                kind_mask |= Int32(1) << Int32(s.materials[unsafe_offset=mi].type.index())
                if s.materials[unsafe_offset=mi].sss_walk != Int8(0):
                    has_walk = True
                    kind_mask |= Int32(1) << Int32(MatKind.diffuse.index())
                if s.materials[unsafe_offset=mi].type == MatKind.interface:
                    has_iface_mat = True
                if s.materials[unsafe_offset=mi].is_specular_glass() and not env_on["GONZALES_NO_MNEE"]():
                    has_glass_mat = True
            var lights = LightBuffers.upload(ctx, s, host_plan[1], host_plan[2])
            ctx.synchronize()
            _gpu_free_log("lights")
            # analytical sphere primitives + sphere area lights
            var sphere_buf = _gpu_upload_array[Sphere](ctx, s.spheres, Int(s.sphere_count))
            var n_sphere_lights = 0
            for si in range(Int(s.sphere_count)):
                if s.spheres[unsafe_offset=si].isAreaLight != Int8(0):
                    n_sphere_lights += 1
            var media = MediaBuffers.upload(ctx, s)
            var measured = MeasuredBuffers.upload(ctx, s)
            ctx.synchronize()
            _gpu_free_log("media")

            # --rt-hardware defers up to SHADOW_SLOTS shadow rays per path; everything else needs one slot per path.
            # The software BVH defers too (gpu.mojo sw_shadow) when every NEE candidate of a bounce has a slot and there is no medium.
            var nee_candidates = (1 if s.area_light_count > 0 else 0) + Int(s.distant_count) + Int(s.point_count) + Int(s.sphere_count) + Int(s.infinite_count)
            var sw_defer = Int(s.medium_count) == 0 and nee_candidates <= SHADOW_SLOTS and not env_on["GONZALES_NO_SW_SHADOW"]()
            var r_shadow_slots = SHADOW_SLOTS if env_on["GONZALES_RTCORE"]() or sw_defer else 1
            var r_prev_c2w_buf = dev_buf(ctx, 64)
            ctx.enqueue_memset(r_prev_c2w_buf, UInt8(0))
            var r_shade_ctx_buf = dev_buf(ctx, 1024)
            var clamp_indirect = Float32(0)
            var clamp_env = env_str["GONZALES_CLAMP_INDIRECT"]("")
            if clamp_env.byte_length() > 0:
                try:
                    clamp_indirect = Float32(atof(clamp_env)) * Float32(3)   # as session_set_clamp: Cycles limits the channel sum
                except:
                    print("Warning: GONZALES_CLAMP_INDIRECT is no number:", clamp_env)
            ctx.enqueue_memset(r_shade_ctx_buf, UInt8(0))     # no Intel scene until the driver writes its context
            var r_filter_lut_buf = dev_buf(ctx, 2 * FILTER_LUT_N * 4)
            if s.filter.type == Int32(0):
                var lut_host = unsafe_alloc[Float32](2 * FILTER_LUT_N)
                fill_filter_lut(lut_host, s.filter.sigma, s.filter.support_x, s.filter.support_y)
                ctx.enqueue_copy(r_filter_lut_buf, lut_host.unsafe_bitcast[UInt8]())
                ctx.synchronize()
                lut_host.unsafe_free()
            var r_active_count_buf = dev_buf(ctx, 128)
            var curves = CurveBuffers.upload(ctx, s, 1)
            var textures = TextureBuffers.upload(ctx, s)
            ctx.synchronize()
            _gpu_free_log("textures")

            # Upload Sobol matrices: first 1024 dimensions × 52 UInt32 = 212992 bytes
            comptime N_SOBOL_GPU_DIMS = 1024
            comptime N_SOBOL_GPU_WORDS = N_SOBOL_GPU_DIMS * 52
            var sobol_gpu_buf = _gpu_upload_array[UInt32](ctx, sobol_matrices, N_SOBOL_GPU_WORDS)

            # raster_to_camera and camera_to_world (16 floats each)
            var r2c_gpu_buf = _gpu_upload_array[Float32](ctx, s.camera().raster_data(), 16)
            var c2w_gpu_buf = _gpu_upload_array[Float32](ctx, s.camera().pose_data(), 16)
            var spectral = SpectralBuffers.upload(ctx, spectral_coeffs, spectral_res,
                spectral_cie_x, spectral_cie_y, spectral_cie_z, spectral_d65)

            # Every upload is asynchronous: finish them while the caller's host
            # arrays are still alive.
            ctx.synchronize()

            # Allocate handle on heap
            var handle = unsafe_alloc[GpuSceneHandle](1)
            handle.unsafe_write(GpuSceneHandle(
                ctx=ctx.copy(),
                bvh=bvh^,
                blas=blas^,
                walk_bvh=walk_bvh^,
                instances_buf=instances_gpu_buf^,
                n_instances=Int(s.instance_count),
                instances_ext=instances_ext,
                motion_index_buf=motion_index_buf^,
                motion_moving_buf=motion_moving_buf^,
                motion_sphere_buf=motion_sphere_buf^,
                motion_point_buf=motion_point_buf^,
                motion_distant_buf=motion_distant_buf^,
                motion_buf=motion_buf^,
                motion=motion,
                meshes=meshes^,
                materials_buf=mat_buf^,
                material_count=Int(s.material_count),
                has_glass_material=has_glass_mat,
                bench=_bench_counters(),
                dbg=DebugSwitches.from_env(),
                suppress_buf=_gpu_placeholder(ctx),
                gsms_buf=_gpu_placeholder(ctx),
                gsms_cap=0,
                mat_kind_mask=kind_mask,
                has_interface_material=has_iface_mat,
                has_sss_walk=has_walk,
                cam_fp=CameraFootprint.none(),
                textures=textures^,
                lights=lights^,
                spheres_buf=sphere_buf^,
                n_spheres=Int(s.sphere_count),
                n_sphere_lights=n_sphere_lights,
                curves=curves^,
                media=media^,
                measured=measured^,
                path_buf=_gpu_placeholder(ctx),
                ptex_redo_buf=_gpu_placeholder(ctx),
                ptex_redo_si_buf=_gpu_placeholder(ctx),
                inter_buf=_gpu_placeholder(ctx),
                film_buf=_gpu_placeholder(ctx),
                albedo_film_buf=_gpu_placeholder(ctx),
                film_sq_buf=_gpu_placeholder(ctx),
                aux_film_buf=_gpu_placeholder(ctx),
                px_active_buf=_gpu_placeholder(ctx),
                px_active_tmp_buf=_gpu_placeholder(ctx),
                adaptive_threshold=Float32(0),
                adaptive_min=0,
                hist_color_buf=_gpu_placeholder(ctx),
                hist_len_buf=_gpu_placeholder(ctx),
                hist_len_tmp_buf=_gpu_placeholder(ctx),
                prev_depth_buf=_gpu_placeholder(ctx),
                prev_c2w_buf=r_prev_c2w_buf^,
                atrous_ping_buf=_gpu_placeholder(ctx),
                atrous_pong_buf=_gpu_placeholder(ctx),
                atrous_albedo_buf=_gpu_placeholder(ctx),
                atrous_variance_buf=_gpu_placeholder(ctx),
                atrous_normals_buf=_gpu_placeholder(ctx),
                atrous_depth_buf=_gpu_placeholder(ctx),
                atrous_curve_mask_buf=_gpu_placeholder(ctx),
                gbuf_worldpos_buf=_gpu_placeholder(ctx),
                gbuf_material_id_buf=_gpu_placeholder(ctx),
                restir_a_buf=_gpu_placeholder(ctx),
                restir_b_buf=_gpu_placeholder(ctx),
                restir_vol_a_buf=_gpu_placeholder(ctx),
                restir_vol_b_buf=_gpu_placeholder(ctx),
                restir_vol_used_buf=_gpu_placeholder(ctx),
                shadow_buf=_gpu_placeholder(ctx),
                shadow_slots=r_shadow_slots,
                filter_lut_buf=r_filter_lut_buf^,
                shade_ctx_buf=r_shade_ctx_buf^,
                rt_scratch_buf=_gpu_placeholder(ctx),
                guide_read=null_guide(), guide_write=null_guide(), guide_bufs=List[DeviceBuffer[DType.uint8]](),
                active_count_buf=r_active_count_buf^,
                active_idx_buf=_gpu_placeholder(ctx),
                n_pixels=0,
                batch=0,
                sobol_buf=sobol_gpu_buf^,
                r2c_buf=r2c_gpu_buf^,
                c2w_buf=c2w_gpu_buf^,
                filter=FilterParams(s.filter.sigma, s.filter.support_x, s.filter.support_y,
                                    s.filter.norm_x, s.filter.norm_y, s.filter.type),
                lens=s.camera_lens(),
                filter_glossy=Float32(0),
                clamp=SIMD[DType.float32, 2](0, clamp_indirect),
                cycles=SIMD[DType.int32, 4](0),
                curve_root=s.curve_root,
                curve_bvh=CurveBvh.none(),
                curve_bvh_bufs=List[DeviceBuffer[DType.uint8]](),
                film=s.resolution(),
                spectral=spectral^,
            ))

            gpu_alloc_pixel_buffers(handle.unsafe_bitcast[GpuSceneHandle](), n_pixels, restir_di, restir_vol, batch)
            if verbose:
                print("GPU: scene uploaded")
            return handle.unsafe_bitcast[GpuSceneHandle]()
        except e:
            var msg = String(e)
            if "libnvidia" in msg or "nvidia-ml" in msg:
                print("GPU: no supported GPU driver found (requires NVIDIA or AMD)")
            else:
                print("GPU: Failed to upload scene: " + msg)
            return Pointer[GpuSceneHandle, MutUntrackedOrigin].unsafe_dangling()
    else:
        return Pointer[GpuSceneHandle, MutUntrackedOrigin].unsafe_dangling()



def _gpu_placeholder(ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    return dev_buf(ctx, 32)

# The buffers sized by the pixel count, (re)allocated for n_pixels; the film and the denoiser's history start at zero.
def gpu_alloc_pixel_buffers(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], n_pixels: Int,
                            restir_di: Bool = True, restir_vol: Bool = True, batch: Int = WAVEFRONT_BATCH) raises:
    var ctx = handle[].ctx.copy()
    ref h = handle[]
    var n_pix = max(n_pixels, 1)
    var n_paths = n_pix * batch
    h.suppress_buf = dev_buf(ctx, n_paths * 32 if h.has_glass_material else 32)
    ctx.enqueue_memset(h.suppress_buf, UInt8(0))
    h.gsms_cap = min(2 * n_paths, 1 << 17) if h.has_glass_material else 0
    h.gsms_buf = dev_buf(ctx, gsms_queue_bytes(h.gsms_cap))
    h.path_buf = dev_buf(ctx, n_paths * size_of[PathState]())
    h.inter_buf = dev_buf(ctx, n_paths * size_of[Intersection]())
    h.film_buf = dev_buf(ctx, n_pix * 12)
    h.albedo_film_buf = dev_buf(ctx, n_pix * 12)
    h.film_sq_buf = dev_buf(ctx, n_pix * 4)
    h.aux_film_buf = dev_buf(ctx, n_pix * 12)
    h.px_active_buf = dev_buf(ctx, n_pix)
    h.px_active_tmp_buf = dev_buf(ctx, n_pix)
    h.hist_color_buf = dev_buf(ctx, n_pix * 12)
    h.hist_len_buf = dev_buf(ctx, n_pix * 4)
    h.hist_len_tmp_buf = dev_buf(ctx, n_pix * 4)
    h.prev_depth_buf = dev_buf(ctx, n_pix * 4)
    h.atrous_ping_buf = dev_buf(ctx, n_pix * 12)
    h.atrous_pong_buf = dev_buf(ctx, n_pix * 12)
    h.atrous_albedo_buf = dev_buf(ctx, n_pix * 12)
    h.atrous_variance_buf = dev_buf(ctx, n_pix * 4)
    h.atrous_normals_buf = dev_buf(ctx, n_pix * 12)
    h.atrous_depth_buf = dev_buf(ctx, n_pix * 4)
    h.atrous_curve_mask_buf = dev_buf(ctx, n_pix * 4)
    h.gbuf_worldpos_buf = dev_buf(ctx, n_pix * 12)
    h.gbuf_material_id_buf = dev_buf(ctx, n_pix * 4)
    var n_di = n_pix if restir_di else 1
    var n_vol = n_pix if restir_vol else 1
    h.restir_a_buf = dev_buf(ctx, n_di * size_of[DIReservoir]())
    h.restir_b_buf = dev_buf(ctx, n_di * size_of[DIReservoir]())
    h.restir_vol_a_buf = dev_buf(ctx, n_vol * size_of[VolReservoir]())
    h.restir_vol_b_buf = dev_buf(ctx, n_vol * size_of[VolReservoir]())
    h.restir_vol_used_buf = dev_buf(ctx, n_vol * size_of[Int8]())
    h.rt_scratch_buf = dev_buf(ctx, n_paths * 32 if env_on["GONZALES_RTCORE"]() and h.meshes.has_alpha else 32)
    h.shadow_buf = dev_buf(ctx, n_paths * size_of[ShadowTask]() * h.shadow_slots)
    ctx.synchronize()
    _gpu_free_log("per-pixel buffers")
    if env_on["GONZALES_GPU_LOG"]():
        print("GPU per-pixel: n_pix", n_pix, "glass", h.has_glass_material, "alpha", h.meshes.has_alpha, "shadow slots", h.shadow_slots, "restir_di", restir_di, "restir_vol", restir_vol, "path B", size_of[PathState](), "inter B", size_of[Intersection](), "shadow B", size_of[ShadowTask]())
    ctx.enqueue_memset(h.shadow_buf, UInt8(0))      # every slot free (active == 0)
    h.active_idx_buf = dev_buf(ctx, n_paths * 4 * 4)
    _gpu_free_log("path index")
    h.curves.alloc_paths(ctx, n_paths)
    ctx.synchronize()
    _gpu_free_log("curves")
    ctx.enqueue_memset(h.film_buf, UInt8(0))
    ctx.enqueue_memset(h.albedo_film_buf, UInt8(0))
    ctx.enqueue_memset(h.film_sq_buf, UInt8(0))
    ctx.enqueue_memset(h.aux_film_buf, UInt8(0))
    ctx.enqueue_memset(h.px_active_buf, UInt8(1))
    ctx.enqueue_memset(h.hist_color_buf, UInt8(0))
    ctx.enqueue_memset(h.hist_len_buf, UInt8(0))
    ctx.enqueue_memset(h.prev_depth_buf, UInt8(0))
    var ptex = len(h.textures.ptex_bufs) > 0
    h.ptex_redo_buf = dev_buf(ctx, n_paths if ptex else 1)
    h.ptex_redo_si_buf = dev_buf(ctx, n_paths * 4 if ptex else 4)
    ctx.synchronize()
    _gpu_free_log("ptex redo")
    h.n_pixels = n_pix
    h.batch = batch

@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def init_curve_cand_offset_gpu(offset_buf: Pointer[Int32, MutUntrackedOrigin], n_dp: Int64):
    var n = Int(n_dp)
    var tid = Int(block_idx.x * block_dim.x + thread_idx.x)
    if tid >= n:
        return
    offset_buf[unsafe_offset=tid] = Int32(tid * CURVE_DEFER_K)

# ── Ptex demand paging (ptex_cache.mojo) ──
def _ptex_upload_tables(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], scratch: Pointer[UInt8, MutUntrackedOrigin]) raises:
    """Every changed face table to the device, from its slice of `scratch` (_ptex_scratch), with one wait."""
    var at = 0
    for k in range(len(handle[].textures.ptex_bufs)):
        var nb = handle[].textures.ptex_cache.n_faces[k] * 8
        if handle[].textures.ptex_cache.take_table(k, scratch.unsafe_offset(at)):
            var sub = handle[].textures.tex_data_bufs[handle[].textures.ptex_bufs[k]].create_sub_buffer[DType.uint8](0, nb)
            handle[].ctx.enqueue_copy(sub, scratch.unsafe_offset(at))
        at += nb
    handle[].ctx.synchronize()
    handle[].textures.ptex_cache.patches.clear()   # whole tables went up

def _ptex_scratch(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    """Room for all face tables side by side."""
    var total = 8
    for k in range(len(handle[].textures.ptex_bufs)): total += handle[].textures.ptex_cache.n_faces[k] * 8
    return unsafe_alloc[UInt8](total).unsafe_origin_cast[MutUntrackedOrigin]()

def _ptex_feed_all(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], scratch: Pointer[UInt8, MutUntrackedOrigin]) raises:
    """Read every face table back with one wait and hand each to the cache."""
    handle[].ctx.synchronize()
    var at = 0
    for k in range(len(handle[].textures.ptex_bufs)):
        var nb = handle[].textures.ptex_cache.n_faces[k] * 8
        var sub = handle[].textures.tex_data_bufs[handle[].textures.ptex_bufs[k]].create_sub_buffer[DType.uint8](0, nb)
        handle[].ctx.enqueue_copy(scratch.unsafe_offset(at), sub)
        at += nb
    handle[].ctx.synchronize()
    at = 0
    for k in range(len(handle[].textures.ptex_bufs)):
        handle[].textures.ptex_cache.feed(k, scratch.unsafe_offset(at))
        at += handle[].textures.ptex_cache.n_faces[k] * 8

# ── Tiled paging (tile_cache.mojo) ──
@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
def tile_copy_gpu(pool: Pointer[UInt8, MutUntrackedOrigin], staging: Pointer[UInt8, MutUntrackedOrigin],
                  slots: Pointer[UInt32, MutUntrackedOrigin], slots_off: Int64, n_dp: Int64):
    """Tile i of `staging` into its slot, a word a thread."""
    comptime W = PTEX_SLOT_BYTES // 4
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n_dp) * W:
        return
    var t = i // W; var w = i - t * W
    var dst = pool.unsafe_offset(Int(slots_off) + Int(slots[unsafe_offset=t]) * PTEX_SLOT_BYTES).unsafe_bitcast[UInt32]()
    dst[unsafe_offset=w] = staging.unsafe_offset(t * PTEX_SLOT_BYTES).unsafe_bitcast[UInt32]()[unsafe_offset=w]

@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
def tile_patch_gpu(tables: Pointer[UInt64, MutUntrackedOrigin], patches: Pointer[UInt32, MutUntrackedOrigin], n_dp: Int64):
    """Page entries: (file, entry byte offset in its blob, value) triples."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n_dp):
        return
    var blob = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(tables[unsafe_offset=Int(patches[unsafe_offset=3 * i])]))
    blob.unsafe_offset(Int(patches[unsafe_offset=3 * i + 1])).unsafe_bitcast[UInt32]()[unsafe_offset=0] = patches[unsafe_offset=3 * i + 2]

def _tiles_patch(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    """The cache's page entry patches to the device, in chunks: a large copy from plain host memory faulted on the B580."""
    comptime CHUNK = 65536
    ref tc = handle[].textures.tile_cache
    var n = len(tc.patches) // 3
    if n == 0:
        return
    var buf = handle[].ctx.enqueue_create_buffer[DType.uint32](min(n, CHUNK) * 3)
    var at = 0
    while at < n:
        var m = min(n - at, CHUNK)
        handle[].ctx.enqueue_copy(buf.create_sub_buffer[DType.uint32](0, m * 3), tc.patches.unsafe_ptr().unsafe_offset(at * 3))
        handle[].ctx.enqueue_function[tile_patch_gpu](
            handle[].textures.ptex_tables_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
            buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int64(m),
            grid_dim=ceildiv(m, 256), block_dim=256)
        handle[].ctx.synchronize()
        at += m
    tc.patches.clear()

def _tiles_sweep(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Free the slots no lookup used since the last sweep, then start the used bytes over."""
    ref tc = handle[].textures.tile_cache
    if tc.n_slots == 0:
        return 0
    var used = unsafe_alloc[UInt8](tc.n_slots).unsafe_origin_cast[MutUntrackedOrigin]()
    var sub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](tc.used_off, tc.n_slots)
    handle[].ctx.synchronize()
    handle[].ctx.enqueue_copy(used, sub)
    handle[].ctx.synchronize()
    var freed = tc.sweep(used)
    used.unsafe_free()
    handle[].ctx.enqueue_memset(sub, UInt8(0))
    _tiles_patch(handle)
    return freed

@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
def tile_set_pool_gpu(textures: Pointer[GpuTexture, MutUntrackedOrigin], pool: Pointer[UInt8, MutUntrackedOrigin], n_dp: Int64):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < Int(n_dp):
        textures[unsafe_offset=i].pool = pool

def gpu_tiles_size_pool(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    """Size the tile pool from what is left on the device once everything else is up: the free bytes at
    texture upload, less what Gonzales asked for since and a margin for staging; GONZALES_PTEX_POOL_MB caps it."""
    ref tb = handle[].textures
    comptime MARGIN = 2 << 30   # kernel code and launch scratch are not counted; 1 GiB ran out on ALab at 1440p
    var left = tb.free0 - (dev_requested() - tb.acct0) - MARGIN
    var cap = env_int["GONZALES_PTEX_POOL_MB"](-1)
    var pool_bytes = max(left, 64 << 20)
    if cap > 0:
        pool_bytes = min(pool_bytes, cap << 20)
    var buf = dev_buf(handle[].ctx, pool_bytes)
    tb.tile_cache.set_pool(pool_bytes)
    var hdr = tb.tile_cache.header()
    handle[].ctx.enqueue_copy(buf.create_sub_buffer[DType.uint8](0, len(hdr)), hdr.unsafe_ptr())
    if tb.tile_cache.n_slots > 0:
        handle[].ctx.enqueue_memset(buf.create_sub_buffer[DType.uint8](tb.tile_cache.used_off, tb.tile_cache.n_slots), UInt8(0))
    var p = buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    if tb.n_textures > 0:
        handle[].ctx.enqueue_function[tile_set_pool_gpu](tb.textures_ptr(), p, Int64(tb.n_textures),
                                                         grid_dim=ceildiv(tb.n_textures, 256), block_dim=256)
    handle[].ctx.synchronize()
    tb.ptex_pool_buf = buf^
    print("Ptex tiles: pool", pool_bytes >> 20, "MB,", tb.tile_cache.n_slots, "slots (" + String(left >> 20) + " MB left on the device)")

def gpu_tiles_begin(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Read the pages the last samples asked for, sweep if free slots run short, start loading.
    Returns the number of tiles being loaded."""
    ref tc = handle[].textures.tile_cache
    var hdr = unsafe_alloc[UInt32](1).unsafe_origin_cast[MutUntrackedOrigin]()
    var hsub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](TILE_REQ_COUNT, 4)
    handle[].ctx.synchronize()
    handle[].ctx.enqueue_copy(hdr.unsafe_bitcast[UInt8](), hsub)
    handle[].ctx.synchronize()
    var n = min(Int(hdr[unsafe_offset=0]), tc.req_cap)
    hdr[unsafe_offset=0] = UInt32(0)
    handle[].ctx.enqueue_copy(hsub, hdr.unsafe_bitcast[UInt8]())
    handle[].ctx.synchronize()
    hdr.unsafe_free()
    if n == 0 and len(tc.backlog) == 0:
        tc.loading = True   # an empty load, so finish() pairs up
        tc.loads.clear()
        return 0
    var reqs = unsafe_alloc[UInt32](max(n, 1) * 2).unsafe_origin_cast[MutUntrackedOrigin]()
    if n > 0:
        var rsub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](TILE_REQS, n * 8)
        handle[].ctx.enqueue_copy(reqs.unsafe_bitcast[UInt8](), rsub)
        handle[].ctx.synchronize()
    if len(tc.free) < n:
        _ = _tiles_sweep(handle)
    var placed = tc.begin(reqs, n)
    reqs.unsafe_free()
    if env_on["GONZALES_GPU_LOG"]():
        var flag = unsafe_alloc[UInt8](4).unsafe_origin_cast[MutUntrackedOrigin]()
        handle[].ctx.enqueue_copy(flag, handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](0, 4))
        handle[].ctx.synchronize()
        if flag[unsafe_offset=3] != UInt8(0):
            print("tiles begin: CORRUPT page entry seen by a lookup")
        flag.unsafe_free()
        print("tiles begin: rejected", tc.rejected, "backlog", len(tc.backlog), "requests", n, "pages", tc.asked_pages, "placed", placed, "patches", len(tc.patches) // 3, "free", len(tc.free))
    _tiles_patch(handle)   # the pages that found no room
    return placed

def gpu_tiles_finish(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Wait for the load in flight, copy its tiles into their slots and set their page entries."""
    ref tc = handle[].textures.tile_cache
    var n = tc.finish()
    if n > 0:
        var chunk = min(n, TILE_STAGE_CHUNK)
        if len(handle[].textures.tile_staging_buf) < chunk * PTEX_SLOT_BYTES:
            handle[].textures.tile_staging_buf = dev_buf(handle[].ctx, chunk * PTEX_SLOT_BYTES)
        var slots = List[UInt32](capacity=n)
        for i in range(n): slots.append(UInt32(tc.loads[i * 3 + 2]))
        var sbuf = handle[].ctx.enqueue_create_buffer[DType.uint32](chunk)
        comptime W = PTEX_SLOT_BYTES // 4
        var at = 0
        while at < n:   # through a fixed device staging buffer, a chunk at a time
            var m = min(n - at, chunk)
            handle[].ctx.enqueue_copy(handle[].textures.tile_staging_buf.create_sub_buffer[DType.uint8](0, m * PTEX_SLOT_BYTES),
                                      tc.staging.unsafe_offset(at * PTEX_SLOT_BYTES))
            handle[].ctx.enqueue_copy(sbuf.create_sub_buffer[DType.uint32](0, m), slots.unsafe_ptr().unsafe_offset(at))
            handle[].ctx.enqueue_function[tile_copy_gpu](
                handle[].textures.ptex_pool_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                handle[].textures.tile_staging_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
                sbuf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int64(tc.slots_off), Int64(m),
                grid_dim=ceildiv(m * W, 256), block_dim=256)
            handle[].ctx.synchronize()
            at += m
    _tiles_patch(handle)
    return n

def gpu_ptex_loading(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) -> Bool:
    if handle[].textures.tiled:
        return handle[].textures.tile_cache.loading
    return handle[].textures.ptex_cache.loading

def gpu_ptex_ready(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) -> Bool:
    if handle[].textures.tiled:
        return handle[].textures.tile_cache.ready() or len(handle[].textures.tile_cache.loads) == 0
    return handle[].textures.ptex_cache.ready()

def gpu_ptex_denied(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) -> Int:
    if handle[].textures.tiled:
        return handle[].textures.tile_cache.denied
    return handle[].textures.ptex_cache.denied

def gpu_ptex_begin(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Read back what the last samples asked for and start loading it in the background.
    Returns the number of faces being loaded."""
    if handle[].textures.tiled:
        return gpu_tiles_begin(handle)
    var scratch = _ptex_scratch(handle)
    _ptex_feed_all(handle, scratch)
    var n = handle[].textures.ptex_cache.begin()
    # The wanted bytes are reset now, so a face is asked for once per load.
    _ptex_upload_tables(handle, scratch)
    scratch.unsafe_free()
    return n

def gpu_ptex_finish(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], may_evict: Bool = False) raises -> Int:
    """Wait for the load in flight and put it on the device. Returns the number of faces loaded."""
    if handle[].textures.tiled:
        return gpu_tiles_finish(handle)
    var (n, lo, hi) = handle[].textures.ptex_cache.finish(may_evict)
    handle[].ctx.synchronize()
    if hi > lo:
        var psub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](lo, hi - lo)
        handle[].ctx.enqueue_copy(psub, handle[].textures.ptex_cache.pool.unsafe_offset(lo))
        handle[].ctx.synchronize()
    var scratch = _ptex_scratch(handle)
    _ptex_upload_tables(handle, scratch)
    scratch.unsafe_free()
    return n

def gpu_ptex_withhold(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], on: Bool) raises:
    """Switch the withholding of samples that meet a face not loaded yet (texel 0 of the pool)."""
    handle[].textures.ptex_cache.pool[unsafe_offset=0] = UInt8(1) if on else UInt8(0)
    handle[].ctx.synchronize()
    var psub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](0, 3)
    handle[].ctx.enqueue_copy(psub, handle[].textures.ptex_cache.pool)
    handle[].ctx.synchronize()

def gpu_ptex_withheld(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], n_pixels: Int, batch: Int,
                      scratch: Pointer[UInt8, MutUntrackedOrigin], si_start: Int, si_of: Pointer[Int32, MutUntrackedOrigin],
                      mut px_out: List[Int32], mut si_out: List[Int32]) raises:
    """Append the (pixel, sample) pairs the last pass withheld. A slot's sample is si_start + its row,
    or si_of[slot] when si_start < 0 (a pass that rendered withheld samples again)."""
    var n = n_pixels * batch
    handle[].ctx.synchronize()
    var sub = handle[].ptex_redo_buf.create_sub_buffer[DType.uint8](0, n)
    handle[].ctx.enqueue_copy(scratch, sub)
    handle[].ctx.synchronize()
    var words = scratch.unsafe_bitcast[UInt64]()
    for w in range((n + 7) // 8):
        if words[unsafe_offset=w] == UInt64(0):
            continue
        for i in range(w * 8, min(w * 8 + 8, n)):
            if scratch[unsafe_offset=i] != UInt8(0):
                px_out.append(Int32(i % n_pixels))
                si_out.append(Int32(si_start + i // n_pixels) if si_start >= 0 else si_of[unsafe_offset=i])

@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))    # NVIDIA keeps its old register budget; AMD ignores this
def ptex_patch_gpu(tables: Pointer[UInt64, MutUntrackedOrigin], patches: Pointer[UInt32, MutUntrackedOrigin], n_dp: Int64):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n_dp):
        return
    var t = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(tables[unsafe_offset=Int(patches[unsafe_offset=4 * i])]))
    var f = Int(patches[unsafe_offset=4 * i + 1])
    t[unsafe_offset=2 * f] = patches[unsafe_offset=4 * i + 2]
    t[unsafe_offset=2 * f + 1] = patches[unsafe_offset=4 * i + 3]

def _ptex_upload_patches(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    var p = handle[].textures.ptex_cache.take_patches()
    var n = len(p) // 4
    if n == 0:
        return
    var buf = handle[].ctx.enqueue_create_buffer[DType.uint32](n * 4)
    handle[].ctx.enqueue_copy(buf, p.unsafe_ptr())
    handle[].ctx.enqueue_function[ptex_patch_gpu](
        handle[].textures.ptex_tables_buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](),
        buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin](), Int64(n),
        grid_dim=ceildiv(n, 256), block_dim=256)
    handle[].ctx.synchronize()

def _ptex_put_header(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    """The host's pool header bytes 0-7 to the device: the switches, and an empty request queue."""
    var h = handle[].textures.ptex_cache.pool
    for i in range(4, 8): h[unsafe_offset=i] = UInt8(0)
    handle[].ctx.synchronize()
    var psub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](0, 8)
    handle[].ctx.enqueue_copy(psub, h)
    handle[].ctx.synchronize()

def gpu_ptex_stream_start(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    """The viewer's mode: no withholding, lookups that need a finer face queue it (shading._ptex_ask)."""
    handle[].textures.ptex_cache.pool[unsafe_offset=0] = UInt8(0)
    handle[].textures.ptex_cache.pool[unsafe_offset=1] = UInt8(1)
    _ptex_put_header(handle)

def gpu_ptex_poll(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Drain the request queue, start loading it and put the settled entries on the device. Returns the
    number of requests drained; the caller must not have a load in flight."""
    handle[].ctx.synchronize()
    var hdr = unsafe_alloc[UInt32](2).unsafe_origin_cast[MutUntrackedOrigin]()
    var hsub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](0, 8)
    handle[].ctx.enqueue_copy(hdr.unsafe_bitcast[UInt8](), hsub)
    handle[].ctx.synchronize()
    var n = min(Int(hdr[unsafe_offset=1]), PTEX_QUEUE_CAP)
    hdr.unsafe_free()
    if n == 0:
        return 0
    var q = unsafe_alloc[UInt32](n * 2).unsafe_origin_cast[MutUntrackedOrigin]()
    var qsub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](8, n * 8)
    handle[].ctx.enqueue_copy(q.unsafe_bitcast[UInt8](), qsub)
    handle[].ctx.synchronize()
    _ptex_put_header(handle)
    handle[].textures.ptex_cache.feed_queue(q, n)
    q.unsafe_free()
    _ = handle[].textures.ptex_cache.begin()
    _ptex_upload_patches(handle)
    return n

def gpu_ptex_stream_finish(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises -> Int:
    """Put a finished load on the device: its texels and the changed entries."""
    var (n, lo, hi) = handle[].textures.ptex_cache.finish(False)
    handle[].ctx.synchronize()
    if hi > lo:
        var psub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](lo, hi - lo)
        handle[].ctx.enqueue_copy(psub, handle[].textures.ptex_cache.pool.unsafe_offset(lo))
        handle[].ctx.synchronize()
    _ptex_upload_patches(handle)
    return n

def gpu_ptex_make_room(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin]) raises:
    """Full table read-back for the used bits (and what is asked for), evict and compact, upload all of it."""
    var scratch = _ptex_scratch(handle)
    _ptex_feed_all(handle, scratch)
    var (lo, hi) = handle[].textures.ptex_cache.make_room()
    if hi > lo:
        var psub = handle[].textures.ptex_pool_buf.create_sub_buffer[DType.uint8](lo, hi - lo)
        handle[].ctx.enqueue_copy(psub, handle[].textures.ptex_cache.pool.unsafe_offset(lo))
        handle[].ctx.synchronize()
    _ = handle[].textures.ptex_cache.begin()
    _ptex_upload_tables(handle, scratch)
    _ptex_put_header(handle)
    scratch.unsafe_free()

def gpu_ptex_redo_upload(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], n: Int, si_of: Pointer[Int32, MutUntrackedOrigin]) raises:
    """Set the samples the next ptex_mode 2 pass renders: si_of[slot], < 0 for none."""
    var sub = handle[].ptex_redo_si_buf.create_sub_buffer[DType.uint8](0, n * 4)
    handle[].ctx.enqueue_copy(sub, si_of.unsafe_bitcast[UInt8]())
    handle[].ctx.synchronize()

def gpu_free_scene(handlePtr: Pointer[GpuSceneHandle, MutUntrackedOrigin]):
    if Int(handlePtr) == 0:
        return
    handlePtr.unsafe_deinit_pointee()
    handlePtr.unsafe_bitcast[GpuSceneHandle]().unsafe_free()


def gpu_set_curve_bvh_dev(handle: Pointer[GpuSceneHandle, MutUntrackedOrigin], var d: CurveBvhDev):
    handle[].curve_bvh = d.bvh
    swap(handle[].curve_bvh_bufs, d.bufs)
