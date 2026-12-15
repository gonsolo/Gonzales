from std.atomic import Atomic
from std.ffi import external_call
from gonzales.core.env import env_str, env_on, env_int
from std.math import ceildiv, sqrt
from std.memory import OpaquePointer, bitcast
from std.sys.info import is_amd_gpu, is_apple_gpu, is_gpu, is_nvidia_gpu
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from gonzales.scene.shapes.curves import Curve, curve_at, intersect_curve
from gonzales.core.geometry import Vec3f, _is_real_ptr
from gonzales.scene.accel.bvh import _shadow_is_null_material
from gonzales.scene.appearance.materials import Material
from gonzales.scene.shapes.primitives import PrimId, PrimKind, TriangleMesh, is_surface_tri
from gonzales.scene.shapes.displacement import displaced_hit
from gonzales.scene.shapes.patches import intersect_patch
from gonzales.scene.shapes.displaced_patches import intersect_displaced, prim_patch, sub_square
from gonzales.scene.shapes.march import intersect_march
from std.sys import get_defined_int

comptime _SD_MARCH = get_defined_int["GZ_SD_MARCH", 0]() != 0   # -D GZ_SD_MARCH=1: sub-squares marched, not walked

# Hardware ray tracing on Intel Xe2 (src/xert): the driver builds the acceleration structures, kernels trace them with
# IGC's ray-query built-ins (opencl-c-intel.h, cl_intel_rt_production), linked by name from IGC's built-in library.

def xert_build_blas(tri_verts: Pointer[Float32, MutUntrackedOrigin], n_tris: Int64,
                    out_size: Pointer[Int64, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    return external_call["xert_build_blas", Pointer[UInt8, MutUntrackedOrigin],
        Pointer[Float32, MutUntrackedOrigin], Int64, Pointer[Int64, MutUntrackedOrigin]](tri_verts, n_tris, out_size)

def xert_build_blas_geoms(n_geoms: Int32, verts: Pointer[Pointer[Float32, MutUntrackedOrigin], MutUntrackedOrigin],
                          n_verts: Pointer[Int64, MutUntrackedOrigin], tris: Pointer[Pointer[UInt32, MutUntrackedOrigin], MutUntrackedOrigin],
                          n_tris: Pointer[Int64, MutUntrackedOrigin], n_procs: Int64, proc_bounds: Pointer[Float32, MutUntrackedOrigin],
                          out_size: Pointer[Int64, MutUntrackedOrigin], bounds: Pointer[Float32, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    return external_call["xert_build_blas_geoms", Pointer[UInt8, MutUntrackedOrigin], Int32,
        Pointer[Pointer[Float32, MutUntrackedOrigin], MutUntrackedOrigin], Pointer[Int64, MutUntrackedOrigin],
        Pointer[Pointer[UInt32, MutUntrackedOrigin], MutUntrackedOrigin], Pointer[Int64, MutUntrackedOrigin], Int64,
        Pointer[Float32, MutUntrackedOrigin], Pointer[Int64, MutUntrackedOrigin], Pointer[Float32, MutUntrackedOrigin]](
        n_geoms, verts, n_verts, tris, n_tris, n_procs, proc_bounds, out_size, bounds)

def xert_build_tlas(n_inst: Int64, xf: Pointer[Float32, MutUntrackedOrigin], blas_of: Pointer[Int32, MutUntrackedOrigin],
                    blas_addr: Pointer[UInt64, MutUntrackedOrigin], blas_bounds: Pointer[Float32, MutUntrackedOrigin],
                    out_size: Pointer[Int64, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    return external_call["xert_build_tlas", Pointer[UInt8, MutUntrackedOrigin], Int64, Pointer[Float32, MutUntrackedOrigin],
        Pointer[Int32, MutUntrackedOrigin], Pointer[UInt64, MutUntrackedOrigin], Pointer[Float32, MutUntrackedOrigin],
        Pointer[Int64, MutUntrackedOrigin]](n_inst, xf, blas_of, blas_addr, blas_bounds, out_size)

# Device bytes per top-level instance on Xe2: a 128-byte leaf, or 64 with RTBUILD_INSTANCE_LEAF64, plus the nodes.
def xert_instance_bytes() -> Int:
    return 81 if xert_proc_table(8) != 0 else 145

def xert_alignment() -> Int64:
    return external_call["xert_alignment", Int64]()

def xert_free(p: Pointer[UInt8, MutUntrackedOrigin]):
    external_call["xert_free", NoneType, Pointer[UInt8, MutUntrackedOrigin]](p)

def xert_set_scene(accel: UInt64, ord_inst: Int64, ord_mesh: UInt64, n_meshes: Int64, shadow_slots: Int32, alpha: Int32):
    external_call["xert_set_scene", NoneType, UInt64, Int64, UInt64, Int64, Int32, Int32](
        accel, ord_inst, ord_mesh, n_meshes, shadow_slots, alpha)

def xert_set_procs(curves: UInt64, leaves: UInt64, leaf_base: UInt64, inst_blas: UInt64, materials: UInt64, meshes: UInt64):
    external_call["xert_set_procs", NoneType, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64](
        curves, leaves, leaf_base, inst_blas, materials, meshes)

def xert_set_pieces(records: UInt64, base: Int64):
    external_call["xert_set_pieces", NoneType, UInt64, Int64](records, base)

def xert_set_subdiv(table: UInt64):
    external_call["xert_set_subdiv", NoneType, UInt64](table)

def xert_proc_table(which: Int32) -> UInt64:
    return external_call["xert_proc_table", UInt64, Int32](which)

def xert_set_heat(counts: UInt64, n: Int64):
    external_call["xert_set_heat", NoneType, UInt64, Int64](counts, n)

# Per-instance hit counts: GONZALES_XERT_HEAT, else next to the scene cache ("" = none).
def xert_heat_path() -> String:
    var path = env_str["GONZALES_XERT_HEAT"]()
    if path == "" and env_on["GONZALES_SCENE_CACHE"]():
        path = env_str["GONZALES_SCENE_CACHE"]() + ".heat"
    return path

# Writes the profiled hit counts (one UInt32 per instance) to xert_heat_path().
def xert_heat_save(ctx: DeviceContext) raises:
    var addr = Int(external_call["xert_heat", UInt64]())
    var n = Int(external_call["xert_heat_n", Int64]())
    if addr == 0:
        return
    var counts = List[UInt8](length=4 * n, fill=0)
    ctx.enqueue_copy(counts.unsafe_ptr(), DeviceBuffer[DType.uint8](ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=addr), 4 * n, owning=False))
    ctx.synchronize()
    with open(xert_heat_path(), "w") as f:
        f.write_bytes(Span(counts))
    print("RT hardware (Intel): hit counts written to", xert_heat_path())

# The subdiv table's header, XERT_SD_HEADER Int32s before it: 8 Int64 counters, then (word -2) the sub-square candidates a
# ray tests (0: all) and (word -1) flags: 1 count (GONZALES_XERT_STATS), 2 end the query past the cap.
comptime XERT_SD_HEADER = 32

def xert_sd_header() raises -> List[Int32]:
    var h = List[Int32](length=XERT_SD_HEADER, fill=0)
    h[XERT_SD_HEADER - 2] = Int32(env_int["GONZALES_XERT_SD_CAP"](0))
    h[XERT_SD_HEADER - 1] = Int32((1 if env_on["GONZALES_XERT_STATS"]() else 0) | (2 if env_on["GONZALES_XERT_SD_CAP_BREAK"]() else 0) | (0 if env_on["GONZALES_XERT_SD_NO_SLAB"]() else 4))
    return h^

# Counters: rays, other procedural candidates, sub-square candidates and hits, rays with sub-square candidates, the sum of
# their squares, rays with at least 16, the most of one ray.
def xert_stats_print(ctx: DeviceContext) raises:
    var addr = Int(xert_proc_table(9))
    if addr == 0 or not env_on["GONZALES_XERT_STATS"]():
        return
    var c = List[Int64](length=14, fill=0)
    ctx.enqueue_copy(c.unsafe_ptr().unsafe_bitcast[UInt8](), DeviceBuffer[DType.uint8](ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=addr - 4 * XERT_SD_HEADER), 112, owning=False))
    ctx.synchronize()
    print("xert stats: rays", c[0], "other candidates", c[1], "sub-square candidates", c[2], "sub-square hits", c[3],
          "rays with some", c[4], "sum of squares", c[5], "rays with 16+", c[6], "most", c[7], "walk steps", c[8] & 0xFFFFFFFF, "leaves outside their height bounds", c[8] >> 32, "slab rejects", c[9], "rejects that hit", c[10], "fixed by margin", c[11] & 0xFFFFF, "by pad", (c[11] >> 20) & 0xFFFFF, "root cut", c[11] >> 40, "max off surface", c[12], "max outside root slab", c[13], "(1e-4 box)")

def xert_active() -> Bool:
    return external_call["xert_scene_accel", UInt64]() != 0

def xert_shadow_slots() -> Int:
    return Int(external_call["xert_shadow_slots", Int32]())

def xert_alpha() -> Bool:
    return external_call["xert_alpha", Int32]() != 0

comptime XERT_ANY_HIT = UInt32(0x04)   # intel_ray_flags_accept_first_hit_and_end_search

# intel_ray_desc_t: origin, direction, t range, 8-bit instance mask, intel_ray_flags_t.
@fieldwise_init
struct XeRayDesc(TrivialRegisterPassable):
    var ox: Float32
    var oy: Float32
    var oz: Float32
    var dx: Float32
    var dy: Float32
    var dz: Float32
    var tmin: Float32
    var tmax: Float32
    var mask: UInt32
    var flags: UInt32

# One hit of xert_trace: t = -1 and prim = -1 on a miss; u, v weight the triangle's second and third vertex; geom is the
# geometry within the bottom-level structure, inst the instance record when tracing a top-level structure and slot its user id
# (a piece's own). A curve hit has curve = its leaf in XeProcs.leaves (else -1) and u, v = intersect_curve's h, v.
@fieldwise_init
struct XeHit(TrivialRegisterPassable):
    var t: Float32
    var u: Float32
    var v: Float32
    var prim: Int32
    var geom: Int32
    var inst: Int32
    var curve: Int32
    var slot: Int32

# The tables of xert_set_procs: the procedural primitive p of the structure of instance k is leaf
# leaf_base[inst_blas[k]] + p, a curve PrimId (curve, first piece * 8 + piece count) or a displaced triangle's (mesh, first
# vertex index, materialIndex: its geometry; hits report that triangle). leaves null: none. User ids from
# piece_base on are template pieces: piece_rec[2 * (id - piece_base)] is the instance record, the next its first triangle.
@fieldwise_init
struct XeProcs(TrivialRegisterPassable):
    var curves: Pointer[Curve, MutUntrackedOrigin]
    var leaves: Pointer[PrimId, MutUntrackedOrigin]
    var leaf_base: Pointer[Int32, MutUntrackedOrigin]
    var inst_blas: Pointer[Int32, MutUntrackedOrigin]
    var materials: Pointer[Material, MutUntrackedOrigin]
    var piece_rec: Pointer[Int32, MutUntrackedOrigin]
    var piece_base: Int32
    var meshes: Pointer[TriangleMesh, MutUntrackedOrigin]
    var leaf_ids: Int32   # 1: 64-byte instance leaves, the user id in their first two words
    # Displaced subdivision meshes (TriangleMesh.subdiv): structure b's block starts at subdiv[b] (b < structures + 1): its
    # number of leaves, then per mesh (first procedural id, mesh, geometry); its procedurals from that number on are their
    # sub-squares. Null: none.
    var subdiv: Pointer[Int32, MutUntrackedOrigin]

# The instance user id of the hit at level; 0xFFFFFFFF without an instance.
@always_inline
def _xe_instance(q: OpaquePointer[MutAnyOrigin], level: UInt32, leaf_ids: Int32) -> UInt32:
    if leaf_ids == 0:
        return external_call["intel_get_hit_instance_user_id", UInt32](q, level)
    var a = external_call["intel_get_hit_instance_leaf_address", UInt64](q, level)
    if a == 0:
        return UInt32(0xFFFFFFFF)
    var w = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(a))
    return (w[unsafe_offset=0] & 0xFFFFFF) | ((w[unsafe_offset=1] & 0xFF) << 24)

# The closest (or with XERT_ANY_HIT any) hit in [tmin, tmax]. The hardware commits triangles itself; every curve box it
# reports is tested here in the instance's object space and committed when closer.
@always_inline
def xert_trace(accel: MutPointer[UInt8, MutAnyOrigin], ray: XeRayDesc, cv: XeProcs) -> XeHit:
    comptime if is_gpu() and not is_nvidia_gpu() and not is_amd_gpu() and not is_apple_gpu():   # Intel: no is_intel_gpu in released Mojo
        var desc = ray
        var q = external_call["intel_ray_query_init", OpaquePointer[MutAnyOrigin]](
            Pointer(to=desc), accel.unsafe_address_space_cast[AddressSpace.GLOBAL]())
        external_call["intel_ray_query_start_traversal", NoneType](q)
        external_call["intel_ray_query_sync", NoneType](q)
        var curve = Int32(-1)   # the committed procedural's leaf; -2: a subdivision sub-square (sd_tri, sd_geom)
        var ch_u = Float32(0)
        var ch_v = Float32(0)
        var sd_tri = Int32(-1)
        var sd_geom = Int32(-1)
        var n_oth = Int64(0); var n_sd = Int64(0); var n_sdh = Int64(0); var n_st = Int64(0); var n_rej = Int64(0); var n_bad = Int64(0); var n_why = Int64(0); var n_dev = Int64(0); var n_ex = Int64(0)
        while not external_call["intel_is_traversal_done", Bool](q):
            var level = external_call["intel_get_hit_bvh_level", UInt32](q, UInt32(1))
            var org = SIMD[DType.float32, 4](0)
            var dir = SIMD[DType.float32, 4](0)
            external_call["intel_get_ray_origin", NoneType](Pointer(to=org), q, level)   # struct return: sret first
            external_call["intel_get_ray_direction", NoneType](Pointer(to=dir), q, level)
            var k = Int(_xe_instance(q, UInt32(1), cv.leaf_ids))
            var ib = Int(cv.inst_blas[unsafe_offset=k])
            var pid = Int(external_call["intel_get_hit_primitive_id", UInt32](q, UInt32(1)))
            var any_hit = (ray.flags & XERT_ANY_HIT) != 0
            if _is_real_ptr(cv.subdiv):   # a sub-square of a displaced subdivision mesh: past the structure's leaves
                var s0 = Int(cv.subdiv[unsafe_offset=ib]); var s1 = Int(cv.subdiv[unsafe_offset=ib + 1])
                if s1 > s0 + 1 and pid >= Int(cv.subdiv[unsafe_offset=s0]):
                    n_sd += 1
                    var cap = Int64(cv.subdiv[unsafe_offset=-2])
                    if cap != 0 and n_sd > cap:   # -1: every walk skipped
                        if (cv.subdiv[unsafe_offset=-1] & 2) != 0:
                            break
                        external_call["intel_ray_query_start_traversal", NoneType](q)
                        external_call["intel_ray_query_sync", NoneType](q)
                        continue
                    var rec = s0 + 1
                    for j in range(s0 + 1, s1, 5):
                        if pid >= Int(cv.subdiv[unsafe_offset=j]):
                            rec = j
                    var sub = cv.meshes[unsafe_offset=Int(cv.subdiv[unsafe_offset=rec + 1])].subdiv[unsafe_offset=0]
                    var t_lim = min(ray.tmax, external_call["intel_get_hit_distance", Float32](q, UInt32(0)))
                    var dl = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
                    var sh: Tuple[Bool, Float32, Float32, Float32, Int, Float32]
                    comptime if _SD_MARCH:
                        sh = intersect_march(sub.d, pid - Int(cv.subdiv[unsafe_offset=rec]), Vec3f(org[0], org[1], org[2]),
                                             Vec3f(dir[0], dir[1], dir[2]) * (Float32(1) / dl), t_lim * dl)
                    else:
                        sh = intersect_displaced[5](sub.d, pid - Int(cv.subdiv[unsafe_offset=rec]), Vec3f(org[0], org[1], org[2]),
                                                    Vec3f(dir[0], dir[1], dir[2]) * (Float32(1) / dl), t_lim * dl,
                                                    (1 if (cv.subdiv[unsafe_offset=-1] & 4) != 0 else 0))
                    n_st += Int64(max(sh[4], 0)); n_rej += Int64(1 if sh[4] == 0 else 0); n_bad += Int64(1 if sh[4] < 0 else 0)
                    if sh[4] < 0:
                        n_why += Int64(((-sh[4]) >> 1) & 1) + (Int64(((-sh[4]) >> 2) & 1) << 20) + (Int64(((-sh[4]) >> 3) & 1) << 40)
                        n_dev = max(n_dev, Int64(((-sh[4]) >> 4) & ((1 << 26) - 1))); n_ex = max(n_ex, Int64((-sh[4]) >> 30))
                    var st = sh[1] / dl
                    if sh[0] and st >= ray.tmin and st < t_lim:   # reported as the cage triangle under the hit's Ptex (u, v)
                        var pi = prim_patch(sub.d, pid - Int(cv.subdiv[unsafe_offset=rec]))[0]
                        var fu = sub.d.sq[unsafe_offset=3 * pi] + sh[2] * sub.d.sq[unsafe_offset=3 * pi + 2]
                        var fv = sub.d.sq[unsafe_offset=3 * pi + 1] + sh[3] * sub.d.sq[unsafe_offset=3 * pi + 2]
                        var upper = fu < fv
                        var bary = SIMD[DType.float32, 2](fu if upper else fu - fv, fv - fu if upper else fv)
                        external_call["intel_ray_query_commit_potential_hit_override", NoneType](q, st, Pointer(to=bary))
                        curve = Int32(-2); ch_u = bary[0]; ch_v = bary[1]; n_sdh += 1
                        sd_tri = Int32(2 * Int(sub.d.face[unsafe_offset=pi]) + (1 if upper else 0)); sd_geom = cv.subdiv[unsafe_offset=rec + 2]
                        if any_hit:
                            break
                    external_call["intel_ray_query_start_traversal", NoneType](q)
                    external_call["intel_ray_query_sync", NoneType](q)
                    continue
            n_oth += 1
            var leaf = Int(cv.leaf_base[unsafe_offset=ib]) + pid
            var p = cv.leaves[unsafe_offset=leaf]
            var is_curve = p.type == PrimKind.curve
            if any_hit and is_curve and _shadow_is_null_material(cv.materials, p.materialIndex):   # as the software curve walk
                external_call["intel_ray_query_start_traversal", NoneType](q)
                external_call["intel_ray_query_sync", NoneType](q)
                continue
            var t_max = min(ray.tmax, external_call["intel_get_hit_distance", Float32](q, UInt32(0)))
            var dlen = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
            var unit = Vec3f(dir[0], dir[1], dir[2]) * (Float32(1) / dlen)
            var o3 = Vec3f(org[0], org[1], org[2])
            var h: Tuple[Bool, Float32, Float32, Float32]
            if is_curve:
                h = intersect_curve(o3, unit, curve_at(cv.curves, Int(p.id1)), Int(p.id2) // 8, Int(p.id2) % 8, t_max * dlen)
            elif p.type == PrimKind.patch:   # a Bezier patch: id1 its mesh, id2 its stand-in triangle's first vertex index
                h = intersect_patch(o3, unit, cv.meshes[unsafe_offset=Int(p.id1)].patches[unsafe_offset=Int(p.id2) // 3], t_max * dlen)
            else:   # a displaced triangle: id1 its mesh, id2 its first vertex index
                var dh = displaced_hit(cv.meshes[unsafe_offset=Int(p.id1)].disp, Int(p.id2) // 3, o3, unit, t_max * dlen, ray.tmin * dlen)
                h = (dh[0] != Float32(0), dh[1], dh[2], dh[3])
            var t = h[1] / dlen
            if h[0] and t >= ray.tmin and t < t_max:
                var uv = SIMD[DType.float32, 2](h[2], h[3])
                external_call["intel_ray_query_commit_potential_hit_override", NoneType](q, t, Pointer(to=uv))   # struct argument: by pointer
                curve = Int32(leaf); ch_u = h[2]; ch_v = h[3]
                if any_hit:
                    break
            external_call["intel_ray_query_start_traversal", NoneType](q)
            external_call["intel_ray_query_sync", NoneType](q)
        if _is_real_ptr(cv.subdiv) and (cv.subdiv[unsafe_offset=-1] & 1) != 0:
            var st = cv.subdiv.unsafe_offset(-XERT_SD_HEADER).unsafe_bitcast[Int64]()
            _ = Atomic.fetch_add(st, Int64(1))
            if n_oth > 0:
                _ = Atomic.fetch_add(st.unsafe_offset(1), n_oth)
            if n_sd > 0:
                _ = Atomic.fetch_add(st.unsafe_offset(2), n_sd)
                _ = Atomic.fetch_add(st.unsafe_offset(3), n_sdh)
                _ = Atomic.fetch_add(st.unsafe_offset(4), Int64(1))
                _ = Atomic.fetch_add(st.unsafe_offset(5), n_sd * n_sd)
                if n_sd >= 16:
                    _ = Atomic.fetch_add(st.unsafe_offset(6), Int64(1))
                _ = Atomic.max(st.unsafe_offset(7), n_sd)
                _ = Atomic.fetch_add(st.unsafe_offset(8), n_st)
                if n_rej > 0:
                    _ = Atomic.fetch_add(st.unsafe_offset(9), n_rej)
                if n_bad > 0:
                    _ = Atomic.fetch_add(st.unsafe_offset(10), n_bad)
                    _ = Atomic.fetch_add(st.unsafe_offset(11), n_why)
                    Atomic.max(st.unsafe_offset(12), n_dev); Atomic.max(st.unsafe_offset(13), n_ex)
        var hit = XeHit(-1, 0, 0, -1, -1, -1, -1, -1)
        if external_call["intel_has_committed_hit", Bool](q):
            hit.t = external_call["intel_get_hit_distance", Float32](q, UInt32(0))
            hit.prim = Int32(external_call["intel_get_hit_primitive_id", UInt32](q, UInt32(0)))
            hit.geom = Int32(external_call["intel_get_hit_geometry_id", UInt32](q, UInt32(0)))
            hit.inst = Int32(_xe_instance(q, UInt32(0), cv.leaf_ids))
            hit.slot = hit.inst
            if hit.inst >= cv.piece_base:
                var e = 2 * Int(hit.inst - cv.piece_base)
                hit.inst = cv.piece_rec[unsafe_offset=e]
                hit.prim += cv.piece_rec[unsafe_offset=e + 1]
            if external_call["intel_get_hit_candidate", UInt32](q, UInt32(0)) == 1 and curve == Int32(-2):
                hit.u = ch_u; hit.v = ch_v; hit.prim = sd_tri; hit.geom = sd_geom
            elif external_call["intel_get_hit_candidate", UInt32](q, UInt32(0)) == 1:   # intel_candidate_type_procedural
                hit.u = ch_u; hit.v = ch_v
                var p = cv.leaves[unsafe_offset=Int(curve)]
                if is_surface_tri(p.type):   # reported as its (stand-in) triangle; materialIndex holds its geometry
                    hit.prim = Int32(Int(p.id2) // 3); hit.geom = Int32(Int(p.materialIndex))
                else:
                    hit.curve = curve
            else:
                var uv = SIMD[DType.float32, 2](0)
                external_call["intel_get_hit_barycentrics", NoneType](Pointer(to=uv), q, UInt32(0))   # struct return: sret first
                hit.u = uv[0]
                hit.v = uv[1]
                if _is_real_ptr(cv.subdiv) and hit.slot < cv.piece_base:   # a flat sub-square's triangle: back to its cage triangle and (u, v)
                    var ib = Int(cv.inst_blas[unsafe_offset=Int(hit.slot)])
                    var s0 = Int(cv.subdiv[unsafe_offset=ib]); var s1 = Int(cv.subdiv[unsafe_offset=ib + 1])
                    for j in range(s0 + 1, s1, 5):
                        if cv.subdiv[unsafe_offset=j + 2] == hit.geom and cv.subdiv[unsafe_offset=j + 4] >= 0 and hit.prim >= cv.subdiv[unsafe_offset=j + 3]:
                            var k = Int(hit.prim - cv.subdiv[unsafe_offset=j + 3])
                            var sub = cv.meshes[unsafe_offset=Int(cv.subdiv[unsafe_offset=j + 1])].subdiv[unsafe_offset=0]
                            var prim = Int(cv.subdiv[unsafe_offset=Int(cv.subdiv[unsafe_offset=j + 4]) + k // 2])
                            var pk = prim_patch(sub.d, prim); var pi = pk[0]; var sq = sub_square(pk[2], pk[1])[0]
                            var ls = uv[0] + uv[1] if k % 2 == 0 else uv[0]
                            var lt = uv[1] if k % 2 == 0 else uv[0] + uv[1]
                            var fu = sub.d.sq[unsafe_offset=3 * pi] + (sq.min.x + ls * sq.size().x) * sub.d.sq[unsafe_offset=3 * pi + 2]
                            var fv = sub.d.sq[unsafe_offset=3 * pi + 1] + (sq.min.y + lt * sq.size().x) * sub.d.sq[unsafe_offset=3 * pi + 2]
                            var upper = fu < fv
                            hit.u = fu if upper else fu - fv; hit.v = fv - fu if upper else fv
                            hit.prim = Int32(2 * Int(sub.d.face[unsafe_offset=pi]) + (1 if upper else 0))
                            break
        external_call["intel_ray_query_abandon", NoneType](q)
        return hit
    else:
        return XeHit(-1, 0, 0, -1, -1, -1, -1, -1)

# The rtcore_trace layout: rays are 8 floats (ox oy oz t_min dx dy dz t_max), results 8 words (t u v hit word, 4 unused)
# with the hit word XERT_MISS or the primitive id.
comptime XERT_MISS = UInt32(0xFFFFFFFF)

def xert_trace_rays_gpu(accel: MutPointer[UInt8, MutAnyOrigin], rays: MutPointer[Float32, MutAnyOrigin],
                        results: MutPointer[UInt32, MutAnyOrigin], n: Int64, flags: UInt32, leaf_ids: Int32):
    var i = global_idx.x
    if i >= Int(n):
        return
    var r = rays.unsafe_load[width=8](8 * i)
    var none = XeProcs(Pointer[Curve, MutUntrackedOrigin].unsafe_dangling(), Pointer[PrimId, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer[Material, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                        Int32.MAX, Pointer[TriangleMesh, MutUntrackedOrigin].unsafe_dangling(), leaf_ids, Pointer[Int32, MutUntrackedOrigin].unsafe_dangling())
    var hit = xert_trace(accel, XeRayDesc(r[0], r[1], r[2], r[4], r[5], r[6], r[3], r[7], 0xFF, flags), none)
    var o = results.unsafe_offset(8 * i)
    o[unsafe_offset=0] = bitcast[DType.uint32](hit.t)
    o[unsafe_offset=1] = bitcast[DType.uint32](hit.u)
    o[unsafe_offset=2] = bitcast[DType.uint32](hit.v)
    o[unsafe_offset=3] = XERT_MISS if hit.prim < 0 else UInt32(hit.prim)

# The interop layout of vulkaninterop_unpack_results_kernel: t u v, -1, mesh (or n_meshes + instance), triangle, hit flag,
# mesh within the instance's template. Instances from ord_inst on hold the ordinary meshes, instance ord_inst + j mesh
# ord_mesh[j]. A
# curve hit is written as rtcore_curve_clip_gpu writes one: t h v, instance (-1: none), curve, pieces, flag 4 (2: not
# instanced), material.
def xert_trace_interop_gpu(accel: MutPointer[UInt8, MutAnyOrigin], rays: MutPointer[Float32, MutAnyOrigin],
                           results: MutPointer[UInt32, MutAnyOrigin], n: Int64, flags: UInt32, n_meshes: Int64,
                           ord_inst: Int64, ord_mesh: MutPointer[Int32, MutAnyOrigin], curves: Pointer[Curve, MutUntrackedOrigin],
                           leaves: Pointer[PrimId, MutUntrackedOrigin], leaf_base: Pointer[Int32, MutUntrackedOrigin],
                           inst_blas: Pointer[Int32, MutUntrackedOrigin], materials: Pointer[Material, MutUntrackedOrigin],
                           piece_rec: Pointer[Int32, MutUntrackedOrigin], piece_base: Int32,
                           meshes: Pointer[TriangleMesh, MutUntrackedOrigin], leaf_ids: Int32, heat: MutPointer[UInt32, MutAnyOrigin],
                           subdiv: Pointer[Int32, MutUntrackedOrigin]):
    var i = global_idx.x
    if i >= Int(n):
        return
    var sc = XeScene(accel.unsafe_origin_cast[MutUntrackedOrigin](), n_meshes, ord_inst, ord_mesh.unsafe_origin_cast[MutUntrackedOrigin](),
                     XeProcs(curves, leaves, leaf_base, inst_blas, materials, piece_rec, piece_base, meshes, leaf_ids, subdiv),
                     heat.unsafe_origin_cast[MutUntrackedOrigin](), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Int32(0))
    results.unsafe_store(8 * i, xert_trace_interop_one(sc, rays.unsafe_load[width=8](8 * i), flags))

# The scene of xert_trace_interop_gpu's arguments, for kernels that trace in their own loop.
@fieldwise_init
struct XeScene(TrivialRegisterPassable):
    var accel: Pointer[UInt8, MutUntrackedOrigin]
    var n_meshes: Int64
    var ord_inst: Int64
    var ord_mesh: Pointer[Int32, MutUntrackedOrigin]
    var cv: XeProcs
    var heat: Pointer[UInt32, MutUntrackedOrigin]
    var base_mesh: Pointer[Int32, MutUntrackedOrigin]   # an instance's first mesh, for alpha tests in shading
    var alpha: Int32

def xe_scene_none() -> XeScene:
    return XeScene(Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Int64(0), Int64(-1), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                   XeProcs(Pointer[Curve, MutUntrackedOrigin].unsafe_dangling(), Pointer[PrimId, MutUntrackedOrigin].unsafe_dangling(),
                           Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                           Pointer[Material, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                           Int32.MAX, Pointer[TriangleMesh, MutUntrackedOrigin].unsafe_dangling(), Int32(0), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()),
                   Pointer[UInt32, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Int32(0))


# Whether the hardware finds any hit in (0, tmax]: shading's own shadow test when no deferral slot is free.
@always_inline
def xert_occluded(sc: XeScene, ox: Float32, oy: Float32, oz: Float32, dx: Float32, dy: Float32, dz: Float32, tmax: Float32) -> Bool:
    return xert_trace(sc.accel.unsafe_origin_cast[MutAnyOrigin](), XeRayDesc(ox, oy, oz, dx, dy, dz, Float32(0), tmax, 0xFF, XERT_ANY_HIT), sc.cv).prim >= 0


def xert_closest(sc: XeScene, ox: Float32, oy: Float32, oz: Float32, dx: Float32, dy: Float32, dz: Float32, tmin: Float32, tmax: Float32) -> XeHit:
    return xert_trace(sc.accel.unsafe_origin_cast[MutAnyOrigin](), XeRayDesc(ox, oy, oz, dx, dy, dz, tmin, tmax, 0xFF, 0), sc.cv)


def xert_scene() -> XeScene:
    return XeScene(
        Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(external_call["xert_scene_accel", UInt64]())),
        external_call["xert_scene_n_meshes", Int64](), external_call["xert_scene_ord_inst", Int64](),
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(external_call["xert_scene_ord_mesh", UInt64]())),
        XeProcs(Pointer[Curve, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(0))),
                 Pointer[PrimId, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(1))),
                 Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(2))),
                 Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(3))),
                 Pointer[Material, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(4))),
                 Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(5))), Int32(Int(xert_proc_table(6))),
                 Pointer[TriangleMesh, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(7))), Int32(Int(xert_proc_table(8))),
                 Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(9)))),
        Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(external_call["xert_heat", UInt64]())), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Int32(0))

# One ray r (interop layout) traced into its 8 result words.
@always_inline
def xert_trace_interop_one(sc: XeScene, r: SIMD[DType.float32, 8], flags: UInt32) -> SIMD[DType.uint32, 8]:
    var hit = xert_trace(sc.accel.unsafe_origin_cast[MutAnyOrigin](), XeRayDesc(r[0], r[1], r[2], r[4], r[5], r[6], r[3], r[7], 0xFF, flags), sc.cv)
    var o = SIMD[DType.uint32, 8](0)
    if hit.prim < 0:
        return o
    if Int(sc.heat) != 0:
        _ = Atomic.fetch_add(sc.heat.unsafe_offset(Int(hit.slot)), UInt32(1))
    var ordinary = sc.ord_inst >= 0 and Int(hit.inst) >= Int(sc.ord_inst)
    o[0] = bitcast[DType.uint32](hit.t)
    o[1] = bitcast[DType.uint32](hit.u)
    o[2] = bitcast[DType.uint32](hit.v)
    if hit.curve >= 0:
        var p = sc.cv.leaves[unsafe_offset=Int(hit.curve)]
        o[3] = UInt32(0xFFFFFFFF) if ordinary else UInt32(hit.inst)
        o[4] = UInt32(Int(p.id1))
        o[5] = UInt32(Int(p.id2))
        o[6] = 2 if ordinary else 4
        o[7] = UInt32(Int(p.materialIndex))
        return o
    o[3] = UInt32(0xFFFFFFFF)
    o[4] = UInt32(sc.ord_mesh[unsafe_offset=Int(hit.inst) - Int(sc.ord_inst)]) if ordinary else UInt32(Int(sc.n_meshes) + Int(hit.inst))
    o[5] = UInt32(hit.prim)
    o[6] = 1
    o[7] = 0 if ordinary else UInt32(hit.geom)
    return o

# Enqueues the trace of m rays (device addresses, interop layout) against the active scene; any_hit for shadow rays.
def xert_trace_interop(ctx: DeviceContext, rays: Int, results: Int, m: Int, any_hit: Bool) raises:
    ctx.enqueue_function[xert_trace_interop_gpu](
        MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(external_call["xert_scene_accel", UInt64]())),
        MutPointer[Float32, MutAnyOrigin](unsafe_from_address=rays), MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=results),
        Int64(m), XERT_ANY_HIT if any_hit else UInt32(0), external_call["xert_scene_n_meshes", Int64](),
        external_call["xert_scene_ord_inst", Int64](),
        MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(external_call["xert_scene_ord_mesh", UInt64]())),
        Pointer[Curve, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(0))),
        Pointer[PrimId, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(1))),
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(2))),
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(3))),
        Pointer[Material, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(4))),
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(5))), Int32(Int(xert_proc_table(6))),
        Pointer[TriangleMesh, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(7))), Int32(Int(xert_proc_table(8))),
        MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(external_call["xert_heat", UInt64]())),
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xert_proc_table(9))),
        grid_dim=ceildiv(m, 256), block_dim=256)
