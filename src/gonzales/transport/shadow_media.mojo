# Transmittance of a surface-NEE shadow segment through interface-bounded media.
from gonzales.core.ptr import Ptr
from std.collections import Array
from std.math import exp
from gonzales.core.geometry import Point3f, Vec3f, dot
from gonzales.scene.appearance.materials import Material, MatKind
from gonzales.scene.shapes.primitives import Intersection, PrimId, TriangleMesh, Sphere, Instance
from gonzales.scene.shapes.motion import MotionTable
from gonzales.core.geometry import Ray
from gonzales.scene.shapes.curves import Curve
from gonzales.scene.appearance.media import Medium, MediumInterface, Grid, NvdbGrid, medium_sigma_t_spectral, medium_ratio_track
from gonzales.scene.accel.bvh import BVH2Node, traverse_bvh2_core, test_spheres
from gonzales.scene.shapes.geom_normal import _geom_normal
from gonzales.core.rng import PCG32
from gonzales.core.spectrum import SpectralHandle, SampledWavelengths, SpectralSample
from gonzales.scene.shapes.primitives import PrimKind


@always_inline
def segment_transmittance(
    med: Medium, org: Vec3f, dir: Vec3f, t: Float32,
    grids: Ptr[Grid], nvdb_grids: Ptr[NvdbGrid],
    spectral: SpectralHandle, wl: SampledWavelengths, mut pcg: PCG32,
) -> SpectralSample:
    var st = medium_sigma_t_spectral(med, wl, spectral.coeffs, spectral.res, spectral.cie_x, spectral.cie_y, spectral.cie_z, spectral.d65)
    var use_nvdb = med.nvdb_idx >= Int32(0)
    if not use_nvdb and med.grid_idx < Int32(0):
        return SpectralSample(exp(-st.v0 * t), exp(-st.v1 * t), exp(-st.v2 * t), exp(-st.v3 * t))
    return medium_ratio_track(med, grids, nvdb_grids, org, dir, Float32(0), t, st, pcg)


def shadow_transmittance(
    org: Vec3f, dir: Vec3f, tmax: Float32, start_med: Int32,
    bvh2Nodes: Ptr[BVH2Node], primIds: Ptr[PrimId],
    meshes: Ptr[TriangleMesh], curves: Ptr[Curve],
    blasNodesArr: Ptr[Ptr[BVH2Node]],
    blasPrimIdsArr: Ptr[Ptr[PrimId]],
    instances: Ptr[Instance],
    spheres: Ptr[Sphere], n_spheres: Int,
    materials: Ptr[Material],
    mediums: Ptr[Medium], medium_ifaces: Ptr[MediumInterface],
    grids: Ptr[Grid], nvdb_grids: Ptr[NvdbGrid],
    spectral: SpectralHandle, wl: SampledWavelengths, mut pcg: PCG32,
    motion: MotionTable,
) -> SpectralSample:
    """Walk the segment through interface surfaces, tracking the current medium; black if an opaque surface blocks it."""
    var T = SpectralSample(Float32(1.0))
    var cur = start_med
    var o = org
    var remaining = tmax
    var _local = Array[Intersection, 1](fill=Intersection(
        PrimId(Int64(-1), Int64(-1), Int64(0), Int32(-1), PrimKind.triangle, Int8(0), Int8(0), Int8(0)),
        Float32(0), Float32(0), Float32(0), Int8(0), Int8(0), Int8(0), Int8(0)))
    var inter_mem = _local.unsafe_ptr()   # tracked: keeps _local alive while read
    for _ in range(8):
        if remaining < Float32(1e-4):
            break
        var ray = Ray(Point3f(o[0], o[1], o[2]), dir)
        inter_mem[].hit = Int8(0)
        traverse_bvh2_core(bvh2Nodes, primIds, meshes, curves, ray, remaining, inter_mem, blasNodesArr, blasPrimIdsArr, instances, motion=motion)
        # Analytic spheres are not in the BVH: test them against the sentinel hit at `remaining`.
        var had_bvh_hit = inter_mem[].hit != Int8(0)
        if not had_bvh_hit:
            inter_mem[].hit = Int8(1)
            inter_mem[].tHit = remaining
            inter_mem[].primId.type = PrimKind.triangle
        test_spheres(spheres, n_spheres, ray, inter_mem, motion=motion)
        if not had_bvh_hit and inter_mem[].primId.type != PrimKind.sphere:
            inter_mem[].hit = Int8(0)
        var hit = inter_mem[].hit != Int8(0)
        var t_seg = inter_mem[].tHit if hit else remaining
        if Int(cur) >= 0:
            T = T * segment_transmittance(mediums[unsafe_offset=Int(cur)], o, dir, t_seg, grids, nvdb_grids, spectral, wl, pcg)
            if T.is_black():
                return T
        if not hit:
            break
        var inter = inter_mem[]
        var mat = materials[unsafe_offset=Int(inter.primId.materialIndex)]
        if mat.type != MatKind.interface:
            return SpectralSample(Float32(0.0))
        var p = o + dir * t_seg
        if mat.medium_interface_idx >= Int32(0):
            var iface = medium_ifaces[unsafe_offset=Int(mat.medium_interface_idx)]
            cur = iface.toward(dir, _geom_normal(inter, meshes, instances, spheres, p, motion=motion))
        o = p + dir * Float32(0.0002)
        remaining = remaining - t_seg - Float32(0.0002)
    return T
