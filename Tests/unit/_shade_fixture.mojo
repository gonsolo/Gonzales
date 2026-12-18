from gonzales.core.ptr import Ptr
from gonzales.scene.appearance.light_tree import light_tree_empty
from gonzales.core.spectrum import null_spectral_handle
from gonzales.scene.accel.bvh import BVH4, BVH2Node
from gonzales.scene.accel.xert import xe_scene_none
from gonzales.scene.shapes.motion import MotionTable
from gonzales.scene.appearance.footprint import CameraFootprint
from gonzales.scene.appearance.lights import LightSampler, AreaLight, DistantLight, PointLight, InfiniteLight
from gonzales.scene.appearance.materials import Material, MeasuredBRDF, GpuTexture, NormalSlopeMap
from gonzales.scene.appearance.media import Medium, MediumInterface, Grid, NvdbGrid
from gonzales.scene.shapes.curves import Curve
from gonzales.scene.shapes.primitives import PrimId, TriangleMesh, Instance, Sphere
from gonzales.transport.guide import null_guide
from gonzales.transport.render_state import ShadowTask, SuppressTask, PathState
from gonzales.transport.restir_gi import gi_reservoir_io_null
from gonzales.transport.shade_context import ShadeContext, LightContext, GIPendingX1
from gonzales.core.env import DebugSwitches

# ── Shared ShadeContext fixture ─────────────────────────────────────────────
# Every field a test does not pass is a dangling sentinel or off, so a new
# ShadeContext field is added here once instead of in every test.


def null_light_context() -> LightContext:
    return LightContext(
        Ptr[AreaLight].unsafe_dangling(), 0,
        Ptr[DistantLight].unsafe_dangling(), 0,
        Ptr[PointLight].unsafe_dangling(), 0,
        Ptr[InfiniteLight].unsafe_dangling(), 0,
        Ptr[Sphere].unsafe_dangling(), 0,
        LightSampler(Ptr[Float32].unsafe_dangling(), Int32(0), light_tree_empty()),
    )


def make_shade_context(
    meshes: Ptr[TriangleMesh],
    var lights: LightContext,
    bvh2Nodes: Ptr[BVH2Node] = Ptr[BVH2Node].unsafe_dangling(),
    primIds: Ptr[PrimId] = Ptr[PrimId].unsafe_dangling(),
    materials: Ptr[Material] = Ptr[Material].unsafe_dangling(),
    use_restir: Bool = False,
    gi_pending: Ptr[GIPendingX1] = Ptr[GIPendingX1].unsafe_dangling(),
) -> ShadeContext:
    return ShadeContext(
        path_idx=0, bvh2Nodes=bvh2Nodes, primIds=primIds, meshes=meshes,
        curves=Ptr[Curve].unsafe_dangling(),
        materials=materials,
        tex_filenames=Ptr[Ptr[UInt8]].unsafe_dangling(),
        textures=Ptr[GpuTexture].unsafe_dangling(), n_textures=0,
        nmaps=Ptr[NormalSlopeMap].unsafe_dangling(),
        shadow_tasks=Ptr[ShadowTask].unsafe_dangling(),
        cam_fp=CameraFootprint.none(),
        sobol_matrices=Ptr[UInt32].unsafe_dangling(),
        guide=null_guide(), guide_write=null_guide(),
        use_restir=use_restir,
        lights=lights^,
        blasNodesArr=Ptr[Ptr[BVH2Node]].unsafe_dangling(),
        blasPrimIdsArr=Ptr[Ptr[PrimId]].unsafe_dangling(),
        instances=Ptr[Instance].unsafe_dangling(),
        spectral=null_spectral_handle(),
        measured_brdfs=Ptr[MeasuredBRDF].unsafe_dangling(),
        gi_pending=gi_pending, gi_io=gi_reservoir_io_null(),
        paths_base=Ptr[PathState].unsafe_dangling(), has_glass=True, glossy_sms=True,
        bvh4=BVH4.none(),
        suppress_tasks=Ptr[SuppressTask].unsafe_dangling(),
        gsms_queue=Ptr[UInt8].unsafe_dangling(),
        n_mediums=0, mediums=Ptr[Medium].unsafe_dangling(),
        medium_ifaces=Ptr[MediumInterface].unsafe_dangling(),
        grids=Ptr[Grid].unsafe_dangling(), nvdb_grids=Ptr[NvdbGrid].unsafe_dangling(),
        filter_glossy=Float32(0), clamp=SIMD[DType.float32, 2](0), cycles=SIMD[DType.int32, 4](0),
        xe=xe_scene_none(), dbg=DebugSwitches.none(),
        motion=MotionTable.none(),
    )
