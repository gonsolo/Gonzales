from std.collections import List, Array
from std.ffi import external_call
from gonzales.core.geometry import Resolution
from gonzales.core.sampling import ThinLens
from gonzales.scene.appearance.materials import Material
from gonzales.scene.shapes.primitives import TriangleMesh, PrimId, Sphere
from gonzales.scene.appearance.media import Medium, MediumInterface
from gonzales.scene.appearance.lights import AreaLight, DistantLight, PointLight, InfiniteLight
from gonzales.scene.accel.bvh import BVH2Node, BVH4, SceneView
from gonzales.scene.shapes.curves import CurveBvh

# ── Scene IR ──────────────────────────────────────────────────────────────────
#
# `Scene` is the stable intermediate representation between the parser and the
# renderer — analogous to LLVM IR. It owns all scene data via `List[T]` fields
# (auto-freed when it goes out of scope) and exposes raw pointers only at FFI
# call sites via `.unsafe_ptr()`.
#
# Public API:
#   from gonzales.scene import Scene
#   from gonzales.parsing import parse_pbrt
#   var scene = parse_pbrt("my_scene.pbrt")
#   var film  = render(scene, RenderOptions(...))

# ── Camera / film settings ────────────────────────────────────────────────────

@fieldwise_init
struct FilmSettings(Copyable, Movable):
    var width:      Int32
    var height:     Int32
    var iso:        Float32
    var max_comp:   Float32
    var filename:   String
    var filter_sigma:     Float32
    var filter_support_x: Float32
    var filter_support_y: Float32
    var filter_norm_x:    Float32
    var filter_norm_y:    Float32
    var filter_weight:    Float32
    var filter_type:      Int32

@fieldwise_init
struct CameraSettings(Copyable, Movable):
    var raster_to_camera: Array[Float32, 16]  # column-major 4×4
    var camera_to_world:  Array[Float32, 16]  # column-major 4×4
    var fov_degrees:      Float32

@fieldwise_init
struct SamplerSettings(Copyable, Movable):
    var samples_per_pixel: Int32
    var log2_spp:          Int32
    var n_base4_digits:    Int32
    var max_depth:         Int32
    var rng_seed:          UInt64

# ── Scene ─────────────────────────────────────────────────────────────────────

struct Scene(Movable):
    """The parsed scene: owns all geometry, materials, lights, and settings.

    This is the IR layer between the parser and the renderer. Create it with
    `parse_pbrt(path)`. Pass it to `render(scene, opts)` or `gpu_render(...)`.
    All memory is automatically released when `Scene` goes out of scope.
    """

    var camera:  CameraSettings
    var film:    FilmSettings
    var sampler: SamplerSettings

    # Geometry
    var materials:    List[Material]
    var meshes:       List[TriangleMesh]   # wire format kept for GPU upload
    var bvh_nodes:    List[BVH2Node]
    var prim_ids:     List[PrimId]

    # Per-mesh geometry arrays (parallel to `meshes`)
    var mesh_points: List[List[Float32]]     # 4 floats per vertex (xyz + pad)
    var mesh_vis:    List[List[Int64]]       # vertex indices (flat)
    var mesh_fis:    List[List[Int64]]       # face indices (flat)
    var mesh_uvs:    List[List[Float32]]     # UV coords (2 floats per vertex)

    # Lights
    var area_lights:     List[AreaLight]
    var distant_lights:  List[DistantLight]
    var point_lights:    List[PointLight]
    var infinite_lights: List[InfiniteLight]
    var spheres:         List[Sphere]

    # Media
    var mediums:      List[Medium]
    var medium_ifaces: List[MediumInterface]

    # Textures (file paths, loaded on demand by the renderer)
    var tex_filenames: List[String]

    fn __init__(out self,
        camera: CameraSettings,
        film: FilmSettings,
        sampler: SamplerSettings,
        materials: List[Material],
        meshes: List[TriangleMesh],
        bvh_nodes: List[BVH2Node],
        prim_ids: List[PrimId],
        mesh_points: List[List[Float32]],
        mesh_vis: List[List[Int64]],
        mesh_fis: List[List[Int64]],
        mesh_uvs: List[List[Float32]],
        area_lights: List[AreaLight],
        distant_lights: List[DistantLight],
        point_lights: List[PointLight],
        infinite_lights: List[InfiniteLight],
        spheres: List[Sphere],
        mediums: List[Medium],
        medium_ifaces: List[MediumInterface],
        tex_filenames: List[String],
    ):
        self.camera  = camera^
        self.film    = film^
        self.sampler = sampler^
        self.materials    = materials^
        self.meshes       = meshes^
        self.bvh_nodes    = bvh_nodes^
        self.prim_ids     = prim_ids^
        self.mesh_points  = mesh_points^
        self.mesh_vis     = mesh_vis^
        self.mesh_fis     = mesh_fis^
        self.mesh_uvs     = mesh_uvs^
        self.area_lights  = area_lights^
        self.distant_lights  = distant_lights^
        self.point_lights    = point_lights^
        self.infinite_lights = infinite_lights^
        self.spheres      = spheres^
        self.mediums      = mediums^
        self.medium_ifaces = medium_ifaces^
        self.tex_filenames = tex_filenames^

    fn __del__(owned self):
        # InfiniteLight has OIIO-managed pixel data that needs explicit free.
        for i in range(len(self.infinite_lights)):
            var il = self.infinite_lights[i]
            if Int(il.cdf_ptr) != 0:
                il.cdf_ptr.unsafe_free()
            _ = external_call["free_texture_rgb", Int32,
                Pointer[Float32, MutUntrackedOrigin]](il.pixels_ptr)
        # All List[T] fields are freed automatically after __del__ body.

    fn n_pixels(self) -> Int:
        """Convenience: total pixel count."""
        return Resolution(self.film.width, self.film.height).pixel_count()

    fn scene_descriptor(self) -> SceneView:
        """Build the CPU-renderer scene handle (raw pointers into our Lists).
        Valid only while `self` is live.
        """
        return SceneView(
            bvh2Nodes         = self.bvh_nodes.unsafe_ptr(),
            primIds           = self.prim_ids.unsafe_ptr(),
            meshes            = self.meshes.unsafe_ptr(),
            meshCount         = Int64(len(self.meshes)),
            materials         = self.materials.unsafe_ptr(),
            materialCount     = Int64(len(self.materials)),
            areaLights        = self.area_lights.unsafe_ptr(),
            areaLightCount    = Int64(len(self.area_lights)),
            textures          = Pointer[Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling(),
            textureCount      = Int64(len(self.tex_filenames)),
            distantLights     = self.distant_lights.unsafe_ptr(),
            distantLightCount = Int64(len(self.distant_lights)),
            pointLights       = self.point_lights.unsafe_ptr(),
            pointLightCount   = Int64(len(self.point_lights)),
            infiniteLights    = self.infinite_lights.unsafe_ptr(),
            infiniteLightCount = Int64(len(self.infinite_lights)),
            spheres           = self.spheres.unsafe_ptr(),
            sphereCount       = Int64(len(self.spheres)),
            mediums           = self.mediums.unsafe_ptr(),
            mediumCount       = Int64(len(self.mediums)),
            mediumInterfaces  = self.medium_ifaces.unsafe_ptr(),
            mediumIfaceCount  = Int64(len(self.medium_ifaces)),
            hasGlass          = Int32(1),
            lens              = ThinLens.pinhole(),
            filterGlossy      = Float32(0),
            clamp             = SIMD[DType.float32, 2](0),
            curveRoot         = Int32(-1),
            curveBvh          = CurveBvh.none(),
            walkNodesArr      = Pointer[Pointer[BVH2Node, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling(),
            walkPrimsArr      = Pointer[Pointer[PrimId, MutUntrackedOrigin], MutUntrackedOrigin].unsafe_dangling(),
            walkBvhOfMesh     = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
            bvh4              = BVH4.none(),
            sharedCtx         = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
        )
