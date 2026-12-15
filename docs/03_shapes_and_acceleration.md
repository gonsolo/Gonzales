# Shapes and Acceleration

A renderer spends most of its time answering one question: does this ray
hit anything? Gonzales supports triangle meshes, spheres, curves and
displaced surfaces, but the key to performance is the acceleration structure
that avoids testing every shape.

## Shape Types

Triangle meshes are the dominant primitive. Each mesh stores its vertices,
face indices, vertex indices, UVs and shading normals as flat pointer-based
arrays in `TriangleMesh` (`scene/shapes/primitives.mojo`). Its first fields:

```mojo
struct TriangleMesh(TrivialRegisterPassable):
    var points: Pointer[Float32, MutUntrackedOrigin]
    var faceIndices: Pointer[Int32, MutUntrackedOrigin]
    var vertexIndices: Pointer[Int32, MutUntrackedOrigin]
    var uvs: Pointer[Float32, MutUntrackedOrigin]   # nullable; stride 2 floats per vertex
```

The remaining fields hold octahedrally encoded normals, the alpha cut-out
mask, per-triangle materials, a compact quad layout and the displacement
data. This flat layout is GPU-friendly: all mesh data lives in contiguous
host-or-device memory with no pointer-chasing through object hierarchies.

PLY meshes are loaded in `scene/shapes/ply.mojo` and converted to the same
`TriangleMesh` representation. pbrt's `disk`, `bilinearmesh` and `loopsubdiv`
shapes are tessellated into meshes by the parser.

The other primitives are:

- **Spheres**, intersected analytically. They are not in the BVH; a separate
  loop (`test_spheres`) tests them.
- **Curves** (hair and fur), stored as cubic B-spline segments without
  tessellation (`curves.mojo`).
- **Shape displacement** of a triangle mesh, traced without tessellation with
  RMIP (`displacement.mojo`).
- **Catmull-Clark patches**, traced as bicubic Bezier patches (`patches.mojo`),
  and Ptex-displaced subdivision surfaces (`displaced_patches.mojo`).

Object instances place one template many times, and a moving instance
carries pbrt's animated transform (`motion.mojo`).

## The Bounding Volume Hierarchy

The BVH (`scene/accel/bvh.mojo`) is a binary tree where each 32-byte
`BVH2Node` stores an axis-aligned bounding box. The builder runs on the host,
splits along the axis on which the primitive centroids spread furthest, and
uses a binned Surface Area Heuristic (SAH, 12 bins) to choose the split that
minimizes the expected traversal cost. A leaf holds at most four primitives by
default. Large ranges are built in parallel.

Instancing uses two levels: each template has its own bottom-level BVH, and
the top level holds the instances.

On the CPU the top-level tree is collapsed into a 4-wide BVH (`BVH4`), whose
boxes are tested four at a time. The GPU kernels traverse the binary tree.
`GONZALES_WIDE_BVH=1` gives quad templates and the instance tree wide
quantised nodes. `gpu_bvh.mojo` contains an H-PLOC builder that runs on the
GPU; scene trees are currently built on the host.

## Traversal

Traversal is the innermost loop of the renderer. Gonzales uses iterative
traversal with a fixed-size stack. The same Mojo functions are compiled for
CPU and GPU; `comptime if is_gpu()` picks what differs between them. In
outline, for the binary tree:

```mojo
var stack = Array[Int32, 64](uninitialized=True)
var to_visit = 0
var current = 0
while True:
    if is_leaf(current):
        intersect_primitives(current)        # may shorten t_hit
    else:
        var left = current + 1               # the left child follows its parent
        var right = right_child(current)
        # test both boxes; enter the nearer one, push the farther one
        ...
        if any_child_hit:
            continue
    if to_visit == 0:
        break
    to_visit -= 1
    current = Int(stack[to_visit])
```

The key optimization is **directional ordering**: the nearer child is visited
first, maximizing early exits. The fixed-size stack avoids heap allocation
per ray.

## Hardware Ray Tracing

With `--rt-hardware` the wavefront GPU renderer hands intersection to the ray
tracing hardware. On NVIDIA it drives the RT cores from a CUDA kernel, on
acceleration structures written by gonzales's own builder
(`rt_build.mojo`, `rtcore.mojo`, see `docs/rtcore/NOTES.md`); curves next to
the RT cores are clustered into their own fibre-aligned BVHs
(`curve_bvh.mojo`) or handed to OptiX (`optixcurves.mojo`). On Intel Arc it
uses Level Zero's ray-tracing extension and ray queries (`xert.mojo`), with
curves and displaced surfaces as procedural primitives. A Vulkan ray-query
backend (`--vulkan-rt`) also exists.

## PrimId Dispatch

Each leaf primitive is identified by a `PrimId` struct: two 64-bit indices, a
material index, an instance index and a type byte. Traversal dispatches on the
type (`PrimKind`): triangle, area-light triangle, curve, displaced triangle,
patch, or the leaf that holds the instances.
