"""
    DistanceDrivenProjector(image::GridGeometry, geometry; imagemask=nothing, eltype=Float32, storage=Array,
                            launch=nothing, raymask=nothing)

Projector with the distance-driven method (De Man & Basu 2004), which integrates over the detector
cells instead of following single rays. Per view the image is cut into layers perpendicular to the
principal axis of the view, the axis along which the view's central ray (from the source through the
detector center) advances most. In every layer, the edge rays through the midpoints of the four
edges of a detector cell span a rectangle, the cell's footprint; the cell measures the mean of the
image over the footprint times the length per layer of its ray, summed over the layers. The
footprints of neighboring cells share their edges and cover each layer without gaps. The back
projection is the exact adjoint. See [Distance-Driven Method](@ref) and [System Matrix](@ref).

Works with detector geometries ([`AbstractDetectorGeometry`](@ref): [`ConeBeam`](@ref),
[`ArcConeBeam`](@ref), [`ParallelBeam`](@ref)), not with ray lists, which have no detector cells,
nor with detector sampling ([`sampled`](@ref)): the footprint already covers the whole cell. For a 2D image the
footprint extends only within the image plane.

Keywords:

* `eltype` is the element type of the computation and of the stored geometry.
* `storage` is the array type that selects the device (`Array`, `CuArray`, `ROCArray`, …). Image
  and projection data passed to the operator must live on that device.
* `launch` is a [`LaunchConfig`](@ref) to tune the kernel launches for a device, `:tune` to measure which one is
  fastest (see [`CTOperators.tune`](@ref)), `nothing` for the defaults of the device.
* `raymask` is `nothing` or an array with one entry per data element (detector cell and view), of the data size
  (`raymask[u, v, view]`) or a vector, on any device: the cells that are used (`true`). It is stored
  as `Bool` on the device of the operator. Masked data elements give 0 in the forward projection and
  contribute nothing to the back projection.

The image mask `imagemask` (`nothing`, or an array of the image size on any device, e.g. the
circular field of view) selects the voxels: voxels outside count as 0 in the forward projection and get 0 in the back
projection, and the layers are limited to the bounding box of the image mask. See [Use Masks](@ref).

# Example

```julia
image = GridGeometry((128, 128, 64); center=(0, 0, 0))   # Tomograms.jl
geometry = circular_cone_beam(; angles=range(0, 2pi, 361)[1:360], dso=500, dsd=1000,
                              nu=256, nv=128, du=1, dv=1)
op = DistanceDrivenProjector(image, geometry)
x = rand(Float32, 128, 128, 64)
y = op * x                 # forward projection, size (256, 128, 360)
z = adjoint(op) * y        # back projection
```

# References
* B. De Man, S. Basu, "Distance-driven projection and backprojection in three dimensions", Physics
  in Medicine and Biology 49(11), 2463–2475, 2004.
* R. Liu, L. Fu, B. De Man, H. Yu, "GPU-based branchless distance-driven projection and
  backprojection", IEEE Transactions on Computational Imaging 3(4), 617–632, 2017.
"""
struct DistanceDrivenProjector{T,G<:AbstractDetectorGeometry{T},B<:KA.Backend,I<:GridGeometry,
                               L<:Union{Nothing,LaunchConfig},M<:ProjectorMasks,V<:VoxelGrid{T},
                               D<:Union{Nothing,ImageBlocks},A<:Union{Nothing,AbstractVector{T}}} <: AbstractProjector{T,G}
  image::I
  grid::V
  geometry::G
  backend::B
  launch::L
  masks::M
  tile::NTuple{3,Int}   # see launch_tile
  blocks::D             # of the forward projection by blocks, `nothing` if it goes over whole rays
  buffer::A             # for the blocks, `nothing` without them; shared with its subsets
end

function DistanceDrivenProjector(image::GridGeometry, geometry::AbstractDetectorGeometry; imagemask=nothing,
                                 eltype::Type{T}=Float32, storage=Array, launch::Union{Nothing,LaunchConfig,Symbol}=nothing,
                                 raymask=nothing) where {T<:AbstractFloat}
  config = tuned_launch(DistanceDrivenProjector, launch, image, geometry; eltype=T, storage, imagemask, raymask)
  distance_driven_projector(image, device_geometry(geometry, T, storage), config, imagemask, raymask)
end

DistanceDrivenProjector(image::GridGeometry, geometry::CellSampled; kwargs...) =
  throw(ArgumentError("DistanceDrivenProjector integrates over the whole detector cell; it takes no detector sampling"))

DistanceDrivenProjector(image::GridGeometry, geometry::AbstractProjectionGeometry; kwargs...) =
  throw(ArgumentError("DistanceDrivenProjector needs detector cells: a ConeBeam, ArcConeBeam or ParallelBeam, " *
                      "not a $(nameof(typeof(geometry)))"))

DistanceDrivenProjector(image::GridGeometry, geometry; kwargs...) =
  DistanceDrivenProjector(image, projection_geometry(geometry); kwargs...)

# from a geometry already in the operator's element type and on its device
function distance_driven_projector(image::GridGeometry, geometry::AbstractDetectorGeometry{T}, launch, imagemask,
                                   raymask; buffer=nothing) where {T}
  check_ray_layout(launch, "DistanceDrivenProjector")
  check_backprojection(launch, "DistanceDrivenProjector", :rays)
  backend = KA.get_backend(storage_array(geometry))
  grid = VoxelGrid{T}(image, imagemask)
  masks = ProjectorMasks(image, geometry, imagemask, raymask)
  blocks = image_blocks(launch, geometry, grid, masks.rays, view_axes, crosses_slices)
  buffer = work_buffer(buffer, T, backend, blocks, nothing)
  DistanceDrivenProjector(image, grid, geometry, backend, launch, masks, default_tile(geometry, grid), blocks, buffer)
end

projection_geometry(op::DistanceDrivenProjector) = op.geometry
image_geometry(op::DistanceDrivenProjector) = op.image
similar_projector(op::DistanceDrivenProjector, geometry::AbstractDetectorGeometry; raymask=ray_mask(op),
                  buffer=op.buffer) =
  distance_driven_projector(op.image, geometry, op.launch, image_mask(op), raymask; buffer)
projector_masks(op::DistanceDrivenProjector) = op.masks
launch_tile(op::DistanceDrivenProjector) = op.tile
handles_raymask(::DistanceDrivenProjector) = true
KA.get_backend(op::DistanceDrivenProjector) = op.backend

forward!(y, op::DistanceDrivenProjector, x) =
  uses_blocks(op.blocks, y, eltype(op)) ? project_blocks!(distance_driven_ray, y, op, x, op.blocks) :
  launch_rays!(distance_driven_forward_kernel!, op, y, vec(x))

function backward!(x, op::DistanceDrivenProjector, y)
  fill!(x, zero(eltype(x)))
  launch_rays!(distance_driven_backward_kernel!, op, vec(x), y)
  x
end

include("kernels.jl")
