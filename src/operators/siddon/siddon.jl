"""
    SiddonProjector(image::GridGeometry, geometry; imagemask=nothing, eltype=Float32, storage=Array,
                    launch=nothing, raymask=nothing)

Projector with Siddon's method: the weight of a voxel for a ray is the exact length of the ray inside the
voxel (Siddon 1985). On CPUs and in back projections by rays, the lengths are computed incrementally as in
Jacobs et al. 1998; the forward projection on GPUs goes through the image layer by layer, which is faster there
(see [Siddon's Method](@ref)). Works with every [`AbstractProjectionGeometry`](@ref). The back projection is the
adjoint, up to rounding. On GPUs, for most cone beams
whose detector columns run along `z` and images of several layers, it runs one thread per 16 voxels instead of
one per ray, which is faster (see [Back Projection by Voxels](@ref)). The forward projection
of large images on GPUs goes by blocks of the image (see [Forward Projection by Blocks](@ref)). For
both, the projector holds a buffer (`buffersize` of [`LaunchConfig`](@ref)); it must then not be applied by
several tasks at once.

Keywords:

* `eltype` is the element type of the computation and of the stored geometry.
* `storage` is the array type that selects the device (`Array`, `CuArray`, `ROCArray`, …). Image
  and projection data passed to the operator must live on that device.
* `launch` is a [`LaunchConfig`](@ref) to tune the kernel launches for a device, `:tune` to measure which one is
  fastest (see [`CTOperators.tune`](@ref)), `nothing` for the defaults of the device.
* `raymask` is `nothing` or an array with one entry per data element, of the data size
  (`raymask[u, v, view]`) or a vector, on any device: the data elements that are used (`true`). It is stored
  as `Bool` on the device of the operator. Masked data elements give 0 in the forward projection and
  contribute nothing to the back projection.

The image mask `imagemask` (`nothing`, or an array of the image size on any device, e.g. the
circular field of view) selects the voxels: voxels outside count as 0 in the forward projection and get 0 in the back
projection, and the rays are only traced through the bounding box of the image mask. See [Use Masks](@ref).

# Example

```julia
image = GridGeometry((128, 128, 64); center=(0, 0, 0))   # Tomograms.jl
geometry = circular_cone_beam(; angles=range(0, 2pi, 361)[1:360], dso=500, dsd=1000,
                              nu=256, nv=128, du=1, dv=1)
op = SiddonProjector(image, geometry)
x = rand(Float32, 128, 128, 64)
y = op * x                 # forward projection, size (256, 128, 360)
z = adjoint(op) * y        # back projection
```

# References
* R. L. Siddon, "Fast calculation of the exact radiological path for a three-dimensional CT array",
  Medical Physics 12(2), 252–255, 1985.
* F. Jacobs, E. Sundermann, B. De Sutter, M. Christiaens, I. Lemahieu, "A fast algorithm to
  calculate the exact radiological path through a pixel or voxel space", J. Comput. Inf.
  Technol. 6(1), 89–94, 1998.
"""
struct SiddonProjector{T,G<:AbstractProjectionGeometry{T},B<:KA.Backend,I<:GridGeometry,L<:Union{Nothing,LaunchConfig},
                       M<:ProjectorMasks,V<:VoxelGrid{T},C<:Union{Nothing,ColumnTables{T},LevelTables{T}},
                       D<:Union{Nothing,ImageBlocks},A<:Union{Nothing,AbstractVector{T}}} <: AbstractProjector{T,G}
  image::I
  grid::V
  geometry::G
  backend::B
  launch::L
  masks::M
  tile::NTuple{3,Int}   # see launch_tile
  tables::C             # of the back projection by voxels, `nothing` if it goes by rays
  blocks::D             # of the forward projection by blocks, `nothing` if it goes over whole rays
  buffer::A             # for both, `nothing` if it has neither; shared with its subsets
end

function SiddonProjector(image::GridGeometry, geometry::AbstractProjectionGeometry; imagemask=nothing,
                         eltype::Type{T}=Float32, storage=Array, launch::Union{Nothing,LaunchConfig,Symbol}=nothing,
                         raymask=nothing) where {T<:AbstractFloat}
  config = tuned_launch(SiddonProjector, launch, image, geometry; eltype=T, storage, imagemask, raymask)
  siddon_projector(image, device_geometry(geometry, T, storage), config, imagemask, raymask)
end

SiddonProjector(image::GridGeometry, geometry; kwargs...) =
  SiddonProjector(image, projection_geometry(geometry); kwargs...)

# from a geometry already in the operator's element type and on its device; for images of one layer
# the rays of a CellSampled geometry stay in the image plane
function siddon_projector(image::GridGeometry, geometry::AbstractProjectionGeometry{T}, launch, imagemask,
                          raymask; buffer=nothing) where {T}
  check_ray_layout(launch, "SiddonProjector")
  g = one_layer(image) ? in_plane(geometry) : geometry
  backend = KA.get_backend(storage_array(g))
  grid = VoxelGrid{T}(image, imagemask)
  masks = ProjectorMasks(image, g, imagemask, raymask)
  # a ray that passes a voxel is at most half a diagonal, 0.71 voxels, away from its center
  tables = column_tables(launch, "SiddonProjector", g, grid; within=0.72)
  blocks = image_blocks(launch, g, grid, masks.rays, ray_axes, crosses_slices)
  buffer = work_buffer(buffer, T, backend, blocks, tables)
  SiddonProjector(image, grid, g, backend, launch, masks, default_tile(g, grid), tables, blocks, buffer)
end

projection_geometry(op::SiddonProjector) = op.geometry
image_geometry(op::SiddonProjector) = op.image
similar_projector(op::SiddonProjector, geometry::AbstractProjectionGeometry; raymask=ray_mask(op), buffer=op.buffer) =
  siddon_projector(op.image, geometry, op.launch, image_mask(op), raymask; buffer)
projector_masks(op::SiddonProjector) = op.masks
launch_tile(op::SiddonProjector) = op.tile
handles_raymask(::SiddonProjector) = true
KA.get_backend(op::SiddonProjector) = op.backend

forward!(y, op::SiddonProjector, x) =
  uses_blocks(op.blocks, y, eltype(op)) ? project_blocks!(siddon_layers_ray, y, op, x, op.blocks) :
  launch_rays!(siddon_forward_kernel!, op, y, vec(x), forward_segment(op.backend))

function backward!(x, op::SiddonProjector, y)
  fill!(x, zero(eltype(x)))
  if isnothing(op.tables)
    launch_rays!(siddon_backward_kernel!, op, vec(x), y)
  else
    gather_columns!(siddon_column, x, op, y, op.tables)
  end
  x
end

include("kernels.jl")
include("layers.jl")
include("columns.jl")
