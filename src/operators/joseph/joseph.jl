"""
    JosephProjector(image::GridGeometry, geometry; imagemask=nothing, eltype=Float32, storage=Array,
                    launch=nothing, raymask=nothing)

Projector with Joseph's method (Joseph 1982): the image is interpolated bilinearly within each
layer of voxels perpendicular to the axis the ray runs most along (its principal axis), and the
line integral is the sum over the layers of the interpolated value times the length of the ray in
the layer. Compared with [`SiddonProjector`](@ref):

* the image model is smooth, so the projection changes continuously when a ray moves;
* for one parallel-beam view at 17° with cells as wide as the voxels, the rays cover the voxels more
  evenly (see [Joseph's Method](@ref)); at exactly 45° both methods give the same weights (Joseph
  1982);
* the projection is exact for images that are linear functions of the position rather than for
  voxel images.

Works with every [`AbstractProjectionGeometry`](@ref). The back projection is the exact adjoint. On GPUs, for
most cone beams whose detector columns run along `z` and images of several layers, it runs one thread per 16
voxels instead of one per ray, which is faster (see [Back Projection by Voxels](@ref)). The forward
projection of large images on GPUs goes by blocks of the image (see [Forward Projection by Blocks](@ref)). For both, the projector holds a buffer (`buffersize` of [`LaunchConfig`](@ref)); it must then not
be applied by several tasks at once.

Outside the volume the image is zero; across the ray it fades to zero up to half a voxel beyond
the faces of the volume. If a segment starts or ends inside the volume, only the part of the end
layer it actually crosses is counted.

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
op = JosephProjector(image, geometry)
x = rand(Float32, 128, 128, 64)
y = op * x                 # forward projection, size (256, 128, 360)
z = adjoint(op) * y        # back projection
```

# References
* P. M. Joseph, "An improved algorithm for reprojecting rays through pixel images", IEEE
  Transactions on Medical Imaging 1(3), 192–196, 1982.
"""
struct JosephProjector{T,G<:AbstractProjectionGeometry{T},B<:KA.Backend,I<:GridGeometry,L<:Union{Nothing,LaunchConfig},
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

function JosephProjector(image::GridGeometry, geometry::AbstractProjectionGeometry; imagemask=nothing,
                         eltype::Type{T}=Float32, storage=Array, launch::Union{Nothing,LaunchConfig,Symbol}=nothing,
                         raymask=nothing) where {T<:AbstractFloat}
  config = tuned_launch(JosephProjector, launch, image, geometry; eltype=T, storage, imagemask, raymask)
  joseph_projector(image, device_geometry(geometry, T, storage), config, imagemask, raymask)
end

JosephProjector(image::GridGeometry, geometry; kwargs...) =
  JosephProjector(image, projection_geometry(geometry); kwargs...)

# from a geometry already in the operator's element type and on its device; for images of one layer
# the rays of a CellSampled geometry stay in the image plane
function joseph_projector(image::GridGeometry, geometry::AbstractProjectionGeometry{T}, launch, imagemask,
                          raymask; buffer=nothing) where {T}
  check_ray_layout(launch, "JosephProjector")
  g = one_layer(image) ? in_plane(geometry) : geometry
  backend = KA.get_backend(storage_array(g))
  grid = VoxelGrid{T}(image, imagemask)
  masks = ProjectorMasks(image, g, imagemask, raymask)
  tables = column_tables(launch, "JosephProjector", g, grid)
  blocks = image_blocks(launch, g, grid, masks.rays, ray_axes, crosses_slices_or_large)
  buffer = work_buffer(buffer, T, backend, blocks, tables)
  JosephProjector(image, grid, g, backend, launch, masks, default_tile(g, grid), tables, blocks, buffer)
end

projection_geometry(op::JosephProjector) = op.geometry
image_geometry(op::JosephProjector) = op.image
similar_projector(op::JosephProjector, geometry::AbstractProjectionGeometry; raymask=ray_mask(op), buffer=op.buffer) =
  joseph_projector(op.image, geometry, op.launch, image_mask(op), raymask; buffer)
projector_masks(op::JosephProjector) = op.masks
launch_tile(op::JosephProjector) = op.tile
handles_raymask(::JosephProjector) = true
KA.get_backend(op::JosephProjector) = op.backend

forward!(y, op::JosephProjector, x) =
  uses_blocks(op.blocks, y, eltype(op)) ? project_blocks!(joseph_ray, y, op, x, op.blocks) :
  launch_rays!(joseph_forward_kernel!, op, y, vec(x))

function backward!(x, op::JosephProjector, y)
  fill!(x, zero(eltype(x)))
  if isnothing(op.tables)
    launch_rays!(joseph_backward_kernel!, op, vec(x), y)
  else
    gather_columns!(joseph_column, x, op, y, op.tables)
  end
  x
end

include("kernels.jl")
include("columns.jl")
