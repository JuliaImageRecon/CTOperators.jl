"""
    AbstractProjector{T,G<:AbstractProjectionGeometry} <: AbstractCTOperator{T}

Supertype of the projectors of this package: operators between an image on a grid (a
`GridGeometry` of Tomograms.jl) and projection data of a geometry of type `G` (stored with its
arrays on the device).

Interface:

* `projection_geometry(op)::G`, `image_geometry(op)::GridGeometry`
* `similar_projector(op, geometry)`: the same kind of projector, with the same image geometry and
  options, for another geometry (used by `subset` and `adapt`); a projector that stores a ray mask
  also accepts the keyword `raymask` (default `ray_mask(op)`)
* the methods of [`AbstractCTOperator`](@ref)
"""
abstract type AbstractProjector{T,G<:AbstractProjectionGeometry} <: AbstractCTOperator{T} end

"""
    image_geometry(op)

The grid of the image of `op`, a 2D or 3D `GridGeometry` of Tomograms.jl, as given when `op` was
built.
"""
function image_geometry end

"""
    similar_projector(op::AbstractProjector, geometry; raymask=ray_mask(op))

A projector of the same kind and with the same image geometry and options as `op`, for `geometry`.
The keyword `raymask` exists only for projectors that store a ray mask. If `op` holds a buffer (see
[`LaunchConfig`](@ref)), the new projector uses the same one where it fits, so the two must not be applied by several
tasks at once.
"""
function similar_projector end

"""
    forward!(y, op::AbstractCTOperator, x)

Forward projection of the image `x` (of size `imagesize(op)`) into `y` (of size `datasize(op)`),
overwriting `y`. Implemented by every operator; users call `mul!(y, op, x)` or `op * x`.
"""
function forward! end

"""
    backward!(x, op::AbstractCTOperator, y)

Back projection (the adjoint) of the projection data `y` into the image `x`, overwriting `x`.
Implemented by every operator; users call `mul!(x, adjoint(op), y)` or `adjoint(op) * y`.
"""
function backward! end

"""
    imagesize(op)

Size of the operator's input: the image for a projector (2D or 3D, as its image grid), the
projection data for its adjoint.
"""
function imagesize end

## AbstractCTOperator: interface through forward!, backward!, imagesize, datasize

Base.eltype(::AbstractCTOperator{T}) where {T} = T
Base.size(op::AbstractCTOperator) = (prod(datasize(op)), prod(imagesize(op)))
Base.size(op::AbstractCTOperator, d::Integer) = d <= 2 ? size(op)[d] : 1

"""
    AdjointCTOperator(op)

The adjoint (back projection) of `op`, created by `adjoint(op)`; applying it calls
`backward!(x, op, y)`.
"""
struct AdjointCTOperator{T,O<:AbstractCTOperator{T}} <: AbstractCTOperator{T}
  parent::O
end

LinearAlgebra.adjoint(op::AbstractCTOperator) = AdjointCTOperator(op)
LinearAlgebra.adjoint(a::AdjointCTOperator) = a.parent
LinearAlgebra.transpose(op::AbstractCTOperator) = adjoint(op)   # real operators
Base.parent(a::AdjointCTOperator) = a.parent

imagesize(a::AdjointCTOperator) = datasize(a.parent)
datasize(a::AdjointCTOperator) = imagesize(a.parent)
KA.get_backend(a::AdjointCTOperator) = KA.get_backend(a.parent)
forward!(x, a::AdjointCTOperator, y) = backward!(x, a.parent, y)
backward!(y, a::AdjointCTOperator, x) = forward!(y, a.parent, x)

# Shaped arrays and flat vectors (RegularizedLeastSquares works on vectors) both work. `apply!`
# (masks.jl) applies the operator with its masks.
function LinearAlgebra.mul!(y::AbstractArray, op::AbstractCTOperator, x::AbstractArray)
  check_length(x, imagesize(op), "input")
  check_length(y, datasize(op), "output")
  apply!(reshape(y, datasize(op)), op, reshape(x, imagesize(op)))
  y
end

# 5-argument mul!, y = alpha * op * x + beta * y, through a temporary projection (iterative solvers
# use it only for start values)
function LinearAlgebra.mul!(y::AbstractArray, op::AbstractCTOperator, x::AbstractArray, alpha::Number, beta::Number)
  tmp = op * x
  y .= alpha .* reshape(tmp, size(y)) .+ beta .* y
end

function check_length(a, dims, what)
  length(a) == prod(dims) ||
    throw(DimensionMismatch("$what has $(length(a)) elements, the operator expects $(prod(dims)) $dims"))
end

# op * x: the output on the operator's device; a vector for a vector input, else shaped
function Base.:*(op::AbstractCTOperator, x::AbstractArray)
  y = KA.allocate(KA.get_backend(op), eltype(op), datasize(op))
  mul!(y, op, x)
  x isa AbstractVector ? vec(y) : y
end

"""
    rowsums(op::AbstractCTOperator)

`op * ones`: for projectors the length of each ray inside the image (exactly for Siddon's method,
approximately for Joseph's). A normalization of SART/SIRT-type methods.
"""
function rowsums(op::AbstractCTOperator)
  x = KA.ones(KA.get_backend(op), eltype(op), imagesize(op)...)
  op * x
end

"""
    colsums(op::AbstractCTOperator)

`adjoint(op) * ones`, the column sums of the system matrix: for every voxel the summed weights of all
data elements (the sensitivity image of OS-EM). A normalization of SART/SIRT/OS-EM-type methods.
"""
colsums(op::AbstractCTOperator) = rowsums(adjoint(op))

## AbstractProjector: through the geometry

datasize(op::AbstractProjector) = datasize(projection_geometry(op))
imagesize(op::AbstractProjector) = size(image_geometry(op))
KA.get_backend(op::AbstractProjector) = KA.get_backend(storage_array(projection_geometry(op)))

"""
    subset(op::AbstractProjector, views)

The projector of the views `views` of `op` (detector geometries, also with several rays per cell;
a vector or range of view indices), for ordered-subset methods. It shares the image geometry and options with `op`, and the
views of its ray mask, and the buffer if `op` holds one (see [`LaunchConfig`](@ref)): then `op` and its subsets must
not be applied by several tasks at once.
"""
function subset(op::AbstractProjector{T,<:Union{AbstractDetectorGeometry,CellSampled}}, views) where {T}
  g = subset(projection_geometry(op), views)
  rays = ray_mask(op)
  isnothing(rays) ? similar_projector(op, g) : similar_projector(op, g; raymask=Array(rays)[:, :, views])
end

"""
    subset_blocks(op::AbstractProjector, nsubsets; mode=:interleaved) -> (ops, rows)

The projectors of `nsubsets` subsets of the views of `op` (detector geometries, also with several rays per
cell) and, for each, the indices of its data in `vec(op * x)`: the blocks of rows of ordered-subset methods.
With LinearOperatorCollection.jl, `RowBlockOp(subset_blocks(op, 10)...)` stacks them into one operator, e.g.
for the keyword `blocks` of the OS-SART solver of RegularizedLeastSquares.jl:
`createLinearSolver(OSSART, op; blocks=RowBlockOp(subset_blocks(op, 10)...))`.

`mode=:interleaved` takes every `nsubsets`-th view, so that consecutive subsets see the object from
different directions; `:contiguous` takes consecutive views, whose data indices are ranges (no
copies of the data). Interleaved views are farther apart, so that the rays that run together on a GPU
share fewer voxels and the forward projection takes longer. The index vectors live on the device of the
projector.
"""
function subset_blocks(op::AbstractProjector{T,<:Union{AbstractDetectorGeometry,CellSampled}}, nsubsets::Integer;
                       mode::Symbol=:interleaved) where {T}
  nv = nviews(projection_geometry(op))
  n = clamp(nsubsets, 1, nv)
  views = if mode == :interleaved
    [k:n:nv for k in 1:n]
  elseif mode == :contiguous
    [(div((k - 1) * nv, n) + 1):div(k * nv, n) for k in 1:n]
  else
    throw(ArgumentError("mode must be :interleaved or :contiguous, got :$mode"))
  end
  cells = prod(detectorsize(projection_geometry(op)))
  [subset(op, v) for v in views], [data_rows(op, v, cells) for v in views]
end

# the indices of the data of the views v in the flat data of op: a range for consecutive views,
# else an index vector on the device of op
function data_rows(op, v, cells)
  if step(v) == 1
    return ((first(v) - 1) * cells + 1):(last(v) * cells)
  end
  I = last(v) * cells <= typemax(Int32) ? Int32 : Int64
  idx = I[(k - 1) * cells + j for k in v for j in 1:cells]
  copyto!(KA.allocate(KA.get_backend(op), I, length(idx)), idx)
end

Adapt.adapt_structure(to, op::AbstractProjector) = similar_projector(op, adapt(to, projection_geometry(op)))

"""
    device_geometry(geometry, T, storage)

`geometry` with its arrays in element type `T` on the device of `storage`, an array type such as
`Array` or `CuArray` (or a concrete one such as `CuArray{Float32}`). Projector constructors call it
with their keywords `eltype` and `storage`. Any floating-point type is accepted; below `Float32` the
ray coordinates lose precision (see [Choose the Precision](@ref)).
"""
device_geometry(geometry, ::Type{T}, storage) where {T} = adapt(storage isa UnionAll ? storage{T} : storage, geometry)

include("masks.jl")
# how the projections run: the options, the order of the rays, and the ways by blocks and by voxels
include("launch/config.jl")
include("launch/rayorder.jl")
include("launch/buffer.jl")
include("launch/columns.jl")
include("launch/level.jl")
include("launch/blocks.jl")
# the projectors
include("siddon/siddon.jl")
include("joseph/joseph.jl")
include("distancedriven/distancedriven.jl")

# The projectors whose forward projection has one thread per ray or detector cell, all but the voxel-driven one, and
# their launch (launch/rayorder.jl): on GPUs the tile `launch_tile(op)` for detector geometries, one tile per
# workgroup; on the CPU and for ray lists data order. Each of them has a method of `launch_tile`: the tile chosen
# for its geometry when it was built (`default_tile`).
# (KA.GPU is no help: since KernelAbstractions 0.10 it is the same as KA.Backend, the CPU included)
const RayProjector = Union{SiddonProjector,JosephProjector,DistanceDrivenProjector}
launch_layout(op::RayProjector, geometry, backend) =
  backend isa KA.CPU || !(geometry isa Union{AbstractDetectorGeometry,CellSampled}) ? () : launch_tile(op)
launch_workgroupsize(::RayProjector, layout) = nothing
launch_workgroupsize(::RayProjector, layout::Union{NTuple{2,Int},NTuple{3,Int}}) = prod(layout)

# a copy made with `adapt` has its own buffer, so that each task can have one
Adapt.adapt_structure(to, op::RayProjector) =
  similar_projector(op, adapt(to, projection_geometry(op)); buffer=nothing)

include("voxeldriven/voxeldriven.jl")
include("launch/tune.jl")
include("sampled.jl")
