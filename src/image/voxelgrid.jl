"""
    VoxelGrid{T}(image::GridGeometry, mask=nothing)
    VoxelGrid{T,I}(image::GridGeometry, mask=nothing)

The voxel grid of an image grid in the form the kernels use: three dimensions (a 2D grid becomes a
volume with `nz = 1` and voxel size 1 along `z`, centered at `z = 0`), element type `T`. `first` is
the world coordinate of the center of voxel `(1, 1, 1)`; voxel `(i, j, k)` has its center at
`first + ((i, j, k) .- 1) .* deltas`. The index axes of `image` must run along the axes of its
space, each in either direction; an axis that runs against its axis of the space (a direction
column `-e_d`) gives a negative entry of `deltas`.

`lo` and `hi` are the corners of the bounding box of `mask` (the smallest box containing its `true`
voxels), in voxel coordinates (see [`to_index`](@ref CTOperators.to_index)): `[1/2, n + 1/2]` per
dimension without a mask. Projectors clip their rays to this box (Joseph widens it by half a voxel
across the ray, for the interpolation), so that they do not traverse voxels that the mask sets to
zero.

`I` is the integer type of the voxel indices in the kernels: `Int32` if the indices fit, `Int64` for
larger images (see [`index_type`](@ref CTOperators.index_type)).

Lengths are those of `image`, in the unit of the projection geometry.
"""
struct VoxelGrid{T,I<:Integer}
  dims::NTuple{3,I}
  deltas::SVector{3,T}
  first::SVector{3,T}
  lo::SVector{3,T}
  hi::SVector{3,T}
end

"""
    index_type(dims) -> Type

The integer type for voxel indices of an image of size `dims`: `Int32` if the index arithmetic of the
kernels fits, otherwise `Int64`. Linear indices that are used lie in `1:prod(dims)`, and the step
counter of a ray stays below `sum(dims) + 3`.
"""
index_type(dims) = prod(Int128.(dims)) + sum(Int128.(dims)) + 3 <= typemax(Int32) ? Int32 : Int64

VoxelGrid{T}(dims::NTuple{3,Integer}, deltas::SVector{3,T}, first::SVector{3,T}, lo, hi) where {T} =
  VoxelGrid{T,index_type(dims)}(dims, deltas, first, lo, hi)

# the whole volume as the box
function VoxelGrid{T}(dims::NTuple{3,Integer}, deltas::SVector{3,T}, first::SVector{3,T}) where {T}
  half = T(1 // 2)
  VoxelGrid{T}(dims, deltas, first, SVector(half, half, half), SVector(map(n -> T(n) + half, dims)))
end

VoxelGrid{T}(image::GridGeometry, mask=nothing) where {T<:AbstractFloat} =
  VoxelGrid{T,index_type(grid_dims(image))}(image, mask)

grid_dims(image::GridGeometry) = ntuple(d -> d <= ndims(image) ? size(image, d) : 1, 3)

function VoxelGrid{T,I}(image::GridGeometry{N,W}, mask=nothing) where {T<:AbstractFloat,I,N,W}
  check_image_grid(image)
  D = Tomograms.direction(image)
  deltas = SVector(ntuple(d -> d <= N ? T(spacing(image)[d] * D[d, d]) : one(T), 3))
  first = SVector(ntuple(d -> d <= N ? T(Tomograms.origin(image)[d]) : zero(T), 3))
  lo, hi = isnothing(mask) ? (SVector{3,T}(1, 1, 1) .- T(1 // 2), SVector{3,T}(grid_dims(image)) .+ T(1 // 2)) :
                             mask_box(Array{Bool}(Array(mask)), T)
  VoxelGrid{T,I}(grid_dims(image), deltas, first, lo, hi)
end

"""
    check_image_grid(image::GridGeometry)

Throws an `ArgumentError` unless `image` is a grid the projectors take: 2D or 3D, a full grid of its
space (not a slice of a volume), with index axes along the axes of the space (direction columns
`±e_d`), and a positive spacing along every index axis. The projectors do not use the voxel size;
along an axis with one voxel, where the spacing alone sets the extent they use, it must equal the
spacing.
"""
function check_image_grid(image::GridGeometry{N,W}) where {N,W}
  N in (2, 3) || throw(ArgumentError("only 2D and 3D image grids are supported, got $(N)D"))
  W == N || throw(ArgumentError("the image grid must be a full grid of its space, got a $(N)D grid in a $(W)D space"))
  D = Tomograms.direction(image)
  all(i -> all(j -> i == j ? abs(D[i, j]) == 1 : D[i, j] == 0, 1:N), 1:N) ||
    throw(ArgumentError("the index axes of the image grid must run along the axes of its space (direction columns " *
                        "±e_d); resample a rotated image onto such a grid"))
  all(>(0), spacing(image)) ||
    throw(ArgumentError("the projectors need a positive spacing along every index axis of the image grid, got " *
                        "$(Tuple(spacing(image)))"))
  all(d -> voxelsize(image)[d] == spacing(image)[d], findall(==(1), size(image))) ||
    throw(ArgumentError("along an axis with one voxel the projectors need a voxel size equal to the spacing, got " *
                        "spacing $(Tuple(spacing(image))) and voxel size $(Tuple(voxelsize(image)))"))
  nothing
end

# The box around the true voxels of a mask, in voxel coordinates (3D; a 2D mask covers z in
# [1/2, 3/2]). An empty mask gives lo > hi: rays miss it.
function mask_box(mask::AbstractArray{Bool,D}, ::Type{T}) where {D,T}
  half = T(1 // 2)
  lo, hi = ones(T, 3) .- half, ones(T, 3) .+ half
  for d in 1:D
    hits = findall(vec(any(mask; dims=Tuple(e for e in 1:D if e != d))))
    if isempty(hits)
      return SVector{3,T}(1, 1, 1), SVector{3,T}(0, 0, 0)
    end
    lo[d], hi[d] = first(hits) - half, last(hits) + half
  end
  SVector{3,T}(lo), SVector{3,T}(hi)
end


Base.size(g::VoxelGrid) = Int.(g.dims)
Base.eltype(::VoxelGrid{T}) where {T} = T

"""
    bounds(g::VoxelGrid) -> (lo, hi)

Corners of the box covered by the voxels (outer faces, not centers), `lo .<= hi`.
"""
function bounds(g::VoxelGrid)
  a = g.first .- g.deltas ./ 2
  b = g.first .+ (SVector(g.dims) .- one(eltype(g)) ./ 2) .* g.deltas
  min.(a, b), max.(a, b)
end

"""
    to_index(g::VoxelGrid, p)

Continuous voxel coordinates of the world point `p`: voxel `(i, j, k)` covers
`[i − 1/2, i + 1/2) × …`, its center has the integer coordinates `(i, j, k)`. In these coordinates
the voxels are unit cubes with positive orientation, whatever the sign of `deltas`.
"""
@inline to_index(g::VoxelGrid, p) = (p .- g.first) ./ g.deltas .+ one(eltype(g))

# the voxel containing the voxel coordinate q, clamped to 1:n, in the integer type of n
@inline voxel_index(q, n::I) where {I} = clamp(unsafe_trunc(I, floor(q + oftype(q, 0.5))), one(I), n)
