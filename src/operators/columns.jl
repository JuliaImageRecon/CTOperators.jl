# Back projection by voxels for cone beams whose detector columns run along z: one thread per K voxels
# along z collects the rays that pass them, so no two threads write to the same voxel and no atomic
# operations are needed. All rays of a detector column have the same path in x and y, only their heights
# differ, so what a thread finds out about a column serves all its voxels. The idea to back project cone
# beams column by column over the voxels is from RadonKA.jl
# (https://github.com/roflmaostc/RadonKA.jl, MIT license); the code here is our own.
#
# This file has what does not depend on the projection method: which geometries qualify
# (`column_reach`), the tables of the rays (`ViewRays`, `ColumnRays`), the buffers and the loop over
# batches of views. The kernels are next to the projectors (joseph/columns.jl).

# The rays of one view in voxel coordinates (`to_index`): the source p, the height step dz of the rays of
# the lowest row over their length, and the additional step dv > 0 per row. Rows are numbered 0:nv-1 upwards
# in voxel coordinates; if the detector columns run downwards, that is against the order of the data: row r is
# the data row first + r * step (0-based).
struct ViewRays{T}
  px::T
  py::T
  pz::T
  dz::T
  dv::T
  first::Int32
  step::Int32
end

# The part of the rays of one detector column of a view in the plane: direction (dx, dy), and its inverses
struct ColumnRays{T}
  dx::T
  dy::T
  invx::T
  invy::T
end

"""
    ColumnBuffers

The buffers of the back projection by voxels for up to `nviews` views: `weighted_data`, the projection
data of these views times the lengths of the rays (0 for masked rays), in the order of the data, and the
tables of the rays, `columns` per detector column and view and `views` per view. The many voxels on a ray
read its value, so the weighting is done once, ahead. `reach` is from [`CTOperators.column_reach`](@ref).
"""
struct ColumnBuffers{T,A<:AbstractArray{T,3},C<:AbstractMatrix{ColumnRays{T}},V<:AbstractVector{ViewRays{T}}}
  weighted_data::A
  columns::C
  views::V
  nviews::Int
  reach::T
end

function ColumnBuffers(geometry::AbstractDetectorGeometry{T}, reach, viewbatch) where {T}
  backend = KA.get_backend(storage_array(geometry))
  nu, nv = detectorsize(geometry)
  n = clamp(nviews(geometry), 1, viewbatch)
  ColumnBuffers(KA.allocate(backend, T, nu, nv, n), KA.allocate(backend, ColumnRays{T}, nu, n),
                KA.allocate(backend, ViewRays{T}, n), n, T(reach))
end

# The buffers a projector allocates for the back projection by voxels, or `nothing` if it back projects
# by rays: by the option `backprojection` of `launch`, the device and the geometry
function column_buffers(launch, name, geometry, grid)
  config = isnothing(launch) ? LaunchConfig() : launch
  on_cpu = KA.get_backend(storage_array(geometry)) isa KA.CPU
  config.backprojection === :rays && return nothing
  config.backprojection === :auto && on_cpu && return nothing
  reach = column_reach(geometry, grid)
  isnothing(reach) || return ColumnBuffers(geometry, reach, config.viewbatch)
  config.backprojection === :auto ||
    throw(ArgumentError("$name: backprojection=:voxels needs a ConeBeam or ArcConeBeam with detector columns " *
                        "along z, the image between source and detector, and rays that run mostly across z"))
  nothing
end

"""
    column_reach(geometry, grid::VoxelGrid) -> Union{Nothing,Float64}

Whether the back projection by voxels works for `geometry` and the image `grid`, and how far around a
voxel it has to look: the rays that pass a point `p` of the image within one voxel along `x` or `y`
have detector positions within `reach * magnification` cells of the projection of `p`
([`CTOperators.project_point`](@ref)). `nothing` if it does not work. It needs a [`ConeBeam`](@ref) or
[`ArcConeBeam`](@ref) and, in every view,

* detector columns along `z` and rows perpendicular to `z`, up to the rounding of the voxel coordinates,
* the image between the source and the detector, more than two voxels away from the source,
* rays that advance at least as many voxels along `x` or `y` as along `z`.
"""
column_reach(geometry, grid::VoxelGrid) = nothing

function column_reach(geometry::Union{ConeBeam{T},ArcConeBeam{T}}, grid::VoxelGrid) where {T}
  g = adapt(Array{Float64}, geometry)
  deltas = abs.(Float64.(grid.deltas))
  first, steps = Float64.(grid.first), Float64.(grid.deltas)
  corners = [first[1:2] .+ (SVector(q...) .- 1) .* steps[1:2]
             for q in Iterators.product((grid.lo[1], grid.hi[1]), (grid.lo[2], grid.hi[2]))]
  voxel = max(deltas[1], deltas[2])
  tolerance = eps(T) * maximum(grid.dims)          # rounding of a voxel coordinate
  reach = 0.0
  for k in 1:nviews(g)
    r = view_reach(g, k, corners, voxel, deltas, tolerance)
    isnothing(r) && return nothing
    reach = max(reach, r)
  end
  reach
end

function view_reach(g, k, corners, voxel, deltas, tolerance)
  s, c, u, v = column(g.source, k), column(g.center, k), column(g.u, k), column(g.v, k)
  upright = max(abs(v[1]) / deltas[1], abs(v[2]) / deltas[2]) * g.nv <= tolerance && !iszero(v[3])
  level = abs(u[3]) / deltas[3] * g.nu <= tolerance
  upright && level || return nothing
  # distances in the plane, from the source: of the detector along its normal, and of the image
  source, across = s[SVector(1, 2)], u[SVector(1, 2)]
  normal = SVector(-across[2], across[1]) / norm(across)
  w = dot(c[SVector(1, 2)] - source, normal)
  normal, detector = w < 0 ? (-normal, -w) : (normal, w)
  nearest = minimum(p -> dot(p - source, normal), corners)
  farthest = maximum(p -> image_distance(g, p - source, normal), corners)
  nearest > 2voxel && farthest + voxel <= detector || return nothing
  # every ray runs mostly across z
  for iu in 1:g.nu, iv in (1, g.nv)
    a, b = cell_ray(g, Float64(iu), Float64(iv), k)
    d = abs.(b - a) ./ deltas
    max(d[1], d[2]) >= d[3] * (1 + 1e-4) || return nothing
  end
  # A step of one voxel across a ray at the distance r from the source turns the ray by at most
  # voxel / (r - voxel); on a flat detector the position changes by 1 / cos of its angle to the normal more.
  # The margin of 5 % covers rounding; rays that are looked at in vain cost little.
  near = nearest / (nearest - voxel)
  1.05 * (obliqueness(g, k, source, detector) + voxel / (nearest - voxel)) * near * voxel / norm(across)
end

# the distance of the image point at d from the source, to compare with that of the detector
image_distance(::ConeBeam, d, normal) = dot(d, normal)
image_distance(::ArcConeBeam, d, normal) = norm(d)

# the largest 1 / cos of the angle between a ray and the normal of the detector in the plane
obliqueness(::ArcConeBeam, k, source, detector) = 1.0
obliqueness(g::ConeBeam, k, source, detector) =
  maximum(iu -> norm(cell_ray(g, Float64(iu), 1.0, k)[2][SVector(1, 2)] - source), (1, g.nu)) / detector

# Fills the tables of the views k0 .+ (1:na)
@kernel inbounds = true function column_rays_kernel!(columns, views, grid::VoxelGrid{T}, g, k0) where {T}
  iu, a = @index(Global, NTuple)
  s, b = cell_ray(g, T(iu), one(T), k0 + a)        # the ray to the first row
  d, dv = (b - s) ./ grid.deltas, g.v[3, k0+a] / grid.deltas[3]
  columns[iu, a] = ColumnRays(d[1], d[2], inverse(d[1]), inverse(d[2]))
  if iu == 1
    p = to_index(grid, s)
    nv = Int32(detectorsize(g)[2])
    views[a] = dv > 0 ? ViewRays(p[1], p[2], p[3], d[3], dv, Int32(0), Int32(1)) :
               ViewRays(p[1], p[2], p[3], d[3] + (nv - 1) * dv, -dv, nv - Int32(1), Int32(-1))
  end
end

# Fills the weighted data of the views k0 .+ (1:na)
@kernel inbounds = true function weighted_data_kernel!(weighted, @Const(y), g, raymask, k0)
  iu, iv, a = @index(Global, NTuple)
  T = eltype(weighted)
  nu, nv = detectorsize(g)
  i = iu + nu * (iv - 1 + nv * (k0 + a - 1))
  s, b = cell_ray(g, T(iu), T(iv), k0 + a)
  weighted[iu, iv, a] = is_masked(raymask, i) ? zero(T) : T(y[i]) * norm(b - s)
end

# The back projection by voxels: `kernel(x, weighted_data, columns, views, grid, geometry, box, reach,
# k0, na, Val(K))` adds the views k0 .+ (1:na) to the image, for the voxels of the bounding box of the image
# mask.
function gather_columns!(kernel, x, op, y, buffers::ColumnBuffers)
  g = projection_geometry(op)
  backend = KA.get_backend(op)
  nrays(g) == 0 && return x
  first, n = voxel_box(op.grid)
  K = n[3] == 1 ? 1 : 16                           # voxels per thread
  range = (Int(n[1]), Int(n[2]), cld(Int(n[3]), K))
  prod(range) == 0 && return x
  image = reshape(x, Int.(op.grid.dims))
  given = isnothing(op.launch) ? nothing : op.launch.workgroupsize
  small = backend isa KA.CPU || KA.KernelInterface.max_work_group_size(backend) < 64
  launch(k, wg) = isnothing(given) ? (small ? k(backend) : k(backend, wg)) : k(backend, given)
  tabulate!, weight! = launch(column_rays_kernel!, 64), launch(weighted_data_kernel!, 64)
  gather! = launch(kernel, (8, 8, 1))
  (; weighted_data, columns, views, reach) = buffers
  nu, nv = detectorsize(g)
  for k0 in 0:buffers.nviews:nviews(g)-1
    na = min(buffers.nviews, nviews(g) - k0)
    tabulate!(columns, views, op.grid, g, k0; ndrange=(nu, na))
    weight!(weighted_data, y, g, ray_mask(op), k0; ndrange=(nu, nv, na))
    gather!(image, weighted_data, columns, views, op.grid, g, (first, n), reach, Int32(k0), Int32(na), Val(K);
            ndrange=range)
  end
  x
end
