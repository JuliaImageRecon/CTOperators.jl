# Back projection by voxels for cone beams whose detector columns run along z: one thread per K voxels
# along z collects the rays that pass them, so no two threads write to the same voxel and no atomic
# operations are needed. All rays of a detector column have the same path in x and y, only their heights
# differ, so what a thread finds out about a column serves all its voxels. The idea to back project cone
# beams column by column over the voxels is from RadonKA.jl
# (https://github.com/roflmaostc/RadonKA.jl, MIT license); the code here is our own.
#
# This file has what does not depend on the projection method: which geometries qualify
# (`column_reach`), the tables of the rays (`ViewRays`, `ColumnRays`), the buffers, the loop over batches of
# views and the kernel. What a voxel gets from the rays of a detector column is next to the projectors
# (`siddon_column` in siddon/columns.jl, `joseph_column` in joseph/columns.jl).

# The rays of one view in voxel coordinates (`to_index`): the source p and the height step dv > 0 of the rays
# from one row to the next, over their length. Rows are numbered 0:nv-1 upwards in voxel coordinates; if the
# detector columns run downwards, that is against the order of the data: row r is the data row
# first + r * step (0-based).
struct ViewRays{T}
  px::T
  py::T
  pz::T
  dv::T
  first::Int32
  step::Int32
end

# The rays of one detector column of a view: their direction (dx, dy) in the plane and its inverses, and the
# height step dz of the ray of row `level`, the one closest to horizontal. The ray of row r has the step
# dz + (r - level) dv. Counted from this row, the steps of the nearly horizontal rays are as exact as in the
# forward projection: for a ray along a boundary between slices, rounding decides on which side it lies, and
# both projections have to decide the same.
struct ColumnRays{T}
  dx::T
  dy::T
  invx::T
  invy::T
  dz::T
  level::T
end

# Ray k of every detector cell of a `CellSampled` geometry whose points are the same in all cells of a view.
# These rays are those of the unsampled geometry with the detector shifted, so they form columns, too.
struct ColumnSample{G<:CellSampled}
  cells::G
  k::Int
end

Adapt.adapt_structure(to, s::ColumnSample) = ColumnSample(adapt(to, s.cells), s.k)
detectorsize(s::ColumnSample) = detectorsize(s.cells)
nviews(s::ColumnSample) = nviews(s.cells)

@inline sample_offset(g::CellSampled, view, k) = subray_offset(g, (1, 1, view, full_view(g.views, view)), k)

@inline function cell_ray(s::ColumnSample, cu, cv, view)
  du, dv = sample_offset(s.cells, view, s.k)
  cell_ray(s.cells.geometry, cu + du, cv + dv, view)
end

@inline function project_point(s::ColumnSample, p, view)
  h = project_point(s.cells.geometry, p, view)
  du, dv = sample_offset(s.cells, view, s.k)
  DetectorHit(h.cu - du, h.cv - dv, h.density, h.magnification, h.rowsize, h.ok)
end

# The geometries of one ray per cell that a back projection by voxels sums over
column_samples(g::Union{ConeBeam,ArcConeBeam,ParallelBeam}) = (g,)
column_samples(g::CellSampled) = [ColumnSample(g, k) for k in 1:nsubrays(g)]

# the weight of the rays of a sample, normalized over the rays of a cell as in `trace_element`
@inline sample_weight(g::Union{ConeBeam,ArcConeBeam,ParallelBeam}, view, ::Type{T}) where {T} = one(T)
@inline function sample_weight(s::ColumnSample, view, ::Type{T}) where {T}
  cell = (1, 1, view, full_view(s.cells.views, view))
  total = zero(T)
  for k in 1:nsubrays(s.cells)
    total += T(cell_weight(s.cells, cell, k))
  end
  T(cell_weight(s.cells, cell, s.k)) / total
end

# the heights of the source and of a step of one row, in a geometry with detector columns along z
@inline source_height(g::Union{ConeBeam,ArcConeBeam}, view) = @inbounds g.source[3, view]
@inline source_height(g::ParallelBeam, view) = @inbounds g.center[3, view]
@inline row_height(g::Union{ConeBeam,ArcConeBeam,ParallelBeam}, view) = @inbounds g.v[3, view]
@inline source_height(s::ColumnSample, view) = source_height(s.cells.geometry, view)
@inline row_height(s::ColumnSample, view) = row_height(s.cells.geometry, view)

@inline height_step(rays::ViewRays, column::ColumnRays, row) = muladd(row - column.level, rays.dv, column.dz)

"""
    ColumnTables

What the back projection by voxels needs for batches of `nviews` views: the tables of the rays, `columns` per detector
column and view and `views` per view, and `reach` from [`CTOperators.column_reach`](@ref). The buffer of the projector
holds the projection data of a batch, of size `dims`, times the lengths of the rays and, with several rays per cell, their
normalized weights (0 for masked rays), in the order of the data. The many voxels on a ray read its value, so the
weighting is done once, ahead.
"""
struct ColumnTables{T,C<:AbstractMatrix{ColumnRays{T}},V<:AbstractVector{ViewRays{T}}}
  columns::C
  views::V
  dims::NTuple{3,Int}
  nviews::Int
  reach::T
end

function ColumnTables(geometry::AbstractProjectionGeometry{T}, reach, launch) where {T}
  backend = KA.get_backend(storage_array(geometry))
  nu, nv = detectorsize(geometry)
  n = clamp(batch_length(launch, 16, nu * nv, T), 1, max(nviews(geometry), 1))
  ColumnTables(KA.allocate(backend, ColumnRays{T}, nu, n), KA.allocate(backend, ViewRays{T}, n), (nu, nv, n), n,
               T(reach))
end

buffer_length(tables::ColumnTables) = prod(tables.dims)

# The tables of a projector for the back projection by voxels, or `nothing` if it back projects
# by rays: by the option `backprojection` of `launch`, the device and the geometry. `within` is the distance
# in voxels within which the method gives weight to a ray, at most 1. In images of one layer a thread has only
# one voxel per path, so :auto takes voxels there only for level rays (benchmark/README.md).
function column_tables(launch, name, geometry, grid; within=1)
  config = isnothing(launch) ? LaunchConfig() : launch
  on_cpu = KA.get_backend(storage_array(geometry)) isa KA.CPU
  config.backprojection === :rays && return nothing
  auto = config.backprojection === :auto
  auto && on_cpu && return nothing
  reach = column_reach(geometry, grid)
  if !isnothing(reach)
    level_rays(geometry, grid) && return LevelTables(geometry, grid, within * reach, launch)
    return auto && grid.dims[3] == 1 ? nothing : ColumnTables(geometry, within * reach, launch)
  end
  auto ||
    throw(ArgumentError("$name: backprojection=:voxels needs a ParallelBeam with rays perpendicular to z, or a " *
                        "ConeBeam or ArcConeBeam with the image between source and detector and rays that run " *
                        "mostly across z; and detector columns along z, and the same points in every cell"))
  nothing
end

"""
    column_reach(geometry, grid::VoxelGrid) -> Union{Nothing,Float64}

Whether the back projection by voxels works for `geometry` and the image `grid`, and how far around a
voxel it has to look: the rays that pass a point `p` of the image within one voxel along `x` or `y`
have detector positions within `reach * magnification` cells of the projection of `p`
([`CTOperators.project_point`](@ref)). `nothing` if it does not work. It needs a [`ConeBeam`](@ref),
[`ArcConeBeam`](@ref) or [`ParallelBeam`](@ref), also with several rays per cell at points that are the same in all
cells of a view ([`CTOperators.varies_per_cell`](@ref)), and, in every view, detector columns along `z` and rows
perpendicular to `z`, up to the rounding of the voxel coordinates. The rays of a parallel beam must be perpendicular
to `z`, too. For the others,

* the image lies between the source and the detector, more than two voxels away from the source,
* the rays advance at least as many voxels along `x` or `y` as along `z`.
"""
column_reach(geometry, grid::VoxelGrid; margin=0.0) = nothing

function column_reach(geometry::CellSampled, grid::VoxelGrid)
  varies_per_cell(geometry.points) && return nothing
  host = adapt(Array, geometry)
  offsets = [sample_offset(host, view, k) for view in 1:nviews(host), k in 1:nsubrays(host)]
  column_reach(geometry.geometry, grid; margin=maximum(o -> Float64(max(abs(o[1]), abs(o[2]))), offsets; init=0.0))
end

# `margin`: how far the rays end beyond the centers of the cells, in cells
function column_reach(geometry::Union{ConeBeam{T},ArcConeBeam{T}}, grid::VoxelGrid; margin=0.0) where {T}
  g = adapt(Array{Float64}, geometry)
  deltas = abs.(Float64.(grid.deltas))
  first, steps = Float64.(grid.first), Float64.(grid.deltas)
  corners = [first[1:2] .+ (SVector(q...) .- 1) .* steps[1:2]
             for q in Iterators.product((grid.lo[1], grid.hi[1]), (grid.lo[2], grid.hi[2]))]
  voxel = max(deltas[1], deltas[2])
  tolerance = eps(T) * maximum(grid.dims)          # rounding of a voxel coordinate
  reach = 0.0
  for k in 1:nviews(g)
    r = view_reach(g, k, corners, voxel, deltas, tolerance, margin)
    isnothing(r) && return nothing
    reach = max(reach, r)
  end
  reach
end

function column_reach(geometry::ParallelBeam{T}, grid::VoxelGrid; margin=0.0) where {T}
  g = adapt(Array{Float64}, geometry)
  deltas = abs.(Float64.(grid.deltas))
  voxel, tolerance = max(deltas[1], deltas[2]), eps(T) * maximum(grid.dims)
  extent = hypot(grid.dims[1] * deltas[1], grid.dims[2] * deltas[2])
  reach = 0.0
  for k in 1:nviews(g)
    e, u, v = column(g.direction, k), column(g.u, k), column(g.v, k)
    upright = g.nv == 1 || (max(abs(v[1]) / deltas[1], abs(v[2]) / deltas[2]) * g.nv <= tolerance && !iszero(v[3]))
    level = abs(u[3]) / deltas[3] * g.nu <= tolerance && abs(e[3]) / norm(e) * extent / deltas[3] <= tolerance
    across = abs(u[1] * e[2] - u[2] * e[1]) / norm(e)            # the distance of neighboring columns of rays
    upright && level && across > 0 || return nothing
    reach = max(reach, 1.05 * voxel / across)
  end
  reach
end

function view_reach(g, k, corners, voxel, deltas, tolerance, margin)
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
  for iu in 1:g.nu, du in (-margin, margin), iv in (1 - margin, g.nv + margin)
    a, b = cell_ray(g, iu + du, iv, k)
    d = abs.(b - a) ./ deltas
    max(d[1], d[2]) >= d[3] * (1 + 1e-4) || return nothing
  end
  # A step of one voxel across a ray at the distance r from the source turns the ray by at most
  # voxel / (r - voxel); on a flat detector the position changes by 1 / cos of its angle to the normal more.
  # The margin of 5 % covers rounding; rays that are looked at in vain cost little.
  near = nearest / (nearest - voxel)
  1.05 * (obliqueness(g, k, source, detector, margin) + voxel / (nearest - voxel)) * near * voxel / norm(across)
end

# the distance of the image point at d from the source, to compare with that of the detector
image_distance(::ConeBeam, d, normal) = dot(d, normal)
image_distance(::ArcConeBeam, d, normal) = norm(d)

# the largest 1 / cos of the angle between a ray and the normal of the detector in the plane
obliqueness(::ArcConeBeam, k, source, detector, margin) = 1.0
obliqueness(g::ConeBeam, k, source, detector, margin) =
  maximum(iu -> norm(cell_ray(g, iu, 1.0, k)[2][SVector(1, 2)] - source), (1 - margin, g.nu + margin)) / detector

# Fills the tables of the views k0 .+ (1:na)
@kernel inbounds = true function column_rays_kernel!(columns, views, grid::VoxelGrid{T}, g, k0) where {T}
  iu, a = @index(Global, NTuple)
  nv = Int32(detectorsize(g)[2])
  dv = row_height(g, k0 + a) / grid.deltas[3]
  first, step = dv > 0 ? (Int32(0), Int32(1)) : (nv - Int32(1), Int32(-1))
  s, d = column_ray(grid, g, iu, first, k0 + a)
  level = clamp(round(-d[3] / abs(dv)), zero(T), T(nv - 1))
  s, d = column_ray(grid, g, iu, first + unsafe_trunc(Int32, level) * step, k0 + a)
  columns[iu, a] = ColumnRays(d[1], d[2], inverse(d[1]), inverse(d[2]), d[3], level)
  if iu == 1
    p = map(off_upper_face, to_index(grid, s), SVector(grid.dims))
    views[a] = ViewRays(p[1], p[2], p[3], abs(dv), first, step)
  end
end

# A ray along the upper face of the image belongs to the last voxel, as in the forward projection: its coordinate
# p = n + 1/2 is moved into this voxel by rounding.
@inline off_upper_face(p::T, n) where {T} = p == T(n) + T(0.5) ? prevfloat(p) : p

# the source and the direction in voxel coordinates of the ray to the data row `row` (0-based)
@inline function column_ray(grid::VoxelGrid{T}, g, iu, row, k) where {T}
  s, b = cell_ray(g, T(iu), T(row + 1), k)
  s, (b - s) ./ grid.deltas
end

# Fills the weighted data of the views k0 .+ (1:na)
@kernel inbounds = true function weighted_data_kernel!(weighted, @Const(y), g, raymask, k0)
  iu, iv, a = @index(Global, NTuple)
  T = eltype(weighted)
  nu, nv = detectorsize(g)
  i = iu + nu * (iv - 1 + nv * (k0 + a - 1))
  s, b = cell_ray(g, T(iu), T(iv), k0 + a)
  weighted[iu, iv, a] = is_masked(raymask, i) ? zero(T) : T(y[i]) * norm(b - s) * sample_weight(g, k0 + a, T)
end

# launch(kernel, workgroupsize): the kernel with this workgroup size, or with the one of the configuration, if given
function column_launcher(op)
  backend = KA.get_backend(op)
  given = isnothing(op.launch) ? nothing : op.launch.workgroupsize
  small = backend isa KA.CPU || KA.KernelInterface.max_work_group_size(backend) < 64
  (kernel, wg) -> isnothing(given) ? (small ? kernel(backend) : kernel(backend, wg)) : kernel(backend, given)
end

# The back projection by voxels, for the voxels of the bounding box of the image mask.
# `add_column(acc, rays, column, x, y, z, data)` is the method: it adds to `acc` what the K voxels (x, y, z),
# (x, y, z + 1), ... get from the rays of one detector column, except for the lengths of the rays, which are
# in the data (a `ColumnData`).
function gather_columns!(add_column, x, op, y, tables::ColumnTables)
  g = projection_geometry(op)
  nrays(g) == 0 && return x
  first, n = voxel_box(op.grid)
  K = n[3] == 1 ? 1 : 16                           # voxels per thread
  range = (Int(n[1]), Int(n[2]), cld(Int(n[3]), K))
  prod(range) == 0 && return x
  image = reshape(x, Int.(op.grid.dims))
  launch = column_launcher(op)
  tabulate!, weight! = launch(column_rays_kernel!, 64), launch(weighted_data_kernel!, 64)
  gather! = launch(gather_columns_kernel!, (8, 8, 1))
  (; columns, views, reach) = tables
  weighted_data = buffer_array(op.buffer, tables.dims...)
  nu, nv = detectorsize(g)
  for sample in column_samples(g), k0 in 0:tables.nviews:nviews(g)-1
    na = min(tables.nviews, nviews(g) - k0)
    tabulate!(columns, views, op.grid, sample, k0; ndrange=(nu, na))
    weight!(weighted_data, y, sample, ray_mask(op), k0; ndrange=(nu, nv, na))
    gather!(image, weighted_data, columns, views, op.grid, sample, (first, n), reach, Int32(k0), Int32(na), Val(K),
            add_column; ndrange=range)
  end
  x
end

# Adds the views k0 .+ (1:na) to the image; box = (first voxel, numbers of voxels)
@kernel inbounds = true function gather_columns_kernel!(x, @Const(weighted_data), @Const(columns), @Const(views),
                                                        grid::VoxelGrid{T}, g, box, reach, k0, na, ::Val{K},
                                                        add_column) where {T,K}
  jx, jy, jz = @index(Global, NTuple)
  first, n = box
  ix, iy = first[1] + jx - 1, first[2] + jy - 1
  iz = first[3] + (jz - 1) * K                     # the lowest of the K voxels
  acc = visit_columns(add_column, ntuple(_ -> zero(T), Val(K)), weighted_data, columns, views, grid, g, ix, iy, iz,
                      reach, k0, na)
  for m in 1:K
    if (jz - 1) * K + m <= n[3]
      x[ix, iy, iz+m-1] += acc[m]
    end
  end
end

@inline function visit_columns(add_column, acc::NTuple{K,T}, weighted_data, columns, views, grid::VoxelGrid{T}, g,
                               ix, iy, iz, reach, k0, na) where {K,T}
  nu, nv = Int32.(detectorsize(g))
  unit = one(Int32)
  x, y, z = T(ix), T(iy), T(iz)
  wx = grid.first[1] + (x - 1) * grid.deltas[1]
  wy = grid.first[2] + (y - 1) * grid.deltas[2]
  for a in unit:na
    rays, height = @inbounds(views[a]), source_height(g, k0 + a)
    # the detector columns whose rays can pass the voxels
    hit = project_point(g, SVector(wx, wy, height), k0 + a)
    r = reach * hit.magnification
    first = unsafe_trunc(Int32, ceil(clamp(hit.cu - r, one(T), T(nu + 1))))
    last = unsafe_trunc(Int32, floor(clamp(hit.cu + r, zero(T), T(nu))))
    for iu in first:last
      data = ColumnData(weighted_data, iu + nu * (rays.first + nv * (a - unit)), nu * rays.step, nv)
      acc = add_column(acc, rays, @inbounds(columns[iu, a]), x, y, z, data)
    end
  end
  acc
end

# The weighted data of one detector column, data[row] for the rows 0:nv-1 upwards
struct ColumnData{A}
  values::A
  base::Int32      # index of row 0
  stride::Int32
  nv::Int32
end
Base.@propagate_inbounds Base.getindex(data::ColumnData, row) = data.values[data.base+data.stride*row]

# the first row (0-based) at or above the row index t, within 0:nv
@inline first_row(data::ColumnData, t::T) where {T} = unsafe_trunc(Int32, ceil(clamp(t, zero(T), T(data.nv))))
