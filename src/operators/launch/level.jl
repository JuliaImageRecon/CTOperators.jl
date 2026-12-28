# Back projection by voxels for scans whose rays are all level (perpendicular to z), with detector columns along z:
# parallel beams about the z axis and the fan beams of 2D images. The height of a ray is the same along its whole path,
# so its weights are products of one along z and one in the plane:
#
# 1. The rows of the detector are combined to the slices of the image, for every detector column and view.
# 2. One thread per K voxels above each other goes through the detector columns that pass them. All its voxels have
#    the same weight in the plane, and their values are next to each other in the buffer.
#
# The method gives the two weights: `slice_weight(method, z, height)`, and `plane_weight(method, ray, x, y)`, the
# length of the ray (as a part of alpha) that belongs to voxel (x, y). They are next to the projectors
# (siddon/columns.jl, joseph/columns.jl), and their products are the weights of the forward projection.

# The path of a detector column in the plane, in voxel coordinates: a point p, the direction d and its inverses, and
# the length of d times the weight of the sample
struct PlaneRay{T}
  px::T
  py::T
  dx::T
  dy::T
  invx::T
  invy::T
  length::T
end

"""
    LevelTables

What the back projection by voxels needs for scans with level rays, for batches of `nviews` views: the path of every
detector column and view in the plane (`rays`), and `reach` from [`CTOperators.column_reach`](@ref). The buffer of the
projector holds the data of a batch, of size `dims`, with the detector rows combined to the slices of the image.
"""
struct LevelTables{T,R<:AbstractMatrix{PlaneRay{T}}}
  rays::R
  dims::NTuple{3,Int}
  nviews::Int
  reach::T
end

function LevelTables(geometry::AbstractProjectionGeometry{T}, grid, reach, launch) where {T}
  backend = KA.get_backend(storage_array(geometry))
  nu, nz = detectorsize(geometry)[1], Int(grid.dims[3])
  # a single slice of 16 views is so little work that starting the kernels takes a good part of the time
  n = clamp(batch_length(launch, nz == 1 ? 64 : 16, nu * nz, T), 1, max(nviews(geometry), 1))
  LevelTables(KA.allocate(backend, PlaneRay{T}, nu, n), (nz, nu, n), n, T(reach))
end

buffer_length(tables::LevelTables) = prod(tables.dims)

# Whether all rays are level, up to the rounding of the voxel coordinates, for geometries with a `column_reach`
level_rays(geometry::CellSampled, grid) =
  level_rays(geometry.geometry, grid) && (geometry.geometry isa ParallelBeam || iszero(sampled_height(geometry)))
level_rays(geometry::ParallelBeam, grid) = true                     # else it has no column_reach
function level_rays(geometry::Union{ConeBeam{T},ArcConeBeam{T}}, grid) where {T}
  geometry.nv == 1 || return false
  g = adapt(Array{Float64}, geometry)
  all(1:nviews(g)) do k
    a, b = cell_ray(g, 1.0, 1.0, k)
    abs(b[3] - a[3]) / abs(grid.deltas[3]) <= eps(T) * maximum(grid.dims)
  end
end

# the largest distance of the points of a cell from the middle of its height, in cells
function sampled_height(geometry)
  host = adapt(Array, geometry)
  maximum(abs(sample_offset(host, view, k)[2]) for view in 1:nviews(host), k in 1:nsubrays(host))
end

@kernel inbounds = true function plane_rays_kernel!(rays, grid::VoxelGrid{T}, g, k0) where {T}
  iu, a = @index(Global, NTuple)
  s, b = cell_ray(g, T(iu), one(T), k0 + a)
  p, d = map(off_upper_face, to_index(grid, s), SVector(grid.dims)), (b - s) ./ grid.deltas
  length = norm(b - s) * sample_weight(g, k0 + a, T)
  rays[iu, a] = PlaneRay(p[1], p[2], d[1], d[2], inverse(d[1]), inverse(d[2]), length)
end

# Combines the rows of detector column iu to slice iz
@kernel inbounds = true function rows_to_slices_kernel!(slices, @Const(y), grid::VoxelGrid{T}, g, raymask, k0,
                                                        method) where {T}
  iz, iu, a = @index(Global, NTuple)
  nu, nv = Int32.(detectorsize(g))
  height(row) = to_index(grid, cell_ray(g, T(iu), T(row), k0 + a)[1])[3]
  first, last = one(Int32), nv
  if nv > 1
    # the rows within one voxel of the slice
    step = row_height(g, k0 + a) / grid.deltas[3]
    middle, reach = 1 + (T(iz) - height(1)) / step, 1 / abs(step) + T(0.01)
    first = unsafe_trunc(Int32, ceil(clamp(middle - reach, one(T), T(nv + 1))))
    last = unsafe_trunc(Int32, floor(clamp(middle + reach, zero(T), T(nv))))
  end
  total = zero(T)
  for row in first:last
    i = iu + Int(nu) * (row - 1 + Int(nv) * (k0 + a - 1))
    weight = slice_weight(method, T(iz), off_upper_face(height(row), grid.dims[3]))
    if weight > 0 && !is_masked(raymask, i)
      total += weight * T(y[i])
    end
  end
  slices[iz, iu, a] = total
end

function gather_columns!(method, x, op, y, tables::LevelTables)
  g = projection_geometry(op)
  nrays(g) == 0 && return x
  first, n = voxel_box(op.grid)
  K = n[3] == 1 ? 1 : 16                           # voxels per thread
  range = (Int(n[1]), Int(n[2]), cld(Int(n[3]), K))
  prod(range) == 0 && return x
  image = reshape(x, Int.(op.grid.dims))
  launch = column_launcher(op)
  slices, nz, nu = buffer_array(op.buffer, tables.dims...), tables.dims[1], tables.dims[2]
  for sample in column_samples(g), k0 in 0:tables.nviews:nviews(g)-1
    na = min(tables.nviews, nviews(g) - k0)
    launch(plane_rays_kernel!, 64)(tables.rays, op.grid, sample, k0; ndrange=(nu, na))
    launch(rows_to_slices_kernel!, 64)(slices, y, op.grid, sample, ray_mask(op), k0, method; ndrange=(nz, nu, na))
    launch(gather_level_kernel!, (8, 8, 1))(image, slices, tables.rays, op.grid, sample, (first, n), tables.reach,
                                            Int32(k0), Int32(na), Val(K), method; ndrange=range)
  end
  x
end

# Adds the views k0 .+ (1:na) to the image; box = (first voxel, numbers of voxels)
@kernel inbounds = true function gather_level_kernel!(x, @Const(slices), @Const(rays), grid::VoxelGrid{T}, g, box,
                                                      reach, k0, na, ::Val{K}, method) where {T,K}
  jx, jy, jz = @index(Global, NTuple)
  first, n = box
  ix, iy, iz = first[1] + jx - 1, first[2] + jy - 1, first[3] + (jz - 1) * K
  acc = visit_level(ntuple(_ -> zero(T), Val(K)), slices, rays, grid, g, ix, iy, iz, reach, k0, na, method)
  for m in 1:K
    if (jz - 1) * K + m <= n[3]
      x[ix, iy, iz+m-1] += acc[m]
    end
  end
end

@inline function visit_level(acc::NTuple{K,T}, slices, rays, grid::VoxelGrid{T}, g, ix, iy, iz, reach, k0, na,
                             method) where {K,T}
  nu, nz = Int32(detectorsize(g)[1]), Int32(size(slices, 1))
  x, y = T(ix), T(iy)
  wx = grid.first[1] + (x - 1) * grid.deltas[1]
  wy = grid.first[2] + (y - 1) * grid.deltas[2]
  for a in one(Int32):na
    hit = project_point(g, SVector(wx, wy, source_height(g, k0 + a)), k0 + a)
    r = reach * hit.magnification
    first = unsafe_trunc(Int32, ceil(clamp(hit.cu - r, one(T), T(nu + 1))))
    last = unsafe_trunc(Int32, floor(clamp(hit.cu + r, zero(T), T(nu))))
    for iu in first:last
      ray = @inbounds rays[iu, a]
      weight = plane_weight(method, ray, x, y) * ray.length
      if weight > 0
        base = Int32(iz) - one(Int32) + nz * (iu - one(Int32) + nu * (a - one(Int32)))
        top = nz * (iu + nu * (a - one(Int32)))        # of this column: the last thread of a stack may reach beyond it
        acc = add_slices(acc, weight, slices, base, top)
      end
    end
  end
  acc
end

# adds the slices base .+ (1:K), up to `top`, times `weight`
@inline add_slices(acc::NTuple{K}, weight, slices, base, top) where {K} =
  ntuple(m -> muladd(weight, @inbounds(slices[min(base + Int32(m), top)]), acc[m]), Val(K))
