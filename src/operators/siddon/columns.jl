# The back projection by voxels for Siddon's method (see operators/launch/columns.jl).
#
# The rays of a detector column pass the voxels (i, j, .) above each other on the same interval [a0, a1] of
# alpha. On it, the ray of a row rises or falls by |dz| (a1 - a0) around its height in the middle. Siddon's
# weight of a voxel is the length of the part of the ray between the lower and the upper face of the voxel.
# Most rays pass the interval within one voxel, which gets the whole value; the rays that cross a face are
# split there. So a thread visits, for every face, the rows that cross it, and, for every voxel, the rows
# between those of its two faces.
#
# The weights are those of kernels.jl: both back projections agree up to rounding.

@inline function siddon_column(acc::NTuple{K,T}, rays, column, x::T, y, z, data) where {K,T}
  x0, x1 = voxel_interval(x, rays.px, column.dx, column.invx)
  y0, y1 = voxel_interval(y, rays.py, column.dy, column.invy)
  a0, a1 = max(x0, y0), min(x1, y1)
  a0 < a1 || return acc
  mid, width = (a0 + a1) / 2, a1 - a0
  h = z - T(0.5) - rays.pz                         # the lowest face, above the source
  # the row index at which the rays are at a height in the middle of the interval, and its step per voxel
  dt = one(T) / (mid * rays.dv)
  t = muladd(h, dt, column.level - column.dz / rays.dv)
  # The rows that can cross a face lie within `half` of its row index: a ray at the height h + m has the slope
  # (h + m) / alpha, and that of the next row is steeper by dv. The constant covers rounding.
  half = (max(abs(h), abs(h + K)) / a0 + rays.dv) * width * dt / 2 + T(1e-3)
  (t - half > data.nv || t + K * dt + half < 0) && return acc
  faces = ntuple(m -> rows_at_face(rays, column, data, muladd(T(m - 1), dt, t), half, h + (m - 1), mid, width),
                 Val(K + 1))
  ntuple(m -> muladd(width, rows_of_voxel(data, faces[m], faces[m+1], zero(T)), acc[m]), Val(K))
end

# The weights for level rays (launch/level.jl): the length in the plane, and the slice that the ray is in
@inline function plane_weight(::typeof(siddon_column), ray, x, y)
  x0, x1 = voxel_interval(x, ray.px, ray.dx, ray.invx)
  y0, y1 = voxel_interval(y, ray.py, ray.dy, ray.invy)
  max(min(x1, y1) - max(x0, y0), zero(x))
end
@inline slice_weight(::typeof(siddon_column), z::T, height) where {T} = T(z - T(0.5) <= height < z + T(0.5))

# The interval of alpha on which p + alpha d is in voxel i; empty or everything if d = 0
@inline function voxel_interval(i::T, p, d, inv) where {T}
  lower, upper = i - T(0.5), i + T(0.5)
  iszero(d) && return lower <= p < upper ? (typemin(T), typemax(T)) : (one(T), zero(T))
  minmax((lower - p) * inv, (upper - p) * inv)
end

# The rows that can cross the face at the height h above the source, at the row index t: the first of them and
# the first one after them, and the sums of their parts below and above the face
@inline function rows_at_face(rays, column, data, t::T, half, h, mid, width) where {T}
  first, stop = first_row(data, t - half), first_row(data, t + half)
  below, above = zero(T), zero(T)
  row = first
  while row < stop
    dz = height_step(rays, column, row)
    f = share_below(muladd(-mid, dz, h), abs(dz) * width)
    value = @inbounds data[row]
    below = muladd(f, value, below)
    above = muladd(one(T) - f, value, above)
    row += one(Int32)
  end
  first, stop, below, above
end

# The part of a ray below a face that lies `distance` above the middle of the ray, for a ray that rises by
# `rise`. A level ray in the face belongs to the voxel above, as in the forward projection: the tiny number
# makes the result 0 for distance = rise = 0 and does not change other results.
@inline function share_below(distance::T, rise) where {T}
  tiny = floatmin(T)
  clamp(muladd(distance - tiny, one(T) / max(rise, tiny), T(0.5)), zero(T), one(T))
end

# The sum for the voxel between two faces: the parts of the rays at its faces and the whole rows in between.
# Rows that can cross both faces are in both sums, together with one whole value too much.
@inline function rows_of_voxel(data, lower, upper, total)
  total += lower[4] + upper[3]
  row = lower[2]
  while row < upper[1]
    total += @inbounds data[row]
    row += one(Int32)
  end
  row = upper[1]
  while row < lower[2]
    total -= @inbounds data[row]
    row += one(Int32)
  end
  total
end
