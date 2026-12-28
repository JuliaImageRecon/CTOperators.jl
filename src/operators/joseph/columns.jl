# The back projection by voxels for Joseph's method (see operators/launch/columns.jl).
#
# A ray whose principal axis is x meets the center plane of layer i at alpha = (i - px) / dx (accordingly for
# y). There it lies at the transverse position q and, for detector row v, at a height that is evenly spaced
# over the rows. Joseph's weight of voxel (i, j, l) is the length of the ray per layer times
# hat(q - j) hat(height - l) with hat(t) = max(0, 1 - |t|). So for every column of rays that passes the voxels
# in the plane, a thread visits the rows between neighboring voxel centers along z, and splits each value
# between the two voxels.
#
# The weights are those of kernels.jl: both back projections agree up to rounding.

@inline function joseph_column(acc::NTuple{K,T}, rays, column, x::T, y, z, data) where {K,T}
  weight, alpha = joseph_plane(rays.px, rays.py, column, x, y)
  weight > 0 || return acc
  # the row index at which the rays are at height h: t(h) = level + ((h - pz) / alpha - dz) / dv
  spacing = alpha * rays.dv                        # of the rows, in voxels
  dt = one(T) / spacing
  t = muladd(z - one(T) - rays.pz, dt, column.level - column.dz / rays.dv)
  (t > data.nv || t + (K + 1) * dt < 0) && return acc      # no row at the height of these voxels
  # Neighboring intervals must share the same number as their border: with borders rounded differently, a row
  # exactly at a voxel center would be lost or counted twice.
  borders = ntuple(m -> muladd(T(m - 1), dt, t), Val(K + 2))
  shares = ntuple(m -> split_rows(data, borders[m], borders[m+1], spacing), Val(K + 1))
  ntuple(m -> muladd(weight, shares[m][2] + shares[m+1][1], acc[m]), Val(K))
end

# The weight of voxel (x, y) in the plane, negative if the ray does not pass it, and alpha where the ray meets the center
# plane of the layer of the voxel along the principal axis (ties: x, as principal_axis)
@inline function joseph_plane(px, py, d, x::T, y) where {T}
  along_x = abs(d.dx) >= abs(d.dy)
  inv = ifelse(along_x, d.invx, d.invy)
  alpha = ifelse(along_x, x - px, y - py) * inv
  distance = ifelse(along_x, muladd(alpha, d.dy, py) - y, muladd(alpha, d.dx, px) - x)
  (one(T) - abs(distance)) * abs(inv), alpha
end

# The weights for level rays (launch/level.jl)
@inline plane_weight(::typeof(joseph_column), ray, x, y) = joseph_plane(ray.px, ray.py, ray, x, y)[1]
@inline slice_weight(::typeof(joseph_column), z::T, height) where {T} = one(T) - abs(z - height)

# The rows between two voxel centers, at the row indices t and tnext: the sums for the lower and the upper voxel
@inline function split_rows(data, t::T, tnext, spacing) where {T}
  row, stop = first_row(data, t), first_row(data, tnext)
  lower, upper = zero(T), zero(T)
  while row < stop
    f = (row - t) * spacing
    value = @inbounds data[row]
    lower = muladd(one(T) - f, value, lower)
    upper = muladd(f, value, upper)
    row += one(Int32)
  end
  lower, upper
end
