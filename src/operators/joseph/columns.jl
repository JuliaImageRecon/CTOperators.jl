# The back projection by voxels for Joseph's method (see operators/columns.jl).
#
# A ray whose principal axis is x meets the center plane of layer i at alpha = (i - px) / dx (accordingly for
# y). There it lies at the transverse position q and, for detector row v, at the height
# pz + alpha (dz + v dv): evenly spaced over the rows. Joseph's weight of voxel (i, j, l) is the length of
# the ray per layer times hat(q - j) hat(height - l) with hat(t) = max(0, 1 - |t|). So for every column of
# rays that passes the voxels in the plane, a thread visits the rows between neighboring voxel centers
# along z, and splits each value between the two voxels.
#
# The weights are those of kernels.jl: both back projections agree up to rounding.

@kernel inbounds = true function joseph_columns_kernel!(x, @Const(weighted_data), @Const(columns), @Const(views),
                                                        grid::VoxelGrid{T}, g, box, reach, k0, na,
                                                        ::Val{K}) where {T,K}
  jx, jy, jz = @index(Global, NTuple)
  first, n = box
  ix, iy = first[1] + jx - 1, first[2] + jy - 1
  iz = first[3] + (jz - 1) * K                     # the lowest of the K voxels
  acc = joseph_columns(ntuple(_ -> zero(T), Val(K)), weighted_data, columns, views, grid, g, ix, iy, iz, reach, k0, na)
  for m in 1:K
    if (jz - 1) * K + m <= n[3]
      x[ix, iy, iz+m-1] += acc[m]
    end
  end
end

@inline function joseph_columns(acc::NTuple{K,T}, weighted_data, columns, views, grid::VoxelGrid{T}, g, ix, iy, iz,
                                reach, k0, na) where {K,T}
  nu, nv = Int32.(detectorsize(g))
  unit = one(Int32)
  x, y, z = T(ix), T(iy), T(iz)
  wx = grid.first[1] + (x - 1) * grid.deltas[1]
  wy = grid.first[2] + (y - 1) * grid.deltas[2]
  for a in unit:na
    @inbounds rays, height = views[a], g.source[3, k0+a]
    # the detector columns that can pass within one voxel
    hit = project_point(g, SVector(wx, wy, height), k0 + a)
    r = reach * hit.magnification
    first = unsafe_trunc(Int32, ceil(clamp(hit.cu - r, one(T), T(nu + 1))))
    last = unsafe_trunc(Int32, floor(clamp(hit.cu + r, zero(T), T(nu))))
    for iu in first:last
      c = @inbounds columns[iu, a]
      # the center plane of the layer of the voxels along the principal axis (ties: x, as principal_axis)
      along_x = abs(c.dx) >= abs(c.dy)
      inv = ifelse(along_x, c.invx, c.invy)
      alpha = ifelse(along_x, x - rays.px, y - rays.py) * inv
      distance = ifelse(along_x, muladd(alpha, c.dy, rays.py) - y, muladd(alpha, c.dx, rays.px) - x)
      weight = one(T) - abs(distance)
      if weight > 0
        base = iu + nu * (rays.first + nv * (a - unit))      # of row 0
        acc = add_rows(acc, weighted_data, base, nu * rays.step, nv, z, alpha, weight * abs(inv), rays)
      end
    end
  end
  acc
end

# Adds the rows of a detector column at the ray parameter alpha to the K voxels from height z on. The row index
# t(h) = (h - pz) / (alpha dv) - dz / dv is where the rays are at height h.
@inline function add_rows(acc::NTuple{K,T}, weighted_data, base, stride, nv, z::T, alpha, weight, rays) where {K,T}
  spacing = alpha * rays.dv                        # of the rows, in voxels
  dt = one(T) / spacing
  t = (z - one(T) - rays.pz) * dt - rays.dz / rays.dv
  (t > nv || t + (K + 1) * dt < 0) && return acc   # no row at the height of these voxels
  # Neighboring intervals must share the same number as their border: with borders rounded differently, a row
  # exactly at a voxel center would be lost or counted twice.
  borders = ntuple(m -> muladd(T(m - 1), dt, t), Val(K + 2))
  shares = ntuple(m -> split_rows(weighted_data, base, stride, nv, borders[m], borders[m+1], spacing), Val(K + 1))
  ntuple(m -> muladd(weight, shares[m][2] + shares[m+1][1], acc[m]), Val(K))
end

# The rows between two voxel centers, at the row indices t and tnext: the sums for the lower and the upper voxel
@inline function split_rows(weighted_data, base, stride, nv, t::T, tnext, spacing) where {T}
  row = unsafe_trunc(Int32, ceil(clamp(t, zero(T), T(nv))))
  stop = unsafe_trunc(Int32, ceil(clamp(tnext, zero(T), T(nv))))
  lower, upper = zero(T), zero(T)
  while row < stop
    f = (row - t) * spacing
    value = @inbounds weighted_data[base+stride*row]
    lower = muladd(one(T) - f, value, lower)
    upper = muladd(f, value, upper)
    row += one(Int32)
  end
  lower, upper
end
