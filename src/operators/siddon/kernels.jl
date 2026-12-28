# Siddon's method in the incremental form of Jacobs et al. 1998; for the forward projection on GPUs see layers.jl.
# The kernels compute in continuous voxel coordinates (`to_index`): every voxel is a unit cube, voxel v
# covers [v - 1/2, v + 1/2) per dimension, the planes between voxels sit at w + 1/2 for integer w. The ray
# is p + alpha d with alpha in [amin, amax] after clipping; a step in alpha is a length alpha * len in world
# units (len = |b - a|).
#
# Per ray: the voxel of the entry point (clamped into the volume, the one float -> int conversion of
# the ray) and, from it, the next plane on each axis; then repeatedly the nearest crossing: segment
# length, step that axis's voxel index (and the linear index) by +-1. Leaving the volume on the
# stepped axis ends the ray. The planes are derived from the voxel, never computed independently
# of it: in Float32 an entry point within rounding of a plane could otherwise put voxel and plane
# counter one apart, shifting all later voxels of that axis.
# Plane crossings are computed from the plane index rather than accumulated, so rounding errors do
# not add up along the ray. Simultaneous crossings give zero-length segments.
# A ray almost parallel to a plane has a large invd and offset that cancel, so the rounded crossing can
# lie before the current position (in Float32 by far more than the length of the ray). `clamp` keeps
# alpha from going back: no segment has a negative length. The first crossing on each axis is computed
# without this cancellation; such a ray crosses no further plane of the axis within the volume.
#
# No closures in this code: a closure capturing a variable that is reassigned (the loop state) is
# boxed and the kernel no longer compiles for GPUs.

@kernel inbounds = true function siddon_forward_kernel!(y, @Const(image), grid, geometry, order, raymask, segment)
  i = ray_index(order, @index(Global, Linear))
  if i > 0
    y[i] = is_masked(raymask, i) ? zero(eltype(y)) : trace_element(segment, Gather(image), grid, geometry, i)
  end
end

@kernel inbounds = true function siddon_backward_kernel!(image, @Const(y), grid, geometry, order, raymask)
  i = ray_index(order, @index(Global, Linear))
  if i > 0 && !is_masked(raymask, i)
    v = y[i]
    if !iszero(v)
      trace_element(siddon_segment, Scatter(image, v), grid, geometry, i)
    end
  end
end

# The function that traces a ray in the forward projection: from plane to plane on CPUs, by layers of voxels
# (layers.jl) on GPUs, where this is faster. The back projection by rays always goes from plane to plane: with
# atomic additions, layers are slower. The weights agree up to rounding.
forward_segment(::KA.CPU) = siddon_segment
forward_segment(::KA.Backend) = siddon_layers

# one ray from a to b of type rt
@inline function siddon_segment(action, grid::VoxelGrid{T}, a, b, rt) where {T}
  p = to_index(grid, a)
  d = (b - a) ./ grid.deltas
  amin, amax = clip(p, d, grid.lo, grid.hi, rt)   # the bounding box of the image mask
  amin < amax || return zero(T)
  siddon_traverse(action, grid.dims, p, d, norm(b - a), amin, amax)
end

# The plane between voxels next to the ray p + alpha d, and the position of the ray relative to it. Of a ray
# almost in the plane, p - plane has no rounding error, while p + alpha d would be rounded onto the plane.
@inline function nearest_plane(p::T, d::T, alpha::T) where {T}
  plane = floor(muladd(alpha, d, p)) + T(0.5)
  plane, muladd(alpha, d, p - plane)
end
# the voxel of the ray at alpha, in 1:n
@inline function entry_voxel(p, d, alpha, n)
  plane, distance = nearest_plane(p, d, alpha)
  voxel_index(plane + oftype(p, 0.5) + floor(distance), n)
end

# index w of the next plane (at w + 1/2) from voxel v in direction s
@inline first_plane(v, s) = s > 0 ? oftype(s, v) : s < 0 ? oftype(s, v - 1) : zero(s)
# The crossing of the plane w + 1/2 by the ray coordinate p + alpha d is at
# alpha = (w + 1/2 - p) / d = w * invd + offset with invd = 1 / d, offset = (1/2 - p) / d: one fused
# multiply-add per step instead of a division on the loop's critical path. Axes the ray is parallel
# to have no crossings (alpha = Inf; their invd is never used).
@inline inverse(d) = iszero(d) ? zero(d) : inv(d)
@inline crossing_offset(p, d) = iszero(d) ? zero(d) : (oftype(d, 0.5) - p) / d
@inline first_crossing(w, p, d) = iszero(d) ? typemax(d) : (w + oftype(d, 0.5) - p) / d

@inline function siddon_traverse(action, dims::NTuple{3,I}, p::SVector{3,T}, d::SVector{3,T}, len, amin, amax) where {I,T}
  s = sign.(d)
  step = SVector(unsafe_trunc(I, s[1]), unsafe_trunc(I, s[2]), unsafe_trunc(I, s[3]))
  vox = map(entry_voxel, p, d, SVector(amin, amin, amin), SVector(dims))
  plane = map(first_plane, vox, s)
  invd = map(inverse, d)
  offset = map(crossing_offset, p, d)
  alpha = map(first_crossing, plane, p, d)
  # The loop state in scalars, one branch per axis: indexing the small vectors with a run-time axis
  # would keep them in memory instead of registers, several times slower per step.
  nx, ny, nz = dims
  ix, iy, iz = vox[1], vox[2], vox[3]
  sx, sy, sz = step[1], step[2], step[3]
  wx, wy, wz = plane[1], plane[2], plane[3]
  fx, fy, fz = s[1], s[2], s[3]
  ax, ay, az = alpha[1], alpha[2], alpha[3]
  lx, ly, lz = sx, sy * nx, sz * nx * ny
  # all integer arithmetic in I: a literal 1 would promote it to Int64
  unit = one(I)
  lin = ix + (iy - unit) * nx + (iz - unit) * nx * ny
  acc = zero(T)
  acur = amin
  # every iteration crosses one plane: at most sum(dims) + 3 crossings (bounds NaN rays too)
  for _ in unit:nx+ny+nz+I(3)
    if ax <= ay && ax <= az
      anext = clamp(ax, acur, amax)
      acc = visit(action, acc, lin, (anext - acur) * len)
      (anext >= amax || !(unit <= ix + sx <= nx)) && break
      ix += sx; lin += lx; wx += fx
      ax = muladd(wx, invd[1], offset[1])
    elseif ay <= az
      anext = clamp(ay, acur, amax)
      acc = visit(action, acc, lin, (anext - acur) * len)
      (anext >= amax || !(unit <= iy + sy <= ny)) && break
      iy += sy; lin += ly; wy += fy
      ay = muladd(wy, invd[2], offset[2])
    else
      anext = clamp(az, acur, amax)
      acc = visit(action, acc, lin, (anext - acur) * len)
      (anext >= amax || !(unit <= iz + sz <= nz)) && break
      iz += sz; lin += lz; wz += fz
      az = muladd(wz, invd[3], offset[3])
    end
    acur = anext
  end
  acc
end
