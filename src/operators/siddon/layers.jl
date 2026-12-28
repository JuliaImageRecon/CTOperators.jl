# The forward projection of Siddon's method by layers of voxels, for GPUs. The weights are those of siddon_segment
# (kernels.jl) up to rounding: the lengths of the ray in the voxels.
#
# The principal axis a of a ray is the one along which it is longest in voxel coordinates (as in Joseph's
# method). Within a layer of voxels perpendicular to a, the ray crosses at most one plane between voxels
# along each of the other two axes, b and c. So it meets
# - at most two voxels in a layer in which it stays at the same index along c, and
# - at most three voxels in any layer.
# Rays of a cone beam are only little inclined towards z, which is the axis c for them: they stay at the same
# index for many layers. The outer loop takes these runs, the inner loop their layers, always with two voxels
# and the same instructions. Rays that run together on a GPU then do the same most of the time, while in
# siddon_traverse every ray decides at every voxel which plane comes next. On CPUs this gains little.
#
# The ray is parametrized by tau, which counts layers from the face at which the ray enters the first one:
# layer m (from 0) is [m, m + 1]. The positions along b and c are relative to the plane between voxels next to the
# entry of the ray, so that the crossings of a ray almost in this plane do not get lost in rounding. Voxel j, counted
# from this plane, covers [j, j + 1). In every layer, the lengths add up to the length of the ray in the layer,
# whatever the rounding.
#
# No closures in this code (see kernels.jl).

# Minimum and maximum without the treatment of NaN and signed zeros by `min` and `max`
@inline smaller(a, b) = ifelse(a < b, a, b)
@inline larger(a, b) = ifelse(a > b, a, b)
@inline limit(x, lo, hi) = smaller(larger(x, lo), hi)
@inline floor_index(::Type{I}, x) where {I} = unsafe_trunc(I, floor(x))

# a ray of length 1 in two voxels, with the length w in the first one
@inline function visit_pair(g::Gather, acc, first, second, w)
  @inbounds x, y = oftype(w, g.image[first]), oftype(w, g.image[second])
  muladd(w, x - y, acc + y)
end

# the rays of data element i of the geometry (one, or the subrays of a CellSampled geometry)
@inline siddon_layers_ray(action, grid, geometry, i) = trace_element(siddon_layers, action, grid, geometry, i)

# one ray from a to b of type rt
@inline function siddon_layers(action::Gather, grid::VoxelGrid{T}, a, b, rt) where {T}
  p = to_index(grid, a)
  d = (b - a) ./ grid.deltas
  k = principal_axis(d)
  (iszero(pick(d, k)) || !takes_axis(image_layers(action), k)) && return zero(T)   # (0: a point, not a ray)
  amin, amax = clip(p, d, grid.lo, grid.hi, rt)   # the bounding box of the image mask
  amin < amax || return zero(T)
  # lengths in units of the length of the ray in a whole layer
  norm(b - a) / abs(pick(d, k)) * traverse_layers(action, grid.dims, p, d, k, amin, amax)
end

@inline function traverse_layers(action, dims::NTuple{3,I}, p::SVector{3,T}, d::SVector{3,T}, k, amin, amax) where {I,T}
  # all integer arithmetic in I: a literal 1 would promote it to Int64
  unit = one(I)
  strides = memory_strides(image_layers(action), dims)
  kb, kc = ifelse(k == 1, 2, 1), ifelse(k == 3, 2, 3)
  na, nb, nc = pick(dims, k), pick(dims, kb), pick(dims, kc)
  sa, sb, sc = pick(strides, k), pick(strides, kb), pick(strides, kc)
  pa, pb, pc = pick(p, k), pick(p, kb), pick(p, kc)
  da, db, dc = pick(d, k), pick(d, kb), pick(d, kc)

  first = voxel_index(muladd(amin, da, pa), na)
  n = abs(voxel_index(muladd(amax, da, pa), na) - first)      # the last layer
  step = ifelse(da > 0, unit, -unit)
  m1, m2 = layer_steps(image_layers(action), first, step, n)  # all of 0:n, or those in a block of layers
  m1 <= m2 || return zero(T)
  start = (T(first) - T(0.5) * T(step) - pa) / da             # alpha at tau = 0
  t0, t1 = (amin - start) * abs(da), (amax - start) * abs(da)
  along_b, base_b = layer_axis(start, pb, db, abs(da), nb, sb)
  along_c, base_c = layer_axis(start, pc, dc, abs(da), nc, sc)
  # of the voxel (0, 0) of the layer, counted from the planes at the entry
  offset = unit + (first - unit) * sa + (base_b - unit) * sb + (base_c - unit) * sc +
           block_offset(image_layers(action), sa)
  sa *= step

  acc = zero(T)
  if m1 == 0
    acc = visit_layer(action, acc, offset, along_b, along_c, t0, n == 0 ? t1 : one(T))
    n == 0 && return acc
  end
  m = larger(m1, unit)
  inner = smaller(n, m2 + unit)                # the layers m:inner-1 are crossed from face to face
  # The index along c and the plane at which it changes next. It changes in the layers of the general step.
  c = limit(floor_index(I, muladd(T(m), along_c.slope, along_c.x0)), along_c.first, along_c.last)
  cstep = ifelse(along_c.slope > 0, unit, -unit)
  plane = T(ifelse(along_c.slope > 0, c + unit, c))
  while m < inner
    crossing = iszero(along_c.slope) ? T(inner) : (plane - along_c.x0) * along_c.inverse
    stop = crossing < T(inner) ? floor_index(I, larger(crossing, T(m))) : inner
    lin = offset + m * sa + c * sc
    while m + I(4) <= stop         # unrolled, faster on GPUs
      Base.Cartesian.@nexprs 4 _ -> begin
        acc = visit_whole_layer(action, acc, lin, along_b, m)
        m += unit
        lin += sa
      end
    end
    while m < stop
      acc = visit_whole_layer(action, acc, lin, along_b, m)
      m += unit
      lin += sa
    end
    if m < inner
      acc = visit_layer(action, acc, offset + m * sa, along_b, along_c, T(m), T(m + unit))
      m += unit
      c = limit(c + cstep, along_c.first, along_c.last)
      plane += T(cstep)
    end
  end
  m2 == n ? visit_layer(action, acc, offset + n * sa, along_b, along_c, T(n), t1) : acc
end

# One of the axes b and c: the position of the ray is x0 + tau * slope, `upper` is that of the higher end of
# layer 0. The voxels of the image are first:last, `stride` apart in memory.
struct LayerAxis{T,I}
  x0::T
  slope::T
  inverse::T
  upper::T
  first::I
  last::I
  stride::I
end

# The axis for a ray p + alpha d with n voxels, and the index of the voxel 0: the one above the plane that is
# next to the ray at alpha = start
@inline function layer_axis(start::T, p::T, d::T, da::T, n::I, stride::I) where {T,I}
  plane, x0 = nearest_plane(p, d, start)
  slope = d / da
  # A ray that stays at one position has no crossings. The middle of its voxel and the large number put all of
  # its length into this voxel in visit_whole_layer, also if the ray lies in the lower plane of the voxel.
  inverse = iszero(d) ? floatmax(T) : da / d
  upper = iszero(d) ? floor(x0) + T(0.5) : x0 + larger(slope, zero(T))
  base = unsafe_trunc(I, plane + T(0.5))
  LayerAxis(x0, slope, inverse, upper, one(I) - base, n - base, stride), base
end

# Layer m from face to face at one index along c: the voxel along b at the higher end of the ray, and the one below
@inline function visit_whole_layer(action, acc::T, lin::I, b::LayerAxis{T,I}, m) where {T,I}
  x = muladd(T(m), b.slope, b.upper)
  j = floor(x)
  w = smaller((x - j) * abs(b.inverse), one(T))
  j = unsafe_trunc(I, j)
  above, below = limit(j, b.first, b.last), limit(j - one(I), b.first, b.last)
  visit_pair(action, acc, lin + above * b.stride, lin + below * b.stride, w)
end

# The part [t0, t1] of a layer: up to three voxels, in the order of the ray
@inline function visit_layer(action, acc::T, offset, b::LayerAxis, c::LayerAxis, t0, t1) where {T}
  b1, b2, tb = crossing_in_layer(b, t0, t1)
  c1, c2, tc = crossing_in_layer(c, t0, t1)
  middle = tb < tc ? b2 * b.stride + c1 * c.stride : b1 * b.stride + c2 * c.stride
  ta, te = smaller(tb, tc), larger(tb, tc)
  acc = visit(action, acc, offset + b1 * b.stride + c1 * c.stride, ta - t0)
  acc = visit(action, acc, offset + middle, te - ta)
  visit(action, acc, offset + b2 * b.stride + c2 * c.stride, t1 - te)
end

# The voxels at t0 and t1 and where the ray changes between them (t1 if it does not). They are at most one apart;
# the rounded positions of a ray through the corners of voxels can be two apart.
@inline function crossing_in_layer(axis::LayerAxis{T,I}, t0, t1) where {T,I}
  unit = one(I)
  i = floor_index(I, muladd(t0, axis.slope, axis.x0))
  j = floor_index(I, muladd(t1, axis.slope, axis.x0))
  i, j = larger(i, j - unit), larger(j, i - unit)
  i, j = limit(i, axis.first, axis.last), limit(j, axis.first, axis.last)
  i, j, i == j ? t1 : limit((T(larger(i, j)) - axis.x0) * axis.inverse, t0, t1)
end
