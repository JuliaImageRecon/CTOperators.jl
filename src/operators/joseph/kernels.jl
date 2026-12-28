# Joseph's method (Joseph 1982) in three dimensions, in continuous voxel coordinates (`to_index`):
# voxel centers at integer coordinates, voxel v covers [v - 1/2, v + 1/2) per dimension. The ray is
# p + alpha d, a step in alpha is a length alpha * len in world units (len = |b - a|).
#
# The image is a function that is bilinear between the voxel centers within every layer of voxels
# perpendicular to the principal axis k of the ray (the axis along which d is largest in voxel
# coordinates) and zero outside the volume. The ray crosses one slab [i - 1/2, i + 1/2) per layer i
# along k; it contributes the length of the ray inside the slab times the interpolated image at the
# middle of that part. A ray through the whole slab has the length len / |d_k| in it (the "length
# per layer" of the documentation, page System Matrix) and its middle lies in the center plane of
# the layer: Joseph's sum. Only the first and last slab of a segment
# that starts or ends inside the volume are partial, which is Joseph's treatment of the end points
# proportional to the length of the ray in them.
#
# Interpolation needs no plane crossings: the slabs are counted along k, the transverse coordinates
# follow from the slab index. The neighbors of the interpolation outside the volume count zero, so
# the image fades to zero within one voxel outside the outermost centers across the ray; the plane
# range is clipped to that support.
#
# No closures in this code (see siddon/kernels.jl).

@kernel inbounds = true function joseph_forward_kernel!(y, @Const(image), grid, geometry, order, raymask)
  i = ray_index(order, @index(Global, Linear))
  if i > 0
    y[i] = is_masked(raymask, i) ? zero(eltype(y)) : joseph_ray(Gather(image), grid, geometry, i)
  end
end

@kernel inbounds = true function joseph_backward_kernel!(image, @Const(y), grid, geometry, order, raymask)
  i = ray_index(order, @index(Global, Linear))
  if i > 0 && !is_masked(raymask, i)
    v = y[i]
    if !iszero(v)
      joseph_ray(Scatter(image, v), grid, geometry, i)
    end
  end
end

# The four neighbors of a sample inside the volume, with weights wb0, wb1 across b and 1 - fc, fc
# across c. The forward projection interpolates first and weights once.
@inline function visit_bilinear(g::Gather, acc, lin, sb, sc, wb0, wb1, fc)
  x = g.image
  # values converted on reading: an image stored in lower precision is interpolated in that of fc
  @inbounds begin
    x00, x01 = oftype(fc, x[lin]), oftype(fc, x[lin+sc])
    x10, x11 = oftype(fc, x[lin+sb]), oftype(fc, x[lin+sb+sc])
  end
  c0 = muladd(fc, x01 - x00, x00)
  c1 = muladd(fc, x11 - x10, x10)
  muladd(wb1, c1, muladd(wb0, c0, acc))
end

@inline function visit_bilinear(s::Scatter, acc, lin, sb, sc, wb0, wb1, fc)
  gc = one(fc) - fc
  acc = visit(s, acc, lin, wb0 * gc)
  acc = visit(s, acc, lin + sb, wb1 * gc)
  acc = visit(s, acc, lin + sc, wb0 * fc)
  visit(s, acc, lin + sb + sc, wb1 * fc)
end

# the component k of v without indexing with a run-time index (which would put v in memory)
@inline pick(v, k) = ifelse(k == 1, v[1], ifelse(k == 2, v[2], v[3]))

# the axis along which the ray advances most per unit of its parameter (ties: the lower axis)
@inline function principal_axis(d)
  ax, ay, az = abs(d[1]), abs(d[2]), abs(d[3])
  ifelse(ax >= ay && ax >= az, 1, ifelse(ay >= az, 2, 3))
end

# the region where the image can be nonzero for rays with principal axis k: the slabs of the
# layers along k within the bounding box of the image mask (the volume without a mask), and across k up to
# the next voxel center outside the box
@inline function joseph_support(grid::VoxelGrid{T}, k) where {T}
  half = T(1 // 2)
  lo = SVector(ntuple(m -> m == k ? grid.lo[m] : grid.lo[m] - half, 3))
  hi = SVector(ntuple(m -> m == k ? grid.hi[m] : grid.hi[m] + half, 3))
  lo, hi
end

# The rays of data element i of the geometry through the grid (one, or the subrays of a CellSampled geometry);
# returns the accumulated value of the action.
@inline joseph_ray(action, grid, geometry, i) = trace_element(joseph_segment, action, grid, geometry, i)

# one ray from a to b of type rt
@inline function joseph_segment(action, grid::VoxelGrid{T}, a, b, rt) where {T}
  p = to_index(grid, a)
  d = (b - a) ./ grid.deltas
  k = principal_axis(d)
  (iszero(pick(d, k)) || !takes_axis(image_layers(action), k)) && return zero(T)   # (0: a point, not a ray)
  lo, hi = joseph_support(grid, k)
  amin, amax = clip(p, d, lo, hi, rt)
  amin < amax || return zero(T)
  smin, smax = segment_range(rt, T)
  joseph_traverse(action, grid.dims, p, d, k, norm(b - a), amin, amax, smin, smax)
end

@inline function joseph_traverse(action, dims::NTuple{3,I}, p::SVector{3,T}, d::SVector{3,T}, k, len, amin, amax, smin, smax) where {I,T}
  # the principal axis a = k and the transverse axes b < c, with their strides in the image
  # all integer arithmetic in I: a literal 1 would promote it to Int64
  unit = one(I)
  strides = memory_strides(image_layers(action), dims)
  kb = ifelse(k == 1, 2, 1)
  kc = ifelse(k == 3, 2, 3)
  na, nb, nc = pick(dims, k), pick(dims, kb), pick(dims, kc)
  sa, sb, sc = pick(strides, k), pick(strides, kb), pick(strides, kc)
  pa, pb, pc = pick(p, k), pick(p, kb), pick(p, kc)
  da, db, dc = pick(d, k), pick(d, kb), pick(d, kc)

  # the layers the clipped ray crosses, in the direction of the ray: t = 0, ..., n
  first = voxel_index(muladd(amin, da, pa), na)
  n = abs(voxel_index(muladd(amax, da, pa), na) - first)
  step = ifelse(da > 0, unit, -unit)
  m1, m2 = layer_steps(image_layers(action), first, step, n)  # all of 0:n, or those in a block of layers
  m1 <= m2 || return zero(T)
  invd = inv(da)
  half = abs(invd) / 2                # half the parameter length of a slab
  start = (first - pa) * invd         # the parameter of the center plane of layer t = 0
  along_b, along_c = (pb, db, nb, sb), (pc, dc, nc, sc)
  # The position in the center plane of layer t: qb0 + t * gb, qc0 + t * gc
  qb0, gb = muladd(start, db, pb), db * abs(invd)
  qc0, gc = muladd(start, dc, pc), dc * abs(invd)

  # The layers t1, ..., t2 need no checks: the ray crosses the whole slab, and the four neighbors are inside the
  # volume (see clip_steps). One layer less at both ends covers the rounding of the ends of the ray.
  lo = max((smin - start) * abs(da), zero(T)) + one(T)
  hi = min((smax - start) * abs(da), T(n)) - one(T)
  lo, hi = clip_steps(qb0, gb, nb, lo, hi)
  lo, hi = clip_steps(qc0, gc, nc, lo, hi)
  t1, t2 = lo + 2 < hi ? (unsafe_trunc(I, lo) + I(2), unsafe_trunc(I, hi) - unit) : (n + unit, n)

  t2 = min(t2, m2)

  acc, inner = zero(T), zero(T)
  base = block_offset(image_layers(action), sa)
  t = m1
  while t < t1 && t <= m2
    acc = visit_checked(action, acc, base, first + t * step, pa, invd, half, sa, along_b, along_c, len, smin, smax)
    t += unit
  end
  offset = base + unit + (first + t * step - unit) * sa - sb - sc      # of the voxel (0, 0) of layer t
  w = 2half * len                     # the length of the ray in a whole slab
  scaled = scale_action(action, w)
  while t + I(3) <= t2                # unrolled, faster on GPUs
    Base.Cartesian.@nexprs 4 _ -> begin
      inner = visit_inner(scaled, inner, offset, muladd(T(t), gb, qb0), muladd(T(t), gc, qc0), sb, sc)
      offset += step * sa
      t += unit
    end
  end
  while t <= t2
    inner = visit_inner(scaled, inner, offset, muladd(T(t), gb, qb0), muladd(T(t), gc, qc0), sb, sc)
    offset += step * sa
    t += unit
  end
  acc = muladd(w, inner, acc)
  while t <= m2
    acc = visit_checked(action, acc, base, first + t * step, pa, invd, half, sa, along_b, along_c, len, smin, smax)
    t += unit
  end
  acc
end

# The part of [lo, hi] in which q + t * g has both neighbors in 1:n; lo > hi if there is none. The margin covers
# the rounding of the positions: a ray almost parallel to the boundary stays close to it for many layers.
@inline function clip_steps(q::T, g, n, lo, hi) where {T}
  margin = 8 * eps(T) * T(n)
  first, last = one(T) + margin, T(n) - margin
  # nowhere: a single voxel has no two neighbors, or the ray stays outside
  (first > last || (iszero(g) && !(first <= q <= last))) && return typemax(T), typemin(T)
  iszero(g) && return lo, hi
  a, b = minmax((first - q) / g, (last - q) / g)
  max(lo, a), min(hi, b)
end

# the action with all weights multiplied by w: the forward projection multiplies its sum at the end
@inline scale_action(g::Gather, w) = g
@inline scale_action(s::Scatter, w) = Scatter(s.image, w * s.value)

# a whole slab with all four neighbors inside the volume, for a length of 1 in the slab
@inline function visit_inner(action, acc::T, offset::I, qb::T, qc::T, sb, sc) where {T,I}
  jb, jc = floor(qb), floor(qc)
  fb, fc = qb - jb, qc - jc
  lin = offset + unsafe_trunc(I, jb) * sb + unsafe_trunc(I, jc) * sc
  visit_bilinear(action, acc, lin, sb, sc, one(T) - fb, fb, fc)
end

# layer i in general: the ray may start or end in the slab, and neighbors may lie outside the volume
@inline function visit_checked(action, acc::T, base, i::I, pa, invd, half, sa, along_b, along_c, len, smin, smax) where {T,I}
  pb, db, nb, sb = along_b
  pc, dc, nc, sc = along_c
  unit, one_t = one(I), one(T)
  center = (i - pa) * invd
  lo = max(center - half, smin)
  hi = min(center + half, smax)
  lo < hi || return acc
  w = (hi - lo) * len
  mid = (lo + hi) / 2
  qb = muladd(mid, db, pb)
  qc = muladd(mid, dc, pc)
  jb = unsafe_trunc(I, floor(qb))
  jc = unsafe_trunc(I, floor(qc))
  fb = qb - jb
  fc = qc - jc
  lin = base + unit + (i - unit) * sa + (jb - unit) * sb + (jc - unit) * sc
  wb0, wb1 = w * (one_t - fb), w * fb
  inb0, inb1 = unit <= jb <= nb, zero(I) <= jb <= nb - unit
  inc0, inc1 = unit <= jc <= nc, zero(I) <= jc <= nc - unit
  if inb0 && inc0
    acc = visit(action, acc, lin, wb0 * (one_t - fc))
  end
  if inb1 && inc0
    acc = visit(action, acc, lin + sb, wb1 * (one_t - fc))
  end
  if inb0 && inc1
    acc = visit(action, acc, lin + sc, wb0 * fc)
  end
  if inb1 && inc1
    acc = visit(action, acc, lin + sb + sc, wb1 * fc)
  end
  acc
end
