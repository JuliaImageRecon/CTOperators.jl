# The region a scan measures, as the box of an image grid. It is computed with cell_ray and
# project_point alone, so that it follows the definition of the detectors of the geometries.

"""
    fov(g::AbstractProjectionGeometry)

The field of view of the scan `g`, the extent along `x`, `y` and `z` of the region it measures, in
the unit of the geometry: the method of `Tomograms.fov` for scans. With [`fov_center`](@ref), the
center of that region, it gives an image grid that covers what the scan sees:

```julia
n = (128, 128, 64)
image = GridGeometry(n; spacing=Tuple(fov(g)) ./ n, center=Tuple(fov_center(g)))
```

The region is a cylinder about the rotation axis, and the result the box around it:

* across the axis, the cylinder reaches to the outermost ray, at the edge of the detector farther
  from the axis. With a centered detector every view sees this circle; with a shifted detector a
  view sees only a part of it, and a scan over the whole circle sees all of it;
* along the axis, it has the height of the detector scaled to the rotation axis. Cone beams do not
  see its top and bottom edge in every view.

Implemented for [`ParallelBeam`](@ref) with rays perpendicular to the rotation axis and for
[`ConeBeam`](@ref) and [`ArcConeBeam`](@ref) with the source on a circle. The detector columns must
run along the rotation axis. Throws an `ArgumentError` for other scans, such as helical ones: the
extent of their image has to be chosen.
"""
function Tomograms.fov(g::AbstractProjectionGeometry{T}) where {T}
  scan = measured_cylinder(g)
  scan.circular || throw(ArgumentError("a scan whose source moves along the rotation axis has no default field of " *
                                       "view; choose the extent (or the spacing) of the image"))
  # the box around a cylinder of any direction
  a = scan.axis
  SVector{3,T}(2 * scan.radius * sqrt(max(0, 1 - a[d]^2)) + (scan.hi - scan.lo) * abs(a[d]) for d in 1:3)
end

"""
    fov_center(g::AbstractProjectionGeometry)

The center of the region the scan `g` measures, a point on the rotation axis: the method of
`Tomograms.fov_center` for scans, see [`fov`](@ref).
For helical scans, it is the middle of the path along the axis. Throws an `ArgumentError` for scans
that do not rotate about an axis along the detector columns.
"""
function Tomograms.fov_center(g::AbstractProjectionGeometry{T}) where {T}
  scan = measured_cylinder(g)
  SVector{3,T}(scan.point + (scan.lo + scan.hi) / 2 * scan.axis)
end

measured_cylinder(g::AbstractProjectionGeometry) =
  throw(ArgumentError("a $(nameof(typeof(g))) has no default field of view; choose the extent (or the spacing) and " *
                      "the center of the image"))

# The cylinder a rotating scan measures: the direction `axis` of the rotation axis and a `point` on
# it, the `radius`, and the ends `lo` and `hi` along the axis from `point`; `circular` is false if
# the source moves along the axis.
function measured_cylinder(g::Union{ConeBeam,ArcConeBeam,ParallelBeam}; rtol=1e-4)
  h = adapt(Array{Float64}, g)
  nu, nv = detectorsize(h)
  views = 1:nviews(h)
  length(views) >= 3 || throw(ArgumentError("the field of view needs at least 3 views, got $(length(views))"))
  axis = normalize(column(h.v, 1))
  all(k -> norm(cross(normalize(column(h.v, k)), axis)) <= rtol, views) ||
    throw(ArgumentError("the field of view needs detector columns (v) along the rotation axis in all views"))
  point, unit, circular = rotation_center(h, axis, rtol)
  # across the axis: the distance from it to the rays through the two edges of the detector
  radius = maximum(line_distance(cell_ray(h, cu, (nv + 1) / 2, k)..., point, axis)
                   for cu in (1 / 2, nu + 1 / 2), k in views)
  # along the axis: where the rays through the lower and upper edge cross it. The detector row of a
  # point of the axis is an affine function of its height, as the columns run along the axis.
  lo, hi = Inf, -Inf
  for k in views
    p0, p1 = project_point(h, point, k), project_point(h, point + unit * axis, k)
    p0.ok && p1.ok || throw(ArgumentError("the rotation axis does not project onto the detector (view $k)"))
    ends = ((1 / 2, nv + 1 / 2) .- p0.cv) ./ (p1.cv - p0.cv) .* unit
    lo, hi = min(lo, ends...), max(hi, ends...)
  end
  (; axis, point, radius, lo, hi, circular)
end

# the distance of the line through a and b from the line through `point` along `axis`, perpendicular to it
function line_distance(a, b, point, axis)
  across(q) = q - dot(q, axis) * axis
  norm(cross(across(a - point), normalize(across(b - a))))
end

# A point of the rotation axis, a length of the scan, and whether the source stays in a plane across the axis.
function rotation_center(g::Union{ConeBeam,ArcConeBeam}, axis, rtol)
  e1, e2 = across_axis(axis)
  sources = [column(g.source, k) for k in 1:nviews(g)]
  xs, ys, zs = dot.(sources, Ref(e1)), dot.(sources, Ref(e2)), dot.(sources, Ref(axis))
  # the circle |p - c|^2 = r^2 through the sources, linear in c and |c|^2 - r^2 relative to their mean
  mx, my = sum(xs) / length(xs), sum(ys) / length(ys)
  dx, dy = xs .- mx, ys .- my
  c = overdetermined_solve([2dx 2dy fill(-hypot(maximum(abs, dx), maximum(abs, dy)), length(dx))], dx .^ 2 .+ dy .^ 2)
  distances = hypot.(dx .- c[1], dy .- c[2])
  radius = sum(distances) / length(distances)
  maximum(abs, distances .- radius) <= rtol * radius ||
    throw(ArgumentError("the field of view needs a source that moves on a circle or a helix about the rotation axis"))
  height = (minimum(zs) + maximum(zs)) / 2
  (mx + c[1]) * e1 + (my + c[2]) * e2 + height * axis, radius, maximum(zs) - minimum(zs) <= rtol * radius
end

# The axis of parallel beams: the line that stays at one position of the detector rows.
function rotation_center(g::ParallelBeam, axis, rtol)
  e1, e2 = across_axis(axis)
  views = 1:nviews(g)
  rows = [normalize(column(g.u, k)) for k in views]
  all(k -> abs(dot(normalize(column(g.direction, k)), axis)) <= rtol, views) ||
    throw(ArgumentError("the field of view needs rays perpendicular to the rotation axis"))
  centers = [column(g.center, k) for k in views]
  offsets = dot.(centers, rows)
  c = overdetermined_solve([dot.(rows, Ref(e1)) dot.(rows, Ref(e2)) -ones(length(views))], offsets)
  point = c[1] * e1 + c[2] * e2
  unit = detectorsize(g)[1] * norm(column(g.u, 1))
  all(k -> abs(dot(point, rows[k]) - c[3] - offsets[k]) <= rtol * unit, views) ||
    throw(ArgumentError("the field of view needs a detector that rotates about one axis"))
  point + sum(dot.(centers, Ref(axis))) / length(views) * axis, unit, true
end

# two unit vectors perpendicular to each other and to the unit vector `axis`
function across_axis(axis)
  e = axis_vector(argmin(abs.(axis)))
  e1 = normalize(e - dot(e, axis) * axis)
  e1, cross(axis, e1)
end

axis_vector(d) = SVector(ntuple(i -> i == d ? 1.0 : 0.0, 3))

# least squares; the views must determine the axis
function overdetermined_solve(m, b)
  s = svdvals(m)
  last(s) > 1e-8 * first(s) ||
    throw(ArgumentError("the views do not determine the rotation axis; they need at least 3 different angles"))
  m \ b
end
