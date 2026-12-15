"""
    AbstractProjectionGeometry{T}

Supertype of acquisition geometries: where the rays run and the shape of the projection data.
`T` is the element type of the stored coordinates.

Interface:

* `datasize(g)`: size of the projection data, e.g. `(nu, nv, nviews)`
* `ray(g, i) -> (a, b)`: ray `i` (linear index into the projection data) as two points
  `SVector{3,T}`; callable inside kernels
* `raytype(g)`: [`RaySegment()`](@ref RaySegment) if the ray is the segment from `a` to `b`,
  [`RayLine()`](@ref RayLine) if it is the whole line through `a` and `b`

Geometries are moved to another device and converted to another element type with `adapt` of
Adapt.jl (`using Adapt`), e.g. `adapt(CuArray{Float32}, g)`. Lengths have no fixed unit; they must
be in the unit of the image grid they are used with.
"""
abstract type AbstractProjectionGeometry{T} end

"""
    AbstractDetectorGeometry{T} <: AbstractProjectionGeometry{T}

Geometries of a source (or ray direction) and a flat or curved detector per view; the projection
data has size `(nu, nv, nviews)`. Besides the rays they describe the detector cells.

Interface (in addition to that of `AbstractProjectionGeometry`):

* `nviews(g)`, `detectorsize(g) = (nu, nv)`
* `subset(g, views)`: the geometry of a subset of the views
* [`cell_ray`](@ref CTOperators.cell_ray)`(g, cu, cv, k)`, for several rays per cell
"""
abstract type AbstractDetectorGeometry{T} <: AbstractProjectionGeometry{T} end

"""
    RaySegment()

[`raytype`](@ref) of geometries whose ray `i` is the segment between the two points of
`ray(g, i)`, e.g. from the source to a detector cell.
"""
struct RaySegment end

"""
    RayLine()

[`raytype`](@ref) of geometries whose ray `i` is the whole line through the two points of
`ray(g, i)`, e.g. parallel beams. Only the part inside the volume contributes.
"""
struct RayLine end

"""
    raytype(g::AbstractProjectionGeometry)

[`RaySegment()`](@ref RaySegment) or [`RayLine()`](@ref RayLine).
"""
function raytype end

"""
    datasize(g::AbstractProjectionGeometry)

Size of the projection data.
"""
function datasize end

"""
    ray(g::AbstractProjectionGeometry, i) -> (a, b)

Ray `i` (linear index into the projection data) as two points `SVector{3,T}`, see
[`raytype`](@ref). Callable inside kernels.
"""
function ray end

"""
    nviews(g::AbstractDetectorGeometry)

Number of views, the last dimension of the projection data.
"""
function nviews end

"""
    detectorsize(g::AbstractDetectorGeometry) -> (nu, nv)

Number of detector cells along `u` (a detector row) and along `v` (a detector column).
"""
function detectorsize end

"""
    subset(g::AbstractDetectorGeometry, views)

The geometry of the views `views` of `g` (a vector or range of view indices; one view: `k:k`),
for ordered-subset methods. `subset(op, views)` gives the projector of such a subset.
"""
function subset end

"""
    nrays(g::AbstractProjectionGeometry)

Number of data elements, `prod(datasize(g))`: one ray each, or several rays per cell with detector
sampling (see [`sampled`](@ref)).
"""
nrays(g::AbstractProjectionGeometry) = prod(datasize(g))

Base.eltype(::AbstractProjectionGeometry{T}) where {T} = T

datasize(g::AbstractDetectorGeometry) = (detectorsize(g)..., nviews(g))

# column k of a 3 × n matrix as an SVector
@inline column(m, k) = @inbounds SVector(m[1, k], m[2, k], m[3, k])

# Detector pixel (iu, iv) and view k of ray i: data order (nu, nv, nviews), u fastest.
@inline function pixel_index(i, nu, nv)
  j = i - 1
  ju, j = rem(j, nu), div(j, nu)
  jv, k = rem(j, nv), div(j, nv)
  ju + 1, jv + 1, k + 1
end

# the point at position (cu, cv) on a flat detector with center c and cell vectors u, v; positions
# are in cell units: integers are cell centers, half-integers cell edges
@inline function cell_position(c, u, v, cu, cv, nu, nv)
  T = eltype(c)
  c + (cu - T(nu + 1) / 2) * u + (cv - T(nv + 1) / 2) * v
end

"""
    cell_ray(g::AbstractDetectorGeometry, cu, cv, k) -> (a, b)

The ray of view `k` that ends at position `(cu, cv)` on the detector, as two points like
[`ray`](@ref): for cone beams the source and the detector point, for parallel beams the detector
point and that point plus the direction. Positions are in cell units: integers are cell centers, so
`cell_ray(g, iu, iv, k)` is the ray of cell `(iu, iv)`; half-integers are cell edges, e.g.
`cell_ray(g, iu + 1/2, iv, k)` runs through the middle of the edge between cells `iu` and `iu + 1`.
Callable inside kernels. Detector sampling in a projector's kernel needs it from the geometry.
"""
function cell_ray end

"""
    DetectorHit{T}

Where a point projects onto the detector, the result of
[`project_point`](@ref CTOperators.project_point). Fields:

* `cu`, `cv`: the position in cell units as in [`cell_ray`](@ref) (integers are cell centers), so
  that `cell_ray(g, cu, cv, k)` runs through the point.
* `density`: `(R / r)² / (a cos φ)`, with `R` the distance from the source to the detector point,
  `r` that to `p` (`R / r = 1` for parallel beams), `a` the area of a cell and `φ` the angle
  between the ray and the detector normal there. A point mass `m` at `p` adds `m * density` to the
  means of the line integrals over the cells around `(cu, cv)`, summed over these cells (derived
  on the page [Voxel-Driven Method](@ref)).
* `magnification`: `R / r`.
* `rowsize`: the spacing of the detector rows (`dv`, the length of the geometry vector `v`).
* `ok`: whether the ray meets the detector in front of the source (cone beams) or at all (rays
  parallel to a flat detector do not).
"""
struct DetectorHit{T}
  cu::T
  cv::T
  density::T
  magnification::T
  rowsize::T
  ok::Bool
end

"""
    project_point(g::AbstractDetectorGeometry, p, k) -> DetectorHit

Where the ray of view `k` through the point `p` (world coordinates) meets the detector, as a
[`DetectorHit`](@ref CTOperators.DetectorHit): the inverse of [`cell_ray`](@ref). Implemented for
[`ConeBeam`](@ref), [`ArcConeBeam`](@ref) and [`ParallelBeam`](@ref); callable inside kernels.
"""
function project_point end

# coordinates (alpha, beta) of q = alpha u + beta v in the plane spanned by u, v (not necessarily
# orthogonal)
@inline function plane_coordinates(q, u, v)
  uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
  qu, qv = dot(q, u), dot(q, v)
  det = uu * vv - uv * uv
  (qu * vv - qv * uv) / det, (qv * uu - qu * uv) / det
end

function check_views(name, ms...)
  for m in ms
    size(m, 1) == 3 || throw(DimensionMismatch("$name: per-view vectors must be 3 × nviews, got $(size(m))"))
    size(m, 2) == size(ms[1], 2) || throw(DimensionMismatch("$name: all per-view arrays need the same number of views"))
  end
end

check_detector(nu, nv) = nu > 0 && nv > 0 || throw(ArgumentError("detector size must be positive, got ($nu, $nv)"))

"""
    projection_geometry(g)
    projection_geometry(op)

The projection geometry of CTOperators.jl that describes `g`: `g` itself for the geometries of
this package; package extensions convert the geometries of other packages, e.g. those of
Sinograms.jl (`SinoPar`, `SinoFanFlat`, `SinoFanArc`, `CtPar`, `CtFanFlat`, `CtFanArc`). The
projectors call it, so they accept these geometries directly.

For a projector `op`: the projection geometry of `op`, with its arrays on
the device of the operator.
"""
projection_geometry(g::AbstractProjectionGeometry) = g

# compact display: kind, size and storage instead of the arrays
function Base.show(io::IO, ::MIME"text/plain", g::AbstractDetectorGeometry{T}) where {T}
  nu, nv = detectorsize(g)
  print(io, nameof(typeof(g)), "{", T, "}: ", nviews(g), " views, detector of ", nu, " x ", nv, " cells, stored in ",
        nameof(typeof(storage_array(g))))
end

"""
    storage_array(g::AbstractProjectionGeometry)

One of the arrays the geometry stores, which tells its device (`KA.get_backend(storage_array(g))`)
and array type. Every geometry type implements it.
"""
function storage_array end

# A new array on the device of the geometry's arrays (storage_array(g): one of them).
geometry_array(g, dims...) = similar(storage_array(g), dims...)

include("raylist.jl")
include("conebeam.jl")
include("arcconebeam.jl")
include("parallelbeam.jl")
include("trajectories.jl")
include("pcg4d.jl")
include("cellsampled.jl")
include("shifted.jl")
include("sampling.jl")
include("fov.jl")
