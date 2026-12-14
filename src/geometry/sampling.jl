# What a measurement averages over, besides the line integral along one ray: the samples of the
# detector cell (where the rays end), a point strategy with a weighting strategy. `sampled`
# (operators/sampled.jl) turns them into operators.

"""
    AbstractSampling

Supertype of the sampling descriptions of [`sampled`](@ref) and [`stacked`](@ref), such as
[`DetectorSampling`](@ref).
"""
abstract type AbstractSampling end

"""
    DetectorSampling(points; weights=UniformWeights())

Several rays per detector cell, ending at the offsets of `points` (in cell units, `±1/2` at the cell
edges) and averaged with the ray weights of `weights`, normalized to sum 1 per cell.
"""
struct DetectorSampling{P<:AbstractPoints,W<:AbstractWeights} <: AbstractSampling
  points::P
  weights::W
end

DetectorSampling(points::AbstractPoints; weights::AbstractWeights=UniformWeights()) = DetectorSampling(points, weights)

npoints(s::AbstractSampling) = npoints(s.points)

function Base.show(io::IO, s::DetectorSampling)
  print(io, "DetectorSampling(", npoints(s), " points, ", nameof(typeof(s.points)), ", ", nameof(typeof(s.weights)), ")")
end

# The offsets of sample k of a sampling in every view (in point units, restricted to u for an image
# one voxel thick in z) and their weights normalized over the samples of the view: a 2 x nviews
# matrix per sample and a nviews x K matrix of weights, on the host in Float64. `views` numbers the
# views as in the full geometry, so that random offsets do not depend on subsets.
function sample_offsets(s::AbstractSampling, views, span)
  K, n = npoints(s), length(views)
  offsets = [zeros(2, n) for _ in 1:K]
  weights = zeros(n, K)
  for (j, view) in enumerate(views), k in 1:K
    du, dv = restrict(span, point_offset(s.points, Float64, 0, 0, view, k)...)
    offsets[k][:, j] .= (du, dv)
    weights[j, k] = subray_weight(s.weights, du, dv)
  end
  weights ./= sum(weights; dims=2)
  offsets, weights
end
