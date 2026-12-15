module CTOperators

using LinearAlgebra
using StaticArrays
using Adapt
using KernelAbstractions
using Atomix
using Compat: @compat
using Tomograms: Tomograms, GridGeometry, spacing, voxelsize, fov, fov_center
const KA = KernelAbstractions

export AbstractCTOperator
export GridGeometry
export AbstractProjectionGeometry, AbstractDetectorGeometry, RaySegment, RayLine
export RayList, ConeBeam, ArcConeBeam, ParallelBeam
export AbstractPoints, RegularPoints, JitteredPoints, RandomPoints, GaussianPoints, Points
export AbstractWeights, UniformWeights, GaussianWeights
export circular_cone_beam, helical_cone_beam, parallel_beam
export fov, fov_center
export datasize, nrays, ray, raytype, nviews, detectorsize, subset, projection_geometry
export AbstractProjector, AdjointCTOperator, SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector, LaunchConfig
export AbstractVoxelScale, LineIntegralScale, UnitScale
export image_geometry, imagesize, rowsums, colsums
export AbstractSampling, DetectorSampling, sampled, stacked, SampleSum, SampleStack
export IntensityModel, IntensityGradient

# not exported, but part of the interface: for projectors, geometries and strategies of other packages
@compat public forward!, backward!, similar_projector, storage_array, device_geometry
@compat public point_offset, random_pair, points_eltype, subray_weight, weights_eltype
@compat public trace_element, in_plane, one_layer, cell_ray, project_point, DetectorHit, voxel_scale, is_masked, visit, Gather, Scatter, to_index, clip, VoxelGrid, index_type
@compat public image_mask, ray_mask, handles_raymask, projector_masks, ProjectorMasks
@compat public supports_sampling, fuses_sampling, varies_per_cell, sample_weights, Shifted, jacobian, gradient!

"""
    AbstractCTOperator{T}

Supertype of the CT projection operators of CTOperators.jl. `T` is the real element type of image
and projection data. An operator is created once and applied many times: `op * x` is the forward
projection, `adjoint(op) * y` the back projection (its adjoint; `transpose(op)` is the same).
`op * x` returns an array on the operator's device, a vector for a vector `x` and an array of the
data shape otherwise; `mul!` accepts both shapes.

With LinearOperators.jl loaded, `LinearOperators.storage_type(op)` is the vector type of the
operator's device, so that operators of LinearOperatorCollection.jl take CT operators, e.g. the
normal operator `normalOperator(op)` for the solvers of RegularizedLeastSquares.jl.
"""
abstract type AbstractCTOperator{T} end

include("image/image.jl")
include("geometry/geometry.jl")
include("raytracing/raytracing.jl")
include("operators/operators.jl")

end
