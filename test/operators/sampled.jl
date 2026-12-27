# Operators of sampled detector cells (src/operators/sampled.jl): which projector supports what, the
# fused and the sequential path, the exact adjoint, and the blur of a focal spot against its exact form.

@testsnippet SamplingProblem begin
  using LinearAlgebra, Adapt
  sampling_image() = GridGeometry((16, 14, 12); spacing=(1.0, 1.1, 0.9), center=(0, 0, 0))
  sampling_scan(detector) = circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=80, nu=24, nv=20, du=1.5,
                                               detector)
  rel(a, b) = norm(a - b) / norm(b)
end

@testitem "Sampled: supported combinations" tags = [:operators, :sampling] setup = [SamplingProblem] begin
  using CTOperators: supports_sampling, fuses_sampling, Summed
  image = sampling_image()
  g = sampling_scan(:flat)
  cell = DetectorSampling(RegularPoints(2))
  par = parallel_beam(; angles=range(0, pi, 4), nu=24, nv=20, du=1.0)
  # no cells in a ray list, the footprint of distance driven covers the cell
  @test_throws ArgumentError sampled(JosephProjector(image, RayList(g)); detector=cell)
  @test_throws ArgumentError sampled(DistanceDrivenProjector(image, g); detector=cell)
  @test sampled(DistanceDrivenProjector(image, g)) isa DistanceDrivenProjector
  @test sampled(JosephProjector(image, par); detector=cell) isa JosephProjector
  # Siddon and Joseph sample the detector in their kernel (one projector), the others sequentially
  @test fuses_sampling(SiddonProjector(image, g), g, cell, Summed()) && !fuses_sampling(VoxelDrivenProjector(image, g), g, cell, Summed())
  @test sampled(JosephProjector(image, g); detector=cell) isa JosephProjector
  @test sampled(VoxelDrivenProjector(image, g); detector=cell) isa SampleSum
  @test sampled(JosephProjector(image, g); detector=cell, execution=:sequential) isa SampleSum
  # :fused needs a kernel that samples; offsets that vary per cell need one too
  @test_throws ArgumentError sampled(VoxelDrivenProjector(image, g); detector=cell, execution=:fused)
  @test_throws ArgumentError sampled(JosephProjector(image, g); detector=DetectorSampling(JitteredPoints(2)), execution=:sequential)
  @test_throws ArgumentError sampled(VoxelDrivenProjector(image, g); detector=DetectorSampling(RandomPoints(3)))
  @test_throws ArgumentError sampled(JosephProjector(image, g); detector=cell, execution=:fast)
  @test_throws ArgumentError sampled(JosephProjector(image, g); detector=RegularPoints(2))
  # images with one layer: offsets along u only, strategies with several rows refused
  slab = GridGeometry((16, 14); center=(0, 0))
  g2 = circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=80, nu=24, nv=1, du=1.5)
  @test_throws ArgumentError sampled(VoxelDrivenProjector(slab, g2); detector=DetectorSampling(RegularPoints(2, 2)))
  @test sampled(VoxelDrivenProjector(slab, g2); detector=DetectorSampling(RegularPoints(3, 1))) isa SampleSum
end

# Fused and sequential detector sampling compute the same mean. The fused path ends a ray at
# cell_ray(g, cu + du, cv + dv), the sequential one at the cell of a geometry with a shifted center:
# the end points differ by the rounding of coordinates up to about 100 (100 eps), which changes the
# length in each crossed voxel by at most twice that. Per data element the difference is then at
# most 2 * 100 eps times the voxels crossed (at most the sum of the image dimensions) times the
# largest voxel value (1 here), plus the rounding of the sum over the rays. One detector point gives
# the projector itself (the rounding of the sum).
@testitem "Sampled: fused and sequential agree" tags = [:operators, :sampling] setup = [SamplingProblem] begin
  image = sampling_image()
  x = rand(size(image)...)
  cell = DetectorSampling(RegularPoints(2, 2); weights=GaussianWeights(0.4))
  bound = 2 * 100 * eps() * sum(size(image)) * maximum(x) + 32 * eps() * maximum(x) * sum(size(image))
  for detector in (:flat, :arc), P in (SiddonProjector, JosephProjector)
    op = P(image, sampling_scan(detector); eltype=Float64)
    @test maximum(abs.(sampled(op; detector=cell, execution=:fused) * x .- sampled(op; detector=cell, execution=:sequential) * x)) <= bound
    @test isapprox(sampled(op; detector=DetectorSampling(RegularPoints(1))) * x, op * x; rtol=eps())
  end
end

# SampleSum and SampleStack are exact adjoints of their products (dot-product test, relative bound
# from the rounding of the sums: 1e-12 in Float64); the stack weighted with its weights is the sum;
# subsets are the rows of the views; masks and adapt carry over.
@testitem "Sampled: operators" tags = [:operators, :sampling] setup = [SamplingProblem] begin
  image = sampling_image()
  x = rand(size(image)...)
  cell = DetectorSampling(RegularPoints(2); weights=GaussianWeights(0.5))
  for detector in (:flat, :arc), P in (SiddonProjector, JosephProjector, VoxelDrivenProjector)
    op = P(image, sampling_scan(detector); eltype=Float64)
    A = sampled(op; detector=cell, execution=:sequential)
    y = rand(datasize(A)...)
    @test isapprox(dot(A * x, y), dot(x, adjoint(A) * y); rtol=1e-12)
    B = stacked(op; detector=cell)
    yb = rand(datasize(B)...)
    @test size(B * x) == (datasize(op)..., 4) && isapprox(dot(B * x, yb), dot(x, adjoint(B) * yb); rtol=1e-12)
    w = CTOperators.sample_weights(B)
    @test isapprox(sum(reshape(w[k], 1, 1, :) .* (B * x)[:, :, :, k] for k in 1:4), A * x; rtol=1e-12)
    # the sum of the stack: with its own weights the sampled operator, with weights per data element
    # the weighted sum of the projections and its exact adjoint
    @test isapprox(SampleSum(B, w) * x, A * x; rtol=1e-12)
    wd = [rand(datasize(op)...) for _ in 1:4]
    W = SampleSum(B, wd)
    @test isapprox(W * x, sum(wd[k] .* (B * x)[:, :, :, k] for k in 1:4); rtol=1e-12)
    @test isapprox(dot(W * x, y), dot(x, adjoint(W) * y); rtol=1e-12)
    @test_throws DimensionMismatch SampleSum(B, wd[1:3])
    @test_throws DimensionMismatch SampleSum(B, [rand(3) for _ in 1:4])
    @test isapprox(subset(A, [2, 4]) * x, (A * x)[:, :, [2, 4]]; rtol=1e-12)
  end
  masked = JosephProjector(image, sampling_scan(:flat); eltype=Float64, imagemask=rand(size(image)...) .> 0.3,
                           raymask=rand(24, 20, 5) .> 0.3)
  A = sampled(masked; detector=cell, execution=:sequential)
  rays = CTOperators.ray_mask(masked)
  @test iszero((A * x)[.!rays])
  @test iszero((adjoint(A) * rand(datasize(A)...))[.!CTOperators.image_mask(masked)])
  # Float32 operator: the projections agree within the Float32 rounding of the projector (sqrt(eps))
  A32 = adapt(Array{Float32}, A)
  @test eltype(A32) == Float32 && isapprox(A32 * Float32.(x), A * x; rtol=sqrt(eps(Float32)))
end

# A focal spot with every projector: what is refused, the exact adjoint, the stack, subsets and masks. Rounding of the
# sums as in "Sampled: operators"; the fused and the sequential detector samples as in "Sampled: fused and
# sequential agree".
@testitem "Sampled: focal spot" tags = [:operators, :sampling] setup = [SamplingProblem] begin
  image = sampling_image()
  x = rand(size(image)...)
  spot = FocalSpot(1.5; points=RegularPoints(2), weights=GaussianWeights(0.5))
  cell = DetectorSampling(RegularPoints(2))
  # no source in a parallel beam, no kernel that samples it
  par = parallel_beam(; angles=range(0, pi, 4), nu=24, nv=20, du=1.0)
  @test_throws ArgumentError sampled(JosephProjector(image, par); source=spot)
  @test_throws ArgumentError sampled(JosephProjector(image, sampling_scan(:flat)); source=spot, execution=:fused)
  # images with one layer: offsets along u only, strategies with several rows refused
  slab = GridGeometry((16, 14); center=(0, 0))
  fan = JosephProjector(slab, circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=80, nu=24, nv=1, du=1.5))
  @test_throws ArgumentError sampled(fan; source=FocalSpot(1.0; points=RegularPoints(2, 2)))
  @test_throws ArgumentError sampled(fan; source=FocalSpot(1.0; points=DiskPoints(2)))
  @test sampled(fan; source=FocalSpot(1.0; points=RegularPoints(3, 1))) isa SampleSum
  bound = 2 * 100 * eps() * sum(size(image)) * maximum(x) + 32 * eps() * maximum(x) * sum(size(image))
  for detector in (:flat, :arc), P in (SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector)
    op = P(image, sampling_scan(detector); eltype=Float64)
    A = sampled(op; source=spot, detector=P === DistanceDrivenProjector ? nothing : cell)
    y = rand(datasize(A)...)
    @test isapprox(dot(A * x, y), dot(x, adjoint(A) * y); rtol=1e-12)
    @test isapprox(subset(A, [2, 4]) * x, (A * x)[:, :, [2, 4]]; rtol=1e-12)
    B = stacked(op; source=spot)
    @test size(B * x) == (datasize(op)..., 4)
    @test isapprox(SampleSum(B, CTOperators.sample_weights(B)) * x, sampled(op; source=spot) * x; rtol=1e-12)
    P in (SiddonProjector, JosephProjector) || continue
    @test maximum(abs.(A * x .- sampled(op; source=spot, detector=cell, execution=:sequential) * x)) <= bound
    @test isapprox(sampled(op; source=FocalSpot(0.0; points=RegularPoints(3))) * x, op * x; rtol=9 * eps())
  end
end

# The back projections by voxels and by rays agree with a focal spot, too. The sources of a flat detector give plain
# cone beams, which go by voxels; those of a detector on an arc go by rays.
@testitem "Sampled: focal spot, back projection by voxels" tags = [:operators, :sampling, :gpu] setup = [Backends, SamplingProblem] begin
  image = sampling_image()
  spot = FocalSpot(1.5; points=DiskPoints(2, 3))
  for arrayType in arrayTypes, T in floatTypes, P in (SiddonProjector, JosephProjector),
      cell in (nothing, DetectorSampling(RegularPoints(2)))
    g = sampling_scan(:flat)
    y = adapt(arrayType{T}, rand(T, datasize(g)))
    rays, voxels = (sampled(P(image, g; eltype=T, storage=arrayType, launch=LaunchConfig(; backprojection)); source=spot,
                            detector=cell) for backprojection in (:rays, :voxels))
    @test all(op -> isnothing(op.buffers), rays.ops) && !any(op -> isnothing(op.buffers), voxels.ops)
    @test isapprox(Array(adjoint(voxels) * y), Array(adjoint(rays) * y); rtol=100eps(T))
    arc = sampled(P(image, sampling_scan(:arc); eltype=T, storage=arrayType); source=spot, detector=cell)
    @test all(op -> isnothing(op.buffers), arc.ops)
  end
end

# The blur of a box spot on one voxel. With the voxel-driven projector and UnitScale the response of
# a voxel in a view is the bilinear hat around its projection (cu, cv); the spot parallel to the
# detector shifts it by -(t - 1) times the source offset, t the magnification, the same for all
# source points. So the exact response averages the hat over a box of b = f (t - 1) / |u| cells,
# A(x) = (H(x + b/2) - H(x - b/2)) / b with H the integral of the hat, per direction. The sequential
# path with n x n regular points is the midpoint rule for that average: exact where the hat is
# linear, each of its three kinks adds at most h^2 |slope jump| / 8 (h = b / n; jumps 1, 2, 1), so a
# factor differs by at most h^2 / (2b), the product by the sum of both plus their product.
@testitem "Sampled: focal spot blur" tags = [:operators, :sampling] setup = [SamplingProblem] begin
  using CTOperators: project_point, VoxelGrid
  H(x) = x <= -1 ? 0.0 : x <= 0 ? (x + 1)^2 / 2 : x <= 1 ? 1 - (1 - x)^2 / 2 : 1.0
  A(x, b) = (H(x + b / 2) - H(x - b / 2)) / b
  image = GridGeometry((9, 9, 9); center=(0, 0, 0))
  g = circular_cone_beam(; angles=range(0, 2pi, 4)[1:3], dso=40, dsd=80, nu=40, nv=40, du=1.5)
  grid = VoxelGrid{Float64}(image)
  fu, fv = 3.0, 2.0
  op = VoxelDrivenProjector(image, g; eltype=Float64, scale=UnitScale())
  for q in ((5, 5, 5), (2, 7, 3))
    x = zeros(9, 9, 9)
    x[q...] = 1
    p = grid.first .+ (collect(q) .- 1) .* grid.deltas
    for n in (4, 8, 16)
      y = sampled(op; source=FocalSpot(fu, fv; points=RegularPoints(n))) * x
      for k in 1:3
        h = project_point(CTOperators.projection_geometry(op), p, k)
        bu, bv = fu * (h.magnification - 1) / 1.5, fv * (h.magnification - 1) / 1.5
        exact = [A(iu - h.cu, bu) * A(iv - h.cv, bv) for iu in 1:40, iv in 1:40]
        eu, ev = (bu / n)^2 / (2bu), (bv / n)^2 / (2bv)
        @test maximum(abs.(y[:, :, k] .- exact)) <= eu + ev + eu * ev + 1e-12
        @test isapprox(sum(y[:, :, k]), 1; atol=1e-12)      # the weights of one voxel and view sum to 1
      end
    end
  end
end

# On every device and element type under test: the sampled operators give the projections of the
# Float64 operator on the CPU within the Float32 rounding of the projectors (sqrt(eps(T))), on the
# device of the projector.
@testitem "Sampled: devices" tags = [:operators, :sampling, :gpu] setup = [Backends, SamplingProblem] begin
  image = sampling_image()
  x = rand(size(image)...)
  spot = FocalSpot(1.5; points=DiskPoints(2, 3), weights=GaussianWeights(0.5))
  for arrayType in arrayTypes, T in floatTypes, detector in (:flat, :arc), (source, cell) in (
        (nothing, DetectorSampling(RegularPoints(2); weights=GaussianWeights(0.5))),
        (spot, DetectorSampling(RegularPoints(2)))),
      P in (JosephProjector, VoxelDrivenProjector)
    @testset "$P, $detector, $(isnothing(source) ? "cells" : "spot and cells"), $arrayType{$T}" begin
      g = sampling_scan(detector)
      ref = sampled(P(image, g; eltype=Float64); source, detector=cell)
      A = sampled(P(image, g; eltype=T, storage=arrayType); source, detector=cell)
      y = rand(datasize(ref)...)
      fx = A * adapt(arrayType{T}, x)
      @test fx isa arrayType && eltype(fx) == T && isapprox(Array(fx), ref * x; rtol=sqrt(eps(T)))
      @test isapprox(Array(adjoint(A) * adapt(arrayType{T}, y)), adjoint(ref) * y; rtol=sqrt(eps(T)))
      B = stacked(P(image, g; eltype=T, storage=arrayType); source, detector=cell)
      @test isapprox(Array(B * adapt(arrayType{T}, x)), stacked(P(image, g; eltype=Float64); source, detector=cell) * x; rtol=sqrt(eps(T)))
    end
  end
end
