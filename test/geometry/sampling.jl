# The sampling descriptions (src/geometry/sampling.jl) and the shifted geometries of their samples
# (src/geometry/shifted.jl).

@testitem "Sampling: offsets and weights" tags = [:geometry, :sampling] begin
  using CTOperators: varies_per_cell, sample_offsets, FullCell, InPlane
  @test !varies_per_cell(RegularPoints(2)) && !varies_per_cell(Points([0.0 0.1; 0.0 0.0]))
  @test varies_per_cell(JitteredPoints(2)) && varies_per_cell(RandomPoints(3)) && varies_per_cell(GaussianPoints(3, 0.2))

  # weights sum to 1 in every view (a sum of K terms: rounding K eps); jittered offsets differ
  # between views, and depend on the view number given
  cell = DetectorSampling(JitteredPoints(2, 2; seed=3); weights=GaussianWeights(0.3))
  offsets, weights = sample_offsets(cell, 1:5, FullCell())
  @test all(isapprox.(sum(weights; dims=2), 1; atol=4eps()))
  @test offsets[1][:, 1] != offsets[1][:, 2]
  @test sample_offsets(cell, 3:5, FullCell())[1][1] == offsets[1][:, 3:5]
  # an image with one layer: offsets along u only
  @test all(o -> all(iszero, o[2, :]), sample_offsets(DetectorSampling(RandomPoints(4)), 1:5, InPlane())[1])
  # regular points sit at the subcell centers, the same in every view
  offsets, weights = sample_offsets(DetectorSampling(RegularPoints(2, 1)), 1:3, FullCell())
  @test offsets[1] == repeat([-0.25, 0.0], 1, 3) && offsets[2] == repeat([0.25, 0.0], 1, 3) && all(==(0.5), weights)
end

# A shifted geometry: zero offsets give the geometry itself; detector offsets move the end of the
# rays by multiples of u and v; on an arc, project_point finds the cell of the shifted detector.
@testitem "Sampling: shifted geometries" tags = [:geometry, :sampling] begin
  using CTOperators: Shifted, shift, cell_ray, project_point
  using LinearAlgebra, StaticArrays, Adapt
  arc = circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=80, nu=24, nv=20, du=1.5, detector=:arc)
  flat = circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=80, nu=24, nv=20, du=1.5)
  par = parallel_beam(; angles=range(0, pi, 6)[1:5], nu=24, nv=20, du=1.5)
  zero_shift = Shifted(arc, zeros(2, 5))
  @test all(i -> ray(zero_shift, i) == ray(arc, i), 1:nrays(arc))
  @test datasize(zero_shift) == datasize(arc) && raytype(zero_shift) == raytype(arc)
  epsilon = randn(2, 5)
  for g in (arc, flat, par)
    s = shift(g; detector=epsilon)
    @test (s isa Shifted) == (g isa ArcConeBeam)
    for k in 1:5, (cu, cv) in ((3.0, 4.0), (12.5, 10.0))
      a1, b1 = cell_ray(s, cu, cv, k)
      a2, b2 = cell_ray(g, cu + epsilon[1, k], cv + epsilon[2, k], k)
      @test isapprox(a1, a2) && isapprox(b1, b2)
    end
  end
  @test shift(flat) === flat && shift(arc) === arc && shift(par) === par
  # subset and adapt keep the offsets of the views
  s = Shifted(arc, epsilon)
  @test all(i -> ray(subset(s, [2, 4]), i) == ray(Shifted(subset(arc, [2, 4]), epsilon[:, [2, 4]]), i),
            1:nrays(subset(arc, [2, 4])))
  s32 = adapt(Array{Float32}, s)
  @test s32 isa Shifted{Float32} && s32.detector == Float32.(epsilon)
  # on the arc: the ray of the hit passes through p, the hit is that of the arc minus the offset
  # (coordinates up to about 100, some 40 operations of relative rounding each: 1e-10 in Float64)
  for k in 1:5, _ in 1:20
    p = SVector{3}(10 .* (rand(3) .- 0.5))
    h, r = project_point(s, p, k), project_point(arc, p, k)
    a, b = cell_ray(s, h.cu, h.cv, k)
    d = normalize(b - a)
    @test h.ok && norm((p - a) - dot(p - a, d) * d) < 1e-10
    @test h.cu == r.cu - epsilon[1, k] && h.cv == r.cv - epsilon[2, k] && h.density == r.density
  end
end
