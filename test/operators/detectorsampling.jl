# Detector sampling (sampled with a DetectorSampling) in the kernels of Siddon and Joseph averages
# the line integrals of the subrays of each detector cell with normalized weights, with the exact
# adjoint, on every device (random positions from a hash, so the same everywhere).

@testsnippet CellProblem begin
  using LinearAlgebra
  # the projector op with several rays per cell, sampled in its kernel
  cells(op, points; weights=UniformWeights()) = sampled(op; detector=DetectorSampling(points; weights), execution=:fused)
  # a small volume, detector cells larger than the voxels
  image = GridGeometry((12, 10, 6); spacing=(1.0, 1.1, 0.9), center=(-0.2, 0.11, -0.27))
  cone(; nu=6, nv=3, du=2.6, dv=2.4) =
    circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=70, nu, nv, du, dv)
  parallel(; nu=6, nv=3, du=2.2, dv=2.0) = parallel_beam(; angles=range(0, pi, 6)[1:5], nu, nv, du, dv)
  arc(; nu=6, nv=3, du=2.6, dv=2.4) =
    circular_cone_beam(; angles=range(0, 2pi, 6)[1:5], dso=40, dsd=70, nu, nv, du, dv, detector=:arc)
  # the mean over blocks of su x sv cells of data of a detector of su nu x sv nv cells
  function block_mean(y, su, sv)
    nu, nv, nk = div(size(y, 1), su), div(size(y, 2), sv), size(y, 3)
    dropdims(sum(reshape(y, su, nu, sv, nv, nk); dims=(1, 3)); dims=(1, 3)) ./ (su * sv)
  end
end

@testitem "Detector sampling: regular points are a finer detector" tags = [:operators, :sampling] setup = [CellProblem] begin
  # the subcell centers of RegularPoints(su, sv) are the cell centers of a detector with su x sv
  # times the cells, so with uniform weights the projection is the block mean of that detector's
  # (on the arc detector the angle about the source is linear in the position, so also there)
  su, sv = 3, 2
  for (coarse, fine) in ((cone(), cone(; nu=18, nv=6, du=2.6 / 3, dv=1.2)),
                         (arc(), arc(; nu=18, nv=6, du=2.6 / 3, dv=1.2)),
                         (parallel(), parallel(; nu=18, nv=6, du=2.2 / 3, dv=1.0))),
      P in (SiddonProjector, JosephProjector)
    op = cells(P(image, coarse; eltype=Float64), RegularPoints(su, sv))
    x = rand(size(image)...)
    @test isapprox(op * x, block_mean(P(image, fine; eltype=Float64) * x, su, sv))
  end
end

@testitem "Detector sampling: weights" tags = [:operators, :sampling] setup = [CellProblem] begin
  x = rand(size(image)...)
  for P in (SiddonProjector, JosephProjector)
    plain = P(image, cone(); eltype=Float64)
    # one point at the center (any weight) is the plain projector
    @test isapprox(cells(P(image, cone(); eltype=Float64), Points([0.0; 0.0;;]); weights=GaussianWeights(0.2)) * x, plain * x)
    # weights are normalized: equal points with Gaussian weights give the plain projection
    @test isapprox(cells(P(image, cone(); eltype=Float64), Points([0.0 0.0; 0.0 0.0]); weights=GaussianWeights(0.3)) * x, plain * x)
    # Gaussian weights with a large width are uniform
    uniform = cells(P(image, cone(); eltype=Float64), JitteredPoints(2, 2; seed=5))
    wide = cells(P(image, cone(); eltype=Float64), JitteredPoints(2, 2; seed=5); weights=GaussianWeights(1e4))
    @test isapprox(wide * x, uniform * x)
  end
end

@testitem "Detector sampling: adjoint and devices" tags = [:operators, :sampling, :gpu] setup = [Backends, CellProblem] begin
  using Adapt
  for P in (SiddonProjector, JosephProjector),
      (g, pts) in ((cone(), JitteredPoints(2, 3; seed=1)), (arc(), RegularPoints(2)), (parallel(), RandomPoints(5; seed=2)), (cone(), GaussianPoints(4, 0.3; seed=6))),
      arrayType in arrayTypes, T in floatTypes
    @testset "$P, $(nameof(typeof(pts))), $arrayType{$T}" begin
      op = cells(P(image, g; eltype=T, storage=arrayType), pts; weights=GaussianWeights(0.4))
      ref = cells(P(image, g; eltype=Float64), pts; weights=GaussianWeights(0.4))
      x, y = rand(size(image)...), rand(datasize(g)...)
      # the same subrays on every device and in both precisions
      @test isapprox(Array(op * adapt(arrayType{T}, x)), ref * x; rtol=sqrt(eps(T)))
      @test isapprox(Array(adjoint(op) * adapt(arrayType{T}, y)), adjoint(ref) * y; rtol=sqrt(eps(T)))
      xd, yd = adapt(arrayType{T}, rand(T, size(image)...)), adapt(arrayType{T}, rand(T, datasize(g)...))
      @test isapprox(sum(vec(op * xd) .* vec(yd)), sum(vec(xd) .* vec(adjoint(op) * yd)); rtol=100eps(T))
    end
  end
end

@testitem "Detector sampling: subset and ray mask" tags = [:operators, :sampling] setup = [CellProblem] begin
  using CTOperators: ray_mask
  g = cone()
  raymask = rand(datasize(g)...) .> 0.3
  op = cells(JosephProjector(image, g; eltype=Float64, raymask), JitteredPoints(2; seed=9))
  x = rand(size(image)...)
  y = op * x
  # a subset of views gives the same rows (same random positions)
  @test isapprox(subset(op, [2, 4]) * x, y[:, :, [2, 4]])
  # masked data elements skip all their subrays
  @test all(iszero, y[.!raymask])
  # the default launch tiles the detector also with several rays per cell; results do not depend on it
  tiled = cells(JosephProjector(image, g; eltype=Float64, raymask, launch=LaunchConfig(; layout=(4, 2))),
                JitteredPoints(2; seed=9))
  @test isapprox(tiled * x, y)
end

# A 2D image is one voxel layer along z: the projectors keep the subrays in the image plane (offsets
# along u only), for flat and arc detectors; 3D images keep offsets along v
@testitem "Detector sampling: 2D images" tags = [:operators, :sampling] setup = [CellProblem] begin
  using CTOperators: subray, cell_ray, pixel_index, point_offset, InPlane, FullCell
  image2 = GridGeometry((24, 20); center=(0, 0))
  fan(detector) =
    circular_cone_beam(; angles=range(0, 2pi, 9)[1:8], dso=40, dsd=70, nu=10, nv=1, du=3.0, dv=3.0, detector)
  pts = JitteredPoints(4, 1; seed=3)
  for g in (fan(:flat), fan(:arc), parallel_beam(; angles=range(0, pi, 9)[1:8], nu=10, nv=1, du=3.0, dv=3.0))
    s = projection_geometry(cells(SiddonProjector(image2, g; eltype=Float64), pts))
    @test s.span isa InPlane && projection_geometry(cells(SiddonProjector(image, g; eltype=Float64), pts)).span isa FullCell
    # every subray ends at its jittered position along u, in the row of the cell centers
    for i in 1:nrays(g), k in 1:4
      iu, iv, view = pixel_index(i, 10, 1)
      du, _ = point_offset(pts, Float64, iu, iv, view, k)
      a, b, _ = subray(s, i, k)
      @test all(isapprox.((a, b), cell_ray(g, iu + du, 1.0, view)))
    end
  end
  # the projection is the mean of the projections of the subrays as single rays (a ray list): the
  # in-plane subrays see the image like any ray in the plane
  x = rand(24, 20)
  for g in (fan(:flat), fan(:arc)), P in (SiddonProjector, JosephProjector)
    s = projection_geometry(cells(P(image2, g; eltype=Float64), pts))
    rays = [subray(s, i, k) for k in 1:4, i in 1:nrays(g)]
    list = RayList(stack(vec([r[1] for r in rays])), stack(vec([r[2] for r in rays])); datasize=(4, nrays(g)))
    expected = reshape(sum(P(image2, list; eltype=Float64) * x; dims=1) ./ 4, datasize(g))
    @test isapprox(cells(P(image2, g; eltype=Float64), pts) * x, expected)
  end
  # subcells along v would collapse onto the plane
  @test_throws ArgumentError cells(SiddonProjector(image2, fan(:flat)), RegularPoints(2, 2))
  # a 3D image of one layer is treated like a 2D image
  layer = GridGeometry((24, 20, 1); center=(0, 0, 0))
  @test projection_geometry(cells(SiddonProjector(layer, fan(:flat)), pts)).span isa InPlane
  @test isapprox(cells(JosephProjector(layer, fan(:flat); eltype=Float64), pts) * reshape(x, 24, 20, 1),
                 cells(JosephProjector(image2, fan(:flat); eltype=Float64), pts) * x)
end

# Strategies are open: types of other packages only subtype AbstractPoints and AbstractWeights and
# add a method each
@testitem "Detector sampling: own strategies" tags = [:operators, :sampling] setup = [CellProblem] begin
  struct Cross{K} <: AbstractPoints{K}
    reach::Float64
  end
  CTOperators.point_offset(p::Cross, ::Type{T}, iu, iv, view, k) where {T} =
    isodd(k) ? (T(p.reach) * (k - 2), zero(T)) : (zero(T), T(p.reach) * (k - 3))
  struct Linear <: AbstractWeights end
  CTOperators.subray_weight(::Linear, du, dv) = 1 - abs(du) - abs(dv)

  g = cone()
  x, y = rand(size(image)...), rand(datasize(g)...)
  for P in (SiddonProjector, JosephProjector)
    op = cells(P(image, g; eltype=Float64), Cross{4}(0.25); weights=Linear())
    # the weights are equal at equal distance from the center: the same as given points
    @test isapprox(op * x, cells(P(image, g; eltype=Float64), Points([-0.25 0.0 0.25 0.0; 0.0 -0.25 0.0 0.25])) * x)
    @test isapprox(sum((op * x) .* y), sum(x .* (adjoint(op) * y)))
  end
  @test_throws MethodError DetectorSampling([0.0; 0.0;;])
end
