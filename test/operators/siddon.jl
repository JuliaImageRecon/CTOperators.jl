@testitem "Siddon: contract" tags = [:siddon, :gpu] setup = [Backends, Contract] begin
  contract_tests(SiddonProjector, arrayTypes, floatTypes)
end

@testitem "Siddon: operator interface" tags = [:siddon] begin
  using LinearAlgebra
  image = GridGeometry((6, 5, 4); center=(0, 0, 0))
  g = circular_cone_beam(; angles=range(0, 2pi, 4)[1:3], dso=20, dsd=40, nu=7, nv=5, du=1.0)
  op = SiddonProjector(image, g; eltype=Float64)
  @test size(op) == (7 * 5 * 3, 6 * 5 * 4) && size(op, 1) == 105 && size(op, 3) == 1
  @test imagesize(op) == (6, 5, 4) && datasize(op) == (7, 5, 3)
  @test image_geometry(op) === image && projection_geometry(op) isa ConeBeam{Float64}
  @test adjoint(adjoint(op)) === op && transpose(op) isa AdjointCTOperator
  @test size(adjoint(op)) == reverse(size(op))

  # vectors in, vectors out (RegularizedLeastSquares); shaped arrays in, shaped arrays out
  x = rand(6, 5, 4)
  @test op * vec(x) == vec(op * x) && size(op * x) == datasize(op)
  y = op * x
  @test mul!(similar(vec(y)), op, vec(x)) == vec(y)
  # the back projection adds with atomics, so with several threads the order (and rounding) varies
  @test isapprox(adjoint(op) * vec(y), vec(adjoint(op) * y); rtol=1e-12)
  @test_throws DimensionMismatch op * rand(10)
  @test_throws DimensionMismatch mul!(rand(3), op, x)

  # element type and storage of the stored geometry
  op32 = SiddonProjector(image, g)
  @test eltype(op32) == Float32 && eltype(projection_geometry(op32)) == Float32
  @test eltype(op32 * Float32.(x)) == Float32
end

# Siddon's weights are exact intersection lengths, so the projection of an object that is a union
# of voxels equals its analytic line integrals (ImagePhantoms) to rounding error.
@testitem "Siddon: exact for voxel-aligned cuboids" tags = [:siddon] setup = [Rays] begin
  using Tomograms
  using ImagePhantoms: cuboid, radon
  for (image, block) in ((GridGeometry((12, 10, 8); spacing=(1.0, 0.8, 1.25), center=(-0.5, 0.0, 0.0)),
                          (3:9, 2:6, 4:7)),
                         (GridGeometry((14, 12); spacing=(1.0, 0.75), center=(0, 0)), (4:11, 3:10, 1:1)))
    # the cuboid covering the voxels of the block, value 2
    lims = [extrema(axiscoords(image, d)[block[d]]) for d in 1:ndims(image)]
    deltas = collect(Tomograms.spacing(image))
    if ndims(image) == 2   # a 2D image is one voxel of thickness 1 at z = 0
      push!(lims, (0.0, 0.0)); push!(deltas, 1.0)
    end
    center = Tuple((l[1] + l[2]) / 2 for l in lims)
    width = Tuple(l[2] - l[1] + abs(d) for (l, d) in zip(lims, deltas))
    ob = cuboid(center, width, (0, 0, 0), 2.0)
    x = zeros(size(image))
    x[block[1:length(size(image))]...] .= 2

    geometries = Any[parallel_beam(; angles=range(0, pi, 9)[1:8], nu=21, nv=length(size(image)) == 3 ? 15 : 1,
                                du=0.7, dv=0.7, offset_u=0.3)]
    length(size(image)) == 3 &&
      push!(geometries, helical_cone_beam(; angles=range(0, 2pi, 7), pitch=6, dso=40, dsd=80, nu=25, nv=19, du=1.1))
    for g in geometries
      op = SiddonProjector(image, g; eltype=Float64)
      exact = [radon(ob)(line_coordinates(a, b)...) for (a, b) in allrays(g)]
      @test isapprox(vec(op * x), exact; atol=1e-10 * maximum(exact))
    end
  end
end

@testitem "Siddon: segments and ray directions" tags = [:siddon] begin
  using LinearAlgebra
  image = GridGeometry((10, 10, 10); center=(0, 0, 0))
  ones3 = ones(10, 10, 10)
  # a segment inside the volume integrates its own length; one leaving it the part inside
  # (the volume is [-5, 5]^3)
  starts = [-2.0 1.0 0.3; 0.5 -3.0 0.2; 1.0 2.0 0.1]
  ends = [3.0 1.5 9.0; 2.0 4.0 0.2; -1.0 -2.5 0.1]
  op = SiddonProjector(image, RayList(starts, ends); eltype=Float64)
  y = op * ones3
  @test isapprox(y[1], norm(ends[:, 1] - starts[:, 1]))
  @test isapprox(y[2], norm(ends[:, 2] - starts[:, 2]))
  @test isapprox(y[3], 5.0 - 0.3)

  # reversing the rays does not change the projection
  x = rand(10, 10, 10)
  rays = RayList(rand(3, 50) .* 30 .- 15, rand(3, 50) .* 30 .- 15)
  reversed = RayList(rays.ends, rays.starts)
  @test isapprox(SiddonProjector(image, rays; eltype=Float64) * x, SiddonProjector(image, reversed; eltype=Float64) * x)

  # axis-aligned rays through voxel centers sum the column, times the voxel size
  g = parallel_beam(; angles=[0.0], nu=10, nv=10, du=1.0)   # rays along +y
  opy = SiddonProjector(GridGeometry((10, 10, 10); spacing=(1.0, 2.0, 1.0), center=(0, 0, 0)), g; eltype=Float64)
  @test isapprox(opy * x, 2 * dropdims(sum(x; dims=2); dims=2))
end

# a flipped axis (negative voxel size) with the image reversed along it is the same object (no ray
# in a plane between voxels, see the contract tests)
@testitem "Siddon: flipped axes" tags = [:siddon] begin
  g = helical_cone_beam(; angles=range(0, 2pi, 5), pitch=3, dso=30, dsd=60, nu=11, nv=9, du=1.3, offset_u=0.23)
  x = rand(8, 7, 6)
  op = SiddonProjector(GridGeometry((8, 7, 6); center=(0, 0, 0)), g; eltype=Float64)
  flipped = SiddonProjector(GridGeometry((8, 7, 6); center=(0, 0, 0), direction=[-1 0 0; 0 1 0; 0 0 1]), g;
                            eltype=Float64)
  @test isapprox(flipped * reverse(x; dims=1), op * x)
end

# The projection of a voxelised ellipsoid approaches its analytic line integrals as the voxels
# shrink: the error is that of the voxel representation of the object's boundary (first order in
# the voxel size), not of Siddon's weights. Measured: relative errors 0.103, 0.049, 0.024 for
# n = 16, 32, 64 (oversampling 4).
@testitem "Siddon: smooth phantom converges" tags = [:siddon] setup = [Rays] begin
  using Tomograms: axiscoords
  using ImagePhantoms: ellipsoid, phantom, radon
  ob = [ellipsoid((1.0, -0.5, 0.5), (6.0, 4.0, 5.0), (0.3, 0, 0), 1.0)]
  g = helical_cone_beam(; angles=range(0, 2pi, 5), pitch=4, dso=40, dsd=80, nu=31, nv=25, du=0.8)
  exact = [radon(ob)((line_coordinates(a, b))...) for (a, b) in allrays(g)]
  errors = map((16, 32)) do n
    image = GridGeometry((n, n, n); spacing=(16 / n, 16 / n, 16 / n), center=(0, 0, 0))
    x = phantom(axiscoords(image, 1), axiscoords(image, 2), axiscoords(image, 3), ob, 4)
    norm(vec(SiddonProjector(image, g; eltype=Float64) * x) - exact) / norm(exact)
  end
  @test errors[1] < 0.15
  @test errors[2] < errors[1] / 1.8
end

@testitem "Siddon: normalizations" tags = [:siddon] begin
  image = GridGeometry((9, 8, 7); center=(0, 0, 0))
  g = helical_cone_beam(; angles=range(0, 2pi, 6), pitch=3, dso=25, dsd=50, nu=15, nv=11, du=1.0)
  op = SiddonProjector(image, g; eltype=Float64)
  r, c = rowsums(op), colsums(op)
  # both sum all weights; weights are lengths, never negative; rays that miss have none
  @test isapprox(sum(r), sum(c))
  @test all(>=(0), r) && all(>=(0), c)
  @test any(iszero, r) && maximum(r) <= sqrt(9^2 + 8^2 + 7^2) + 1e-12
end

@testitem "Siddon: subset and adapt" tags = [:siddon] begin
  using Adapt
  image = GridGeometry((8, 8, 6); center=(0, 0, 0))
  g = circular_cone_beam(; angles=range(0, 2pi, 9)[1:8], dso=25, dsd=50, nu=12, nv=9, du=1.0)
  op = SiddonProjector(image, g; eltype=Float64)
  x = rand(8, 8, 6)
  views = [2, 5, 7]
  # the projector of a subset of views computes those views of the full projection
  @test isapprox(subset(op, views) * x, (op * x)[:, :, views])
  op32 = adapt(Array{Float32}, op)
  @test op32 isa SiddonProjector{Float32} && image_geometry(op32) === image
  @test_throws MethodError subset(SiddonProjector(image, RayList(rand(3, 4), rand(3, 4))), [1])
end

# Every ray in Float32 agrees with Float64 to Float32 accuracy. Regression: an entry point within
# rounding of a plane between voxels put the start voxel and the plane counter one apart, shifting
# all later voxels of that axis (errors of 10-30 % on single rays, invisible in the norm over all
# rays). The rays enter through the face x = min at heights y, z exactly on planes between voxels,
# with large voxel coordinates (in Float32 they land within rounding of the plane on either side).
@testitem "Siddon: Float32 rays entering on planes" tags = [:siddon] begin
  using Tomograms: axiscoords
  using Random
  Random.seed!(1)
  image = GridGeometry((64, 128, 128); center=(-0.375, -0.125, 0.25))   # planes exact in Float32
  planes(d) = axiscoords(image, d)[1:end-1] .+ 0.5   # world positions of the planes between voxels
  xmin = axiscoords(image, 1)[1] - 0.5
  nr = 2000
  starts = zeros(3, nr); ends = zeros(3, nr)
  for r in 1:nr
    entry = [xmin, rand(planes(2)), rand(planes(3))]
    dir = [1.0, 2rand() - 1, 2rand() - 1]
    starts[:, r] = entry - 50dir
    ends[:, r] = entry + 300dir
  end
  g = RayList(starts, ends)
  x = rand(64, 128, 128)
  y64 = SiddonProjector(image, g; eltype=Float64) * x
  y32 = SiddonProjector(image, g; eltype=Float32) * Float32.(x)
  @test maximum(abs.(y32 .- y64)) < 1e-4 * maximum(y64)
end

@testitem "Siddon: rays almost along a voxel boundary" tags = [:siddon] begin
  using Random
  # an even number of voxels and an odd number of cells: central rays run along a plane between voxels up
  # to rounding, and the rounded crossings of that plane can lie anywhere on the ray
  for n in (40, 128), scan in (:circular, :helical)
    image = GridGeometry((n, n, 8); center=(0, 0, 0))
    settings = (; dso=2n, dsd=4n, nu=n + 1, nv=9, du=2.0, dv=2.0)
    g = scan === :circular ? circular_cone_beam(; angles=range(0, 2pi, 25)[1:24], settings...) :
        helical_cone_beam(; angles=range(0, 4pi, 25), pitch=4, z0=-4, settings...)
    op = SiddonProjector(image, g)
    chords = op * ones(Float32, size(image))
    # no negative lengths: images of values in [0, 1] give at most the length of the ray in the image
    for seed in 1:3
      y = op * rand(MersenneTwister(seed), Float32, size(image))
      @test all(>=(0), y)
      @test all(y .<= chords .* 1.001f0 .+ 1f-3)
    end
    @test all(>=(0), adjoint(op) * ones(Float32, datasize(g)))
    # the ray may count for the voxels on either side of the plane; both sides together do not depend on that
    pairs(x) = x .+ reverse(x; dims=1) .+ reverse(x; dims=2) .+ reverse(x; dims=(1, 2))
    x32 = adjoint(op) * ones(Float32, datasize(g))
    x64 = adjoint(SiddonProjector(image, g; eltype=Float64)) * ones(datasize(g))
    @test pairs(x32) ≈ pairs(x64) rtol=1e-4
  end
end

# The forward projection on GPUs (layers.jl) against the exact lengths, from the sorted crossings with all planes
@testitem "Siddon: by layers" tags = [:siddon] setup = [RayTraversal] begin
  using CTOperators: siddon_layers, siddon_segment, to_index
  function exact(x, grid, a, b, rt)
    p, d = big.(to_index(grid, a)), big.((b - a) ./ grid.deltas)
    crossings = reduce(vcat, [((0:size(x, k)) .+ 0.5 .- p[k]) ./ d[k] for k in 1:3 if !iszero(d[k])])
    lo, hi = rt isa RaySegment ? (big(0.0), big(1.0)) : extrema(crossings)
    crossings = sort!([lo; hi; filter(t -> lo < t < hi, crossings)])
    total = big(0.0)
    for (s, t) in zip(crossings, crossings[2:end])
      v = round.(Int, p + (s + t) / 2 * d)
      if t - s > 1e-30 && checkbounds(Bool, x, v...)
        total += (t - s) * x[v...]
      end
    end
    Float64(total * norm(big.(b - a)))
  end
  for dims in ((9, 7, 8), (40, 3, 2), (6, 8, 1), (1, 1, 1))
    center = (-0.375, -0.125, 0.25)
    image = GridGeometry(dims; center)
    grid = VoxelGrid{Float64}(image)
    x = rand(MersenneTwister(1), dims...)
    checked = Gather(CheckedImage(vec(x)))
    errors = map(rays_of_all_kinds(MersenneTwister(2), image, center, 1000)) do (a, b, rt)
      y = siddon_layers(checked, grid, a, b, rt)
      # A ray parallel to planes between voxels may lie in one. It counts for the same side as from plane to
      # plane, so that the forward projection fits the back projections; `exact` takes neither side of such a ray.
      parallel = any(k -> b[k] == a[k], 1:3)
      reference = parallel ? siddon_segment(checked, grid, a, b, rt) : exact(x, grid, a, b, rt)
      abs(y - reference)
    end
    @test maximum(errors) < 1e-9
    # both ways agree, also in Float32 and in the bounding box of an image mask
    imagemask = falses(dims)
    imagemask[map(n -> cld(n, 3):cld(2n, 3), dims)...] .= true
    for T in (Float32, Float64), mask in (nothing, imagemask)
      grid = VoxelGrid{T}(image, mask)
      differences = map(rays_of_all_kinds(MersenneTwister(3), image, center, 20000)) do (a, b, rt)
        ray = (T.(a), T.(b), rt)
        abs(siddon_layers(checked, grid, ray...) - siddon_segment(checked, grid, ray...))
      end
      @test maximum(differences) < 2000eps(T) * maximum(dims)
    end
  end
end

# An even number of voxels and an odd number of cells: the central rays of some views cross a plane between voxels
# at a tiny angle. Both projections have to split them at the same place.
@testitem "Siddon: adjoint for rays along voxel boundaries" tags = [:siddon, :gpu] setup = [Backends] begin
  using Random
  n = 32
  image = GridGeometry((n, n, 4); center=(0, 0, 0))
  settings = (; dso=2n, dsd=4n, nu=n + 1, nv=5, du=2.0, dv=2.0)
  scans = (parallel_beam(; angles=range(0, 2pi, 9)[1:8], nu=n + 1, nv=4, du=1.0),
           circular_cone_beam(; angles=range(0, 2pi, 9)[1:8], settings...),
           helical_cone_beam(; angles=range(0, 4pi, 17), pitch=1, z0=-1, settings...))
  for arrayType in arrayTypes, T in floatTypes, g in scans, backprojection in (:auto, :rays)
    op = SiddonProjector(image, g; eltype=T, storage=arrayType, launch=LaunchConfig(; backprojection))
    x = rand(MersenneTwister(1), T, size(image))
    y = rand(MersenneTwister(2), T, datasize(g))
    forward = Array(op * adapt(arrayType, x))
    back = Array(adjoint(op) * adapt(arrayType, y))
    @test sum(Float64.(forward) .* y) ≈ sum(Float64.(x) .* back) rtol=10eps(T)
  end
end
