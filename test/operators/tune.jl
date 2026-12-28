# The choice of a LaunchConfig by measurement (operators/launch/tune.jl). The times differ from run to run, so the tests do not
# depend on what is chosen.

@testitem "tune: the choice" tags = [:operators] begin
  using CTOperators: fastest
  times = Dict(:a => 1.0, :b => 0.97, :c => 0.9, :d => 0.88)
  @test fastest(c -> times[c], [:a, :b]) == :a             # not 5 % faster
  @test fastest(c -> times[c], [:a, :b, :c, :d]) == :c
  @test fastest(c -> times[c], [:d, :c, :a]) == :d
  calls = Symbol[]
  fastest(c -> (push!(calls, c); times[c]), [:a, :b, :c])
  @test calls == [:a, :b, :c]                              # each candidate is measured once
end

@testitem "tune: configurations and projectors" tags = [:operators, :gpu] setup = [Backends] begin
  using CTOperators: tune
  image = GridGeometry((12, 11, 10); center=(0, 0, 0))
  geometry = circular_cone_beam(; angles=range(0, 2pi, 7)[1:6], dso=30, dsd=60, nu=9, nv=7, du=2, dv=2)
  rays = RayList(geometry)
  layer, view = (11 + 3) * 10 * 4, 9 * 7 * 4               # bytes in Float32
  for arrayType in arrayTypes
    x = adapt(arrayType, rand(Float32, size(image)))
    for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector)
      reference = P(image, geometry; storage=arrayType)
      y = reference * x
      raymask = rand(datasize(geometry)...) .> 0.2
      op = P(image, geometry; storage=arrayType, launch=:tune, raymask)
      @test op.launch isa LaunchConfig
      @test isapprox(Array(op * x), Array(y) .* raymask; rtol=1e-4)
      masked = P(image, geometry; storage=arrayType, raymask)
      @test isapprox(Array(adjoint(op) * y), Array(adjoint(masked) * y); rtol=1e-4)
      @test subset(op, 1:2).launch === op.launch
      launch = tune(P, image, geometry; storage=arrayType, maxbuffer=67 * layer)
      @test isnothing(launch.buffersize) || launch.buffersize <= 67 * layer
      # no room for a buffer: whole rays, and the back projection by rays
      if P !== VoxelDrivenProjector
        launch = tune(P, image, geometry; storage=arrayType, maxbuffer=view - 1)
        @test (launch.forwardprojection, launch.backprojection, launch.buffersize) == (:rays, :rays, nothing)
      end
      @test_throws ArgumentError P(image, geometry; storage=arrayType, launch=:fast)
      @test_throws ArgumentError tune(P, image, geometry; storage=arrayType, maxbuffer=0)
    end
    # ray lists have no back projection by voxels
    @test tune(JosephProjector, image, rays; storage=arrayType).backprojection === :rays
    @test tune(SiddonProjector, GridGeometry((12, 11)), rays; storage=arrayType) isa LaunchConfig
  end
end
