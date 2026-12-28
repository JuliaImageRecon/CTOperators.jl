# The forward projection by blocks (operators/launch/blocks.jl) against the one over whole rays

@testsnippet Blocks begin
  using LinearAlgebra, Random, Adapt
  using CTOperators: KA, slices_crossed, crosses_slices, crosses_slices_or_large

  settings = (; dso=30, dsd=60, nu=19, nv=17, du=1.97, dv=2.03)
  angles = range(0, 2pi, 9)[1:8]
  circular(; kwargs...) = circular_cone_beam(; angles, settings..., kwargs...)
  helical(; kwargs...) = helical_cone_beam(; angles=range(0, 3pi, 8), pitch=9, z0=-7, settings..., kwargs...)
  # blocks of n layers of an image of size dims
  function in_blocks(n, dims, T=Float32; kwargs...)
    buffersize = (n + 3) * (dims[2] + 3) * prod(dims[3:end]) * sizeof(T)
    LaunchConfig(; forwardprojection=:blocks, buffersize, kwargs...)
  end
  const WHOLE = LaunchConfig(; forwardprojection=:rays)
  # a rotation about the x axis: rays along y and z
  function about_x(g)
    turn(m) = m[[3, 1, 2], :]
    typeof(g)(turn(g.source), turn(g.center), turn(g.u), turn(g.v), g.nu, g.nv)
  end
end

@testitem "blocks: equal to the projection over whole rays" tags = [:siddon, :joseph, :distancedriven, :gpu] setup = [Backends, Blocks] begin
  Random.seed!(1)
  image = GridGeometry((12, 11, 18); spacing=(1.0, 1.1, 0.9), center=(-0.37, -0.1375, 0.184))
  flipped = GridGeometry((12, 11, 18); spacing=(1.0, 1.1, 0.9), direction=[-1 0 0; 0 1 0; 0 0 -1])
  slice, fan = GridGeometry((12, 11); center=(0.1, 0.2)), circular_cone_beam(; angles, settings..., nv=1)
  parallel = parallel_beam(; angles=range(0, pi, 9)[1:8], nu=19, nv=17, du=0.97, dv=1.03)
  problems = [("cone", image, circular()), ("arc", image, circular(; detector=:arc)), ("helix", flipped, helical()),
              ("about x", image, about_x(circular())), ("parallel", image, parallel), ("2D", slice, fan),
              ("list", image, RayList(circular())),
              ("jittered rays", image, CTOperators.CellSampled(circular(), JitteredPoints(2)))]
  projectors = (SiddonProjector, JosephProjector, DistanceDrivenProjector)
  for P in projectors, (name, im, g) in problems, arrayType in arrayTypes, T in floatTypes
    # one precision is enough for all but the first problem: the kernels take long to compile
    T === Float64 && name != "cone" && continue
    P === DistanceDrivenProjector && g isa Union{RayList,CTOperators.CellSampled} && continue
    @testset "$P, $name, $arrayType{$T}" begin
      x = adapt(arrayType, rand(T, size(im)))
      imagemask = rand(size(im)...) .> 0.2
      imagemask[1:3, :, :] .= false                  # a bounding box smaller than the image
      raymask = rand(datasize(g)...) .> 0.2
      for (masks, n) in (((;), 5), ((;), 100), ((; imagemask, raymask), 1), ((; imagemask, raymask), 5))
        rays = P(im, g; eltype=T, storage=arrayType, launch=WHOLE, masks...)
        blocks = P(im, g; eltype=T, storage=arrayType, launch=in_blocks(n, size(im), T), masks...)
        @test isnothing(rays.blocks) && blocks.blocks.nlayers == n
        y = blocks * x
        # on the CPU, the projection over whole rays goes from plane to plane in Siddon's method
        @test isapprox(Array(y), Array(rays * x); rtol=100eps(T))
        # a second projection overwrites the data
        @test Array(mul!(y, blocks, x)) == Array(blocks * x)
      end
    end
  end
end

@testitem "blocks: views, launch and precision" tags = [:operators, :gpu] setup = [Backends, Blocks] begin
  image = GridGeometry((12, 11, 18); center=(0, 0, 0))
  launch = in_blocks(4, size(image))
  for arrayType in arrayTypes
    # views at 0, 90, 180 and 270 degrees: the rays of every view have one principal axis
    g = circular_cone_beam(; angles=(0:3) .* (pi / 2), settings...)
    for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector)
      op = P(image, g; storage=arrayType, launch)
      x_views, others = sort(Array(op.blocks.along_x)), sort(Array(op.blocks.others))
      @test sort([x_views; others]) == 1:4 && length(x_views) == 2
      # only the views that are used, also in a subset
      raymask = trues(datasize(g))
      raymask[:, :, x_views] .= false
      masked = P(image, g; storage=arrayType, launch, raymask)
      @test isempty(masked.blocks.along_x) && sort(Array(masked.blocks.others)) == others
      x = adapt(arrayType, rand(Float32, size(image)))
      y = Array(op * x)
      @test all(iszero, Array(masked * x)[:, :, x_views]) && Array(masked * x)[:, :, others] ≈ y[:, :, others]
      @test Array(subset(op, x_views) * x) ≈ y[:, :, x_views]
      # layouts, data order included
      for layout in ((), (4, 2), (8, 1, 3))
        @test Array(P(image, g; storage=arrayType, launch=in_blocks(4, size(image); layout)) * x) ≈ y
      end
      # an image of another element type; data of lower precision are not summed up in parts
      @test Array(op * adapt(arrayType, Float16.(Array(x)))) ≈ y rtol = 1e-2
      low = adapt(arrayType, zeros(Float16, datasize(g)))
      whole = P(image, g; storage=arrayType, launch=WHOLE)
      @test Array(mul!(low, op, x)) == Array(mul!(copy(low), whole, x))
    end
  end
  @test_throws ArgumentError LaunchConfig(; forwardprojection=:block)
  @test_throws ArgumentError LaunchConfig(; buffersize=0)
  @test_throws ArgumentError VoxelDrivenProjector(image, circular(); launch)
end

@testitem "blocks: one buffer for both directions and the subsets" tags = [:operators, :gpu] setup = [Backends, Blocks] begin
  Random.seed!(1)
  image, g = GridGeometry((12, 11, 18); center=(0, 0, 0)), circular()
  both(buffersize) = LaunchConfig(; forwardprojection=:blocks, backprojection=:voxels, buffersize)
  by_rays = LaunchConfig(; forwardprojection=:rays, backprojection=:rays)
  for arrayType in arrayTypes, P in (SiddonProjector, JosephProjector)
    x, whole = adapt(arrayType, rand(Float32, size(image))), P(image, g; storage=arrayType, launch=by_rays)
    y = whole * x
    z = adjoint(whole) * y
    @test isnothing(whole.buffer)
    for buffersize in (1, 4 * 3 * 19 * 17, 10^6, nothing)
      op = P(image, g; storage=arrayType, launch=both(buffersize))
      @test op.buffer isa arrayType{Float32,1}
      @test isconcretetype(fieldtype(typeof(op), :buffer))
      isnothing(buffersize) || @test sizeof(Float32) * length(op.buffer) <= max(buffersize, 4 * 4 * 14 * 18)
      # in turn, so that each direction finds the values of the other in the buffer
      for _ in 1:2
        @test isapprox(Array(op * x), Array(y); rtol=100eps(Float32))
        @test isapprox(Array(adjoint(op) * y), Array(z); rtol=100eps(Float32))
      end
      parts, rows = subset_blocks(op, 3)
      @test all(part -> part.buffer === op.buffer, parts)
      for (part, r) in zip(parts, rows)
        @test isapprox(Array(part * vec(x)), Array(vec(y)[r]); rtol=100eps(Float32))
      end
      total = sum(Array(adjoint(part) * vec(y)[r]) for (part, r) in zip(parts, rows))
      @test isapprox(total, Array(vec(z)); rtol=100eps(Float32))
      @test adapt(arrayType, op).buffer !== op.buffer
    end
  end
end

@testitem "blocks: default" tags = [:operators, :gpu] setup = [Backends, Blocks] begin
  using CTOperators: VoxelGrid
  grid(dims) = VoxelGrid{Float32}(GridGeometry(dims; center=ntuple(_ -> 0, length(dims))))
  cone(n, nv=n) = circular_cone_beam(; angles, dso=2n, dsd=4n, nu=n, nv, du=2.0, dv=2.0)
  parallel(n) = parallel_beam(; angles, nu=n, nv=n, du=1.0)
  # rays of a cone beam cross slices, parallel beams about z do not; at most all slices
  @test slices_crossed(parallel(256), grid((256, 256, 256))) == 0
  @test 60 <= slices_crossed(cone(256), grid((256, 256, 256))) <= 72
  @test slices_crossed(cone(256), grid((256, 256, 20))) == 20
  @test slices_crossed(about_x(cone(8)), grid((256, 256, 30))) == 30
  @test crosses_slices(grid((256, 256, 256)), 64) && !crosses_slices(grid((512, 512, 512)), 0)
  @test crosses_slices_or_large(grid((512, 512, 512)), 0) && !crosses_slices_or_large(grid((256, 256, 256)), 0)
  image = GridGeometry((256, 256, 64); center=(0, 0, 0))
  for arrayType in arrayTypes
    on_gpu = !(KA.get_backend(arrayType{Float32}(undef, 1)) isa KA.CPU)
    for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector)
      @test isnothing(P(GridGeometry((64, 64, 64)), cone(64); storage=arrayType).blocks)
      @test isnothing(P(image, parallel_beam(; angles, nu=16, nv=16, du=16.0, dv=4.0); storage=arrayType).blocks)
      op = P(image, circular_cone_beam(; angles, dso=512, dsd=1024, nu=16, nv=16, du=32.0, dv=16.0); storage=arrayType)
      @test on_gpu ? op.blocks.nlayers == 128 : isnothing(op.blocks)
    end
  end
end
