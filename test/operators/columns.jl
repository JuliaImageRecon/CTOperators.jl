# The back projection by voxels (operators/launch/columns.jl and columns.jl of Siddon and Joseph) against the one by rays

@testsnippet Columns begin
  using LinearAlgebra, Random, Adapt
  using CTOperators: KA, VoxelGrid, column_reach
  const RAYS, VOXELS = LaunchConfig(; backprojection=:rays), LaunchConfig(; backprojection=:voxels, buffersize=3000)

  column_image() = GridGeometry((12, 11, 18); spacing=(1.0, 1.1, 0.9), center=(-0.37, -0.1375, 0.184))
  settings = (; dso=30, dsd=60, nu=19, nv=17, du=1.97, dv=2.03)
  angles = range(0, 2pi, 9)[1:8]
  circular(; kwargs...) = circular_cone_beam(; angles, settings..., kwargs...)
  helical(; kwargs...) = helical_cone_beam(; angles=range(0, 3pi, 8), pitch=9, z0=-7, settings..., kwargs...)
  downwards(g) = typeof(g)(g.source, g.center, g.u, -g.v, g.nu, g.nv)
  # <A x, y> = <x, A' y> with the forward projection of the ray list and x = A' y of the voxels
  test_adjoint(voxels, raylist, x, y) =
    isapprox(sum(vec(raylist * x) .* vec(y)), sum(abs2, x); rtol=100eps(eltype(y)))
  uses_voxels(op) = !isnothing(op.tables)
end

@testitem "columns: equal to the back projection by rays" tags = [:siddon, :joseph, :gpu] setup = [Backends, Columns] begin
  Random.seed!(1)
  image = column_image()
  flipped = GridGeometry((12, 11, 18); spacing=(1.0, 1.1, 0.9), direction=[-1 0 0; 0 1 0; 0 0 -1])
  # even numbers of voxels, odd numbers of cells: rays along planes between voxels and rows at voxel centers
  centered = GridGeometry((12, 12, 17); center=(0, 0, 0))
  even = GridGeometry((12, 12, 18); center=(0, 0, 0))
  slice, fan = GridGeometry((12, 11); center=(0.1, 0.2)), circular_cone_beam(; angles, settings..., nv=1)
  problems = [("flat", image, circular()), ("arc", image, circular(; detector=:arc)), ("helix", image, helical()),
              ("helix, arc", image, helical(; detector=:arc)), ("offset detector", image, circular(; offset_u=5.3)),
              ("fine rows", image, circular(; dv=0.7)), ("coarse rows", image, circular(; nv=5, dv=6.1)),
              ("rows downwards", image, downwards(circular())), ("flipped image", flipped, helical()),
              ("rows at voxel centers", centered, circular(; du=2.0, dv=2.0)), ("2D", slice, fan),
              # rays along boundaries between slices, whose heights round differently in every view
              ("rows at slice boundaries", even, circular(; du=2.0, dv=2.0)),
              ("rows at slice boundaries, helix", even, helical(; pitch=4, du=2.0, dv=2.0)),
              ("rows at slice boundaries, helix, arc", even, helical(; pitch=4, du=2.0, dv=2.0, detector=:arc)),
              # several rows that cross the same face of a voxel
              ("very fine rows", image, circular(; nv=121, dv=0.25))]
  projectors = (SiddonProjector, JosephProjector)
  for P in projectors, (name, im, g) in problems, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $name, $arrayType{$T}" begin
      y = adapt(arrayType, rand(T, datasize(g)))
      imagemask = rand(size(im)...) .> 0.2
      imagemask[1:3, :, :] .= false                  # a bounding box smaller than the image
      for masks in ((;), (; imagemask, raymask=rand(datasize(g)...) .> 0.2))
        rays = P(im, g; eltype=T, storage=arrayType, launch=RAYS, masks...)
        voxels = P(im, g; eltype=T, storage=arrayType, launch=VOXELS, masks...)
        x = adjoint(voxels) * y
        @test uses_voxels(voxels) && !uses_voxels(rays)
        @test isapprox(Array(x), Array(adjoint(rays) * y); rtol=100eps(T))
        # the rays as a list, without any knowledge of the detector
        raylist = P(im, RayList(g); eltype=T, storage=arrayType, masks...)
        @test isapprox(vec(Array(x)), Array(adjoint(raylist) * vec(y)); rtol=100eps(T))
        @test test_adjoint(voxels, raylist, x, y)
        # a second back projection overwrites the image
        @test Array(mul!(x, adjoint(voxels), y)) == Array(adjoint(voxels) * y)
      end
    end
  end
end

@testitem "columns: several rays per cell" tags = [:siddon, :joseph, :gpu] setup = [Backends, Columns] begin
  Random.seed!(1)
  image = column_image()
  # the source of every view moved within the plane and along z, the detector left where it is
  moved(g) = ConeBeam(g.source .+ 0.4 .* g.u ./ 1.97 .+ [0, 0, 0.3], g.center, g.u, g.v; nu=g.nu, nv=g.nv)
  geometries = [("flat", circular()), ("arc", circular(; detector=:arc)), ("helix, arc", helical(; detector=:arc)),
                ("rows downwards", downwards(circular())), ("moved source", moved(circular()))]
  samplings = (DetectorSampling(RegularPoints(2, 3)),
               DetectorSampling(Points([-0.4 0.3 0.0; 0.1 0.45 -0.2]); weights=GaussianWeights(0.3)))
  for P in (SiddonProjector, JosephProjector), (name, g) in geometries, detector in samplings,
      arrayType in arrayTypes, T in floatTypes
    @testset "$P, $name, $(nameof(typeof(detector.points))), $arrayType{$T}" begin
      y = adapt(arrayType, rand(T, datasize(g)))
      masks = (; imagemask=rand(size(image)...) .> 0.2, raymask=rand(datasize(g)...) .> 0.2)
      rays, voxels = (sampled(P(image, g; eltype=T, storage=arrayType, launch, masks...); detector) for launch in (RAYS, VOXELS))
      @test uses_voxels(voxels) && !uses_voxels(rays)
      x = adjoint(voxels) * y
      @test isapprox(Array(x), Array(adjoint(rays) * y); rtol=100eps(T))
      @test test_adjoint(voxels, voxels, x, y)
      part = subset(voxels, 2:3)
      @test uses_voxels(part)
      @test isapprox(Array(adjoint(part) * y[:, :, 2:3]), Array(adjoint(subset(rays, 2:3)) * y[:, :, 2:3]); rtol=100eps(T))
    end
  end
  # geometries whose rays do not form such columns, or that do not say so, go by rays
  c = circular(; detector=:arc)
  cells = CTOperators.CellSampled(CTOperators.Shifted(c, zeros(2, 8)), RegularPoints(2))
  @test isnothing(column_reach(cells, VoxelGrid{Float32}(image)))
  @test !uses_voxels(SiddonProjector(image, cells; launch=LaunchConfig()))
  # points that differ between the cells have no columns of rays
  jittered = CTOperators.CellSampled(circular(), JitteredPoints(2; seed=1))
  @test isnothing(column_reach(jittered, VoxelGrid{Float32}(image)))
  @test_throws ArgumentError SiddonProjector(image, jittered; launch=VOXELS)
end

@testitem "columns: level rays" tags = [:siddon, :joseph, :gpu] setup = [Backends, Columns] begin
  using CTOperators: LevelTables
  Random.seed!(1)
  image, flat = column_image(), GridGeometry((12, 11); center=(0.1, 0.2))
  flipped = GridGeometry((12, 11, 18); spacing=(1.0, 1.1, 0.9), direction=[-1 0 0; 0 1 0; 0 0 -1])
  # planes between voxels and voxel centers on the rays, up to the faces of the image
  even = GridGeometry((12, 12, 16); center=(0, 0, 0))
  parallel(; nv=17, kwargs...) = parallel_beam(; angles, nu=19, nv, du=0.97, dv=1.03, kwargs...)
  aligned = parallel_beam(; angles=range(0, 2pi, 9)[1:8], nu=19, nv=17, du=1.0)
  oblique(g) = ParallelBeam(3 .* g.direction, g.center .+ 5 .* g.direction, g.u .+ 0.3 .* g.direction, g.v; g.nu, g.nv)
  below(g) = ParallelBeam(g.direction, g.center, g.u, -g.v; g.nu, g.nv)
  cells(g, points) = CTOperators.CellSampled(g, points)
  cases = [("parallel", image, parallel(; offset_u=2.3, offset_v=1.2)), ("rows downwards", image, below(parallel())),
           ("oblique detector", image, oblique(parallel())), ("flipped image", flipped, parallel()),
           ("fine rows", image, parallel(; nv=60, dv=0.3)), ("coarse rows", image, parallel(; nv=5, dv=3.7)),
           ("on planes and faces", even, aligned), ("sampled", image, cells(parallel(), RegularPoints(2, 3))),
           ("2D parallel", flat, parallel(; nv=1)), ("2D fan", flat, circular(; nv=1)),
           ("2D fan, arc", flat, circular(; nv=1, detector=:arc)), ("fan in a volume", image, circular(; nv=1)),
           ("2D fan, sampled", flat, cells(circular(; nv=1), RegularPoints(3, 1)))]
  for P in (SiddonProjector, JosephProjector), (name, im, g) in cases, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $name, $arrayType{$T}" begin
      y = adapt(arrayType, rand(T, datasize(g)))
      masks = (; imagemask=rand(size(im)...) .> 0.2, raymask=rand(datasize(g)...) .> 0.2)
      for options in ((;), masks)
        rays, voxels = (P(im, g; eltype=T, storage=arrayType, launch, options...) for launch in (RAYS, VOXELS))
        @test voxels.tables isa LevelTables
        x = adjoint(voxels) * y
        @test isapprox(Array(x), Array(adjoint(rays) * y); rtol=100eps(T))
        @test test_adjoint(voxels, voxels, x, y)
        # one view per batch, and a subset with the buffer of its parent
        small = P(im, g; eltype=T, storage=arrayType, launch=LaunchConfig(; backprojection=:voxels, buffersize=1), options...)
        @test small.tables.nviews == 1
        @test isapprox(Array(adjoint(small) * y), Array(x); rtol=100eps(T))
        part = subset(voxels, 2:3)
        @test part.buffer === voxels.buffer
        @test isapprox(Array(adjoint(part) * y[:, :, 2:3]), Array(adjoint(subset(rays, 2:3)) * y[:, :, 2:3]); rtol=100eps(T))
      end
    end
  end
end

@testitem "columns: rays along the upper face" tags = [:siddon] setup = [Columns] begin
  # the source at the height of the upper face of the image: the level ray belongs to the last slice
  image = GridGeometry((12, 11, 16); center=(0, 0, 0))
  g = circular()
  raised = ConeBeam(g.source .+ [0, 0, 8], g.center .+ [0, 0, 8], g.u, g.v; g.nu, g.nv)
  y = zeros(datasize(g)); y[:, 9, :] .= 1
  rays, voxels = (SiddonProjector(image, raised; eltype=Float64, launch) for launch in (RAYS, VOXELS))
  @test sum(adjoint(rays) * y) > 0
  @test adjoint(voxels) * y ≈ adjoint(rays) * y
end

@testitem "columns: masked data" tags = [:siddon, :joseph] setup = [Columns] begin
  g = circular()
  raymask = trues(datasize(g)); raymask[4, :, 2] .= false
  y = ones(datasize(g)); y[4, :, 2] .= NaN           # never read into the image
  for P in (SiddonProjector, JosephProjector)
    op = P(column_image(), g; launch=VOXELS, raymask)
    @test all(isfinite, adjoint(op) * y)
  end
end

@testitem "columns: geometries" tags = [:siddon, :joseph] setup = [Columns] begin
  image = column_image()
  works(g, im=image, T=Float32) = !isnothing(column_reach(adapt(Array{T}, g), VoxelGrid{T}(im)))
  c = circular()
  for g in (c, circular(; detector=:arc), helical(), downwards(c)), T in (Float32, Float64)
    @test works(g, image, T)
  end
  # detector columns or rows that are not along or across z
  tilt(a) = cosd(a) .* c.u .+ sind(a) .* c.v, cosd(a) .* c.v .- sind(a) .* c.u
  @test !works(ConeBeam(c.source, c.center, tilt(1)...; nu=19, nv=17))
  @test !works(ConeBeam(c.source, c.center, c.v, c.u; nu=17, nv=19))
  # the source or the detector in the image or next to it, and rays that are too steep
  @test !works(circular(; dso=5, dsd=35))
  @test !works(circular(; dso=30, dsd=33))
  @test !works(circular(; dv=8.0))
  # other geometries
  @test !works(RayList(c))
  # parallel beams: also with detectors oblique to the rays, but not with rays or rows that leave the slices
  p = parallel_beam(; angles, nu=19, nv=17, du=1.0)
  tilted(; direction=p.direction, u=p.u, v=p.v) = ParallelBeam(direction, p.center, u, v; nu=19, nv=17)
  @test works(p) && works(tilted(; u=p.u .+ 0.3 .* p.direction))
  @test !works(tilted(; direction=p.direction .+ [0, 0, 0.01])) && !works(tilted(; u=p.u .+ 0.01 .* p.v))
  @test !works(tilted(; v=p.v .+ 0.01 .* p.u)) && !works(ParallelBeam(p.direction, p.center, p.v, p.u; nu=17, nv=19))
end

@testitem "columns: configuration" tags = [:siddon, :joseph, :gpu] setup = [Backends, Columns] begin
  image, g = column_image(), helical()
  tilted = ConeBeam(g.source, g.center, g.v, g.u; nu=17, nv=19)
  for P in (SiddonProjector, JosephProjector), arrayType in arrayTypes
    gpu = !(KA.get_backend(adapt(arrayType, zeros(1))) isa KA.CPU)
    y = adapt(arrayType, rand(Float32, datasize(g)))
    # by default on GPUs, where the geometry allows it
    op = P(image, g; storage=arrayType)
    @test uses_voxels(op) == gpu
    @test isconcretetype(fieldtype(typeof(op), :tables))
    slice = P(GridGeometry((12, 11); center=(0, 0)), circular(; nv=1); storage=arrayType)
    @test uses_voxels(slice) == gpu
    @test !uses_voxels(P(image, tilted; storage=arrayType))
    # the size of the buffer; the results do not depend on the batches
    x = Array(adjoint(op) * y)
    for viewbatch in (1, 5, 100)
      launch = LaunchConfig(; backprojection=:voxels, buffersize=4 * 19 * 17 * viewbatch)
      batched = P(image, g; storage=arrayType, launch)
      @test isapprox(Array(adjoint(batched) * y), x; rtol=100eps(Float32))
      @test length(batched.buffer) == 19 * 17 * min(viewbatch, 8)
      # subsets share the buffer
      part = subset(batched, 2:3)
      y2, reference = y[:, :, 2:3], subset(op, 2:3)
      @test isapprox(Array(adjoint(part) * y2), Array(adjoint(reference) * y2); rtol=100eps(Float32))
      @test uses_voxels(part) && part.buffer === batched.buffer
      @test batched.buffer isa arrayType{Float32}
    end
  end
  @test_throws ArgumentError JosephProjector(image, tilted; launch=VOXELS)
  @test_throws ArgumentError LaunchConfig(; backprojection=:voxel)
  @test_throws ArgumentError LaunchConfig(; buffersize=0)
  @test_throws ArgumentError SiddonProjector(image, tilted; launch=VOXELS)
  @test_throws ArgumentError DistanceDrivenProjector(image, g; launch=VOXELS)
  @test_throws ArgumentError VoxelDrivenProjector(image, g; launch=RAYS)
  @test VoxelDrivenProjector(image, g; launch=VOXELS) isa VoxelDrivenProjector
end
