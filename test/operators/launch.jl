# Launch configurations (src/operators/launch.jl): the layout (the order in which threads take the rays,
# or the voxels per thread) and the workgroup size change how the kernels run, not their results
# (beyond rounding).

# Every ray exactly once, padding threads none, for detectors that are no multiple of the tile
@testitem "launch: tiles cover every ray once" tags = [:operators] begin
  using CTOperators: TileOrder, DataOrder, nthreads, ray_index
  # (nu, nv, nviews), the tile and the dimension whose tiles change last
  for (dims, tile, outer) in (((13, 9, 3), (8, 8, 1), 3), ((16, 8, 3), (8, 8, 1), 3), ((5, 1, 3), (8, 8, 1), 3),
                              ((7, 3, 3), (4, 2, 1), 3), ((1, 1, 3), (8, 8, 1), 3), ((13, 9, 11), (8, 1, 8), 2),
                              ((13, 9, 11), (1, 8, 8), 1), ((5, 1, 3), (32, 1, 2), 2), ((13, 9, 11), (4, 2, 8), 3))
    nu, nv, nk = dims
    g = parallel_beam(; angles=range(0, pi, nk), nu, nv, du=1.0)
    o = TileOrder(dims, tile)
    idx = [ray_index(o, j) for j in 1:nthreads(o, g)]
    @test nthreads(o, g) % prod(tile) == 0
    @test sort(filter(>(0), idx)) == 1:nrays(g)
    # the threads of a workgroup take the cells and views of one tile, and the tiles of the outer
    # dimension come one after the other
    tiles = [unique(cld.(Tuple(CartesianIndices(dims)[i]), tile) for i in t if i > 0) for t in Iterators.partition(idx, prod(tile))]
    @test all(t -> length(t) <= 1, tiles)
    @test issorted(only(t)[outer] for t in tiles if !isempty(t))
  end
  g = parallel_beam(; angles=range(0, pi, 3), nu=4, nv=2, du=1.0)
  @test [ray_index(DataOrder(), j) for j in 1:nthreads(DataOrder(), g)] == 1:nrays(g)
end

@testitem "launch: configuration and defaults" tags = [:operators] begin
  using CTOperators: KA, launch_layout, launch_workgroupsize, ray_order, DataOrder, TileOrder
  # workgroup size and layout of a launch
  settings(op, launch, g, b) = (l = launch_layout(op, launch, g, b); (launch_workgroupsize(op, launch, l, b), l))
  @test LaunchConfig() == LaunchConfig(nothing, nothing)
  @test LaunchConfig(; layout=(4, 8)).layout === (4, 8) && LaunchConfig(; layout=()).layout === ()
  @test_throws ArgumentError LaunchConfig(; workgroupsize=0)
  @test_throws ArgumentError LaunchConfig(; layout=(8, 0))
  image = GridGeometry((8, 7, 6); center=(0, 0, 0))
  g = parallel_beam(; angles=range(0, pi, 3), nu=13, nv=9, du=1.0)
  rays = RayList(rand(3, 5), rand(3, 5))
  cpu = KA.CPU()
  op = JosephProjector(image, g)
  # CPU: data order and the backend's workgroups, also for ray lists
  @test settings(op, nothing, g, cpu) == (nothing, ())
  @test settings(op, LaunchConfig(), rays, cpu) == (nothing, ())
  # tiles: one tile per workgroup, unless the device does not allow workgroups that large; a
  # workgroup size given is kept, and a workgroup size alone keeps the device's layout
  @test settings(op, LaunchConfig(; layout=(4, 8)), g, cpu) == (32, (4, 8))
  @test settings(op, LaunchConfig(; layout=(4, 1, 8)), g, cpu) == (32, (4, 1, 8))
  @test settings(op, LaunchConfig(; workgroupsize=7, layout=(4, 8)), g, cpu) == (7, (4, 8))
  @test settings(op, LaunchConfig(; workgroupsize=7), g, cpu) == (7, ())
  big = KA.KernelInterface.max_work_group_size(cpu) + 1
  @test settings(op, LaunchConfig(; layout=(big, 1)), g, cpu) == (nothing, (big, 1))
  @test ray_order((4, 8), g) == ray_order((4, 8, 1), g) == TileOrder((13, 9, 3), (4, 8, 1))
  @test ray_order((4, 8), rays) == ray_order((8, 1, 8), rays) == DataOrder()          # ray lists keep their order
  @test ray_order((), g) == DataOrder()
end

# The default tiles on GPUs: of one detector row and several views if every row stays at one height
# over the scan, of one column if the columns do, else compact ones of 4 views
@testitem "launch: default tiles of a geometry" tags = [:operators] begin
  using CTOperators: KA, default_tile, VoxelGrid, launch_layout, launch_tile
  using Adapt, LinearAlgebra
  tile(g, image) = default_tile(g, VoxelGrid{Float64}(image))
  rows, columns, compact, single = (8, 1, 8), (1, 8, 8), (4, 4, 4), (8, 8, 1)
  image = GridGeometry((32, 30, 28); center=(0.3, 0, -0.2))
  angles = range(0, 2pi, 21)[1:20]
  cone(; kwargs...) = circular_cone_beam(; angles, dso=60, dsd=120, nu=33, nv=21, du=2.0, kwargs...)
  parallel = parallel_beam(; angles, nu=33, nv=21, du=1.0)
  for g in (cone(), cone(; detector=:arc), cone(; offset_u=3.5, offset_v=-2.0), parallel)
    @test tile(g, image) == rows
    @test tile(adapt(Array{Float32}, g), image) == rows
  end
  # rows and columns of the detector exchanged
  c = cone()
  @test tile(ConeBeam(c.source, c.center, c.v, c.u; nu=21, nv=33), image) == columns
  # several rays per cell do not change the default, shifted detectors only with the height
  fused = sampled(SiddonProjector(image, c); detector=DetectorSampling(RegularPoints(2)), execution=:fused)
  @test tile(CTOperators.projection_geometry(fused), image) == rows
  arc = cone(; detector=:arc)
  @test tile(CTOperators.Shifted(arc, repeat([0.4, 0.1], 1, 20)), image) == rows
  @test tile(CTOperators.Shifted(arc, [zeros(1, 20); (1:20)']), image) == compact
  # heights that differ by less than a voxel count as one: a source that wobbles by 0.4 and by 4 voxels
  wobble(h) = cone(; source_z=h .* sin.(5 .* angles))
  @test tile(wobble(0.2), image) == rows
  @test tile(wobble(2.0), image) == compact
  # voxels twice as high: the same wobble in half as many voxels
  @test tile(wobble(0.9), image) == compact
  @test tile(wobble(0.9), GridGeometry((32, 30, 14); spacing=(1.0, 1.0, 2.0), center=(0, 0, 0))) == rows
  # rows that change their height: a helix, a rotation about x, a tilted detector, inclined parallel rays
  helix = helical_cone_beam(; angles, pitch=40, dso=60, dsd=120, nu=33, nv=21, du=2.0)
  @test tile(helix, image) == compact
  about_x(m) = m[[3, 1, 2], :]
  @test tile(ConeBeam(about_x.((c.source, c.center, c.u, c.v))...; nu=33, nv=21), image) == compact
  roll = cosd(20) .* c.u .+ sind(20) .* c.v, cosd(20) .* c.v .- sind(20) .* c.u
  @test tile(ConeBeam(c.source, c.center, roll...; nu=33, nv=21), image) == compact
  inclined = parallel.direction .+ [0, 0, tand(30)]
  @test tile(ParallelBeam(inclined, parallel.center, parallel.u, parallel.v; nu=33, nv=21), image) == compact
  # fewer than 8 views: tiles of 64 rays in fewer views; a single view, or fewer than 4 if no line is
  # level: tiles of the detector
  @test tile(subset(c, 1:5:20), image) == (16, 1, 4)
  @test tile(subset(c, 1:3), image) == (32, 1, 2)
  @test tile(subset(c, 1:1), image) == single
  @test tile(subset(helix, 1:3), image) == single && tile(subset(helix, 1:4), image) == compact
  # 2D images
  fan = circular_cone_beam(; angles, dso=60, dsd=120, nu=33, nv=1, du=2.0)
  @test tile(fan, GridGeometry((32, 30); center=(0, 0))) == rows
  # projectors keep the tile of their geometry, and subsets get their own
  for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector)
    op = P(image, c)
    @test launch_tile(op) == rows
    @test launch_layout(op, nothing, c, KA.CPU()) == ()
    @test launch_tile(subset(op, 1:5:20)) == (16, 1, 4)
  end
end

# Forward and back projection with tiles and workgroup sizes equal the defaults; the back
# projection only up to rounding (atomic additions in another order)
@testitem "launch: results independent of the configuration" tags = [:operators] setup = [Projections] begin
  using Adapt
  image = GridGeometry((8, 7, 6); spacing=(1.0, 1.25, 0.8), center=(0, 0, 0))
  g = helical_cone_beam(; angles=range(0, 3pi, 5), pitch=4, dso=30, dsd=60, nu=13, nv=9, du=1.17, dv=0.93)
  rays = RayList(g)
  x, y = rand(8, 7, 6), rand(13, 9, 5)
  ray_configs = (LaunchConfig(; layout=(8, 8)), LaunchConfig(; workgroupsize=64, layout=(8, 8)),
                 LaunchConfig(; workgroupsize=32, layout=(4, 2)), LaunchConfig(; workgroupsize=7),
                 LaunchConfig(; layout=(8, 1, 4)), LaunchConfig(; layout=(1, 4, 2)), LaunchConfig(; layout=(4, 4, 4)))
  # runs of voxels: the hits of a run follow from the first by adding steps, rounded differently
  voxel_configs = (LaunchConfig(; layout=(1,)), LaunchConfig(; layout=(3,)), LaunchConfig(; workgroupsize=7, layout=(8,)),
                   LaunchConfig(; workgroupsize=7))
  # distance driven and voxel driven need detector cells: no ray lists
  for (P, geom) in ((SiddonProjector, g), (SiddonProjector, rays), (JosephProjector, g), (JosephProjector, rays),
                    (DistanceDrivenProjector, g), (VoxelDrivenProjector, g))
    ref = P(image, geom; eltype=Float64)
    yr = reshape(y, datasize(ref))
    for launch in (P === VoxelDrivenProjector ? voxel_configs : ray_configs)
      op = P(image, geom; eltype=Float64, launch)
      @test same_projection(P, op * x, ref * x)
      @test isapprox(adjoint(op) * yr, adjoint(ref) * yr; rtol=1e-12)
    end
  end
  # the configuration travels with subset and adapt
  launch = LaunchConfig(; workgroupsize=32, layout=(4, 2))
  op = JosephProjector(image, g; launch)
  @test subset(op, [1, 3]).launch === launch
  @test adapt(Array{Float64}, op).launch === launch
  @test JosephProjector(image, g).launch === nothing
end

# Each projector checks the length of the layout: tiles (tu, tv) or (tu, tv, tk) for the ray-driven projectors, runs
# (R,) for the voxel-driven one; () and nothing (the default) for all. The voxel-driven
# defaults on the CPU: runs of 8 voxels, the backend's workgroups (runs ask for no workgroup size).
@testitem "launch: layouts of the projectors" tags = [:operators] begin
  using CTOperators: KA, launch_layout, launch_workgroupsize, voxels_per_thread
  # workgroup size and layout of a launch
  settings(op, launch, g, b) = (l = launch_layout(op, launch, g, b); (launch_workgroupsize(op, launch, l, b), l))
  image = GridGeometry((8, 7, 6); center=(0, 0, 0))
  g = circular_cone_beam(; angles=range(0, 2pi, 5)[1:4], dso=30, dsd=60, nu=13, nv=9, du=1.0)
  tiles, runs = LaunchConfig(; layout=(4, 2)), LaunchConfig(; layout=(3,))
  for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector)
    @test P(image, g; launch=tiles).launch === tiles && P(image, g; launch=LaunchConfig()).launch == LaunchConfig()
    @test P(image, g; launch=LaunchConfig(; layout=(8, 1, 8))).launch.layout === (8, 1, 8)
    @test_throws ArgumentError P(image, g; launch=runs)
    @test_throws ArgumentError P(image, g; launch=LaunchConfig(; layout=(2, 2, 2, 2)))
  end
  @test VoxelDrivenProjector(image, g; launch=runs).launch === runs
  @test VoxelDrivenProjector(image, g; launch=LaunchConfig()).launch == LaunchConfig()
  @test_throws ArgumentError VoxelDrivenProjector(image, g; launch=tiles)
  @test_throws ArgumentError VoxelDrivenProjector(image, g; launch=LaunchConfig(; layout=(2, 2, 2)))
  vop = VoxelDrivenProjector(image, g)
  @test settings(vop, nothing, g, KA.CPU()) == (nothing, (8,))
  @test settings(vop, runs, g, KA.CPU()) == (nothing, (3,))
  @test settings(vop, LaunchConfig(; workgroupsize=16), g, KA.CPU()) == (16, (8,))
  @test voxels_per_thread(()) == 1 && voxels_per_thread((3,)) == 3
end

# A workgroup size larger than the device allows is not changed: KernelAbstractions rejects it when
# the projector runs, forward and back.
@testitem "launch: too large workgroups fail" tags = [:operators] begin
  using CTOperators: KA
  image = GridGeometry((8, 7, 6); center=(0, 0, 0))
  g = circular_cone_beam(; angles=range(0, 2pi, 5)[1:4], dso=30, dsd=60, nu=13, nv=9, du=1.0)
  launch = LaunchConfig(; workgroupsize=KA.KernelInterface.max_work_group_size(KA.CPU()) + 1)
  x, y = rand(8, 7, 6), rand(13, 9, 4)
  for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector)
    op = P(image, g; launch)
    @test_throws ArgumentError op * x
    @test_throws ArgumentError adjoint(op) * y
  end
end

