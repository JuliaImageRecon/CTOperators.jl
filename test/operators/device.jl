# The operator layer on every device and element type under test (see the snippet `Backends`): the
# interface, moving operators between devices, Float32 accuracy per ray, and the ChainRulesCore
# rule. On the CPU these run on Array; with test/gpu/run.jl also on the GPU (or JLArrays). Results
# are compared with the Float64 operator on the CPU and must stay on the operator's device in its
# element type. The projections themselves are checked by the contract tests.

@testsnippet DeviceProblem begin
  using LinearAlgebra, Adapt
  using CTOperators: KA, storage_array

  const PROJECTORS = (SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector)

  device_problem() = (GridGeometry((8, 7, 6); spacing=(1.0, 1.25, 0.8), center=(-0.37, -0.1375, 0.184)),
                      helical_cone_beam(; angles=range(0, 3pi, 7), pitch=4, dso=30, dsd=60, nu=13, nv=9,
                                        du=1.17, dv=0.93))

  on_device(a, arrayType) = a isa arrayType && KA.get_backend(a) == KA.get_backend(adapt(arrayType, zeros(1)))
  agree(a, b, T) = isapprox(Array(a), b; rtol=sqrt(eps(T)))
end

@testitem "device: operator interface" tags = [:operators, :gpu] setup = [Backends, DeviceProblem] begin
  image, g = device_problem()
  for P in PROJECTORS, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $arrayType{$T}" begin
      op = P(image, g; eltype=T, storage=arrayType)
      ref = P(image, g; eltype=Float64)
      x, y = rand(imagesize(ref)...), rand(datasize(ref)...)
      xd, yd = adapt(arrayType{T}, x), adapt(arrayType{T}, y)
      @test eltype(op) == T && on_device(storage_array(projection_geometry(op)), arrayType)

      # shaped arrays in, shaped arrays out; vectors in, vectors out; on the device, in T
      fx = op * xd
      @test on_device(fx, arrayType) && eltype(fx) == T && size(fx) == datasize(op)
      @test agree(fx, ref * x, T)
      fv = op * vec(xd)
      @test on_device(fv, arrayType) && fv isa AbstractVector && agree(fv, vec(ref * x), T)
      by = adjoint(op) * yd
      @test on_device(by, arrayType) && eltype(by) == T && size(by) == imagesize(op)
      @test agree(by, adjoint(ref) * y, T)

      # in place, three and five arguments
      out = similar(fx)
      @test agree(mul!(out, op, xd), ref * x, T)
      @test agree(mul!(copy(yd), op, xd, T(2), T(-0.5)), 2 * (ref * x) - 0.5 * y, T)
      @test agree(mul!(copy(xd), adjoint(op), yd, T(1), T(1)), adjoint(ref) * y + x, T)

      # normalizations
      r, c = rowsums(op), colsums(op)
      @test on_device(r, arrayType) && on_device(c, arrayType) && eltype(r) == eltype(c) == T
      @test agree(r, rowsums(ref), T) && agree(c, colsums(ref), T)

      # subsets of views, of the device operator
      views = [2, 5, 6]
      sub = subset(op, views)
      @test on_device(storage_array(projection_geometry(sub)), arrayType)
      @test agree(sub * xd, (ref * x)[:, :, views], T)
    end
  end
end

# adapt moves an operator to a device and back, and converts its precision
@testitem "device: adapt" tags = [:operators, :gpu] setup = [Backends, DeviceProblem] begin
  image, g = device_problem()
  for P in PROJECTORS, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $arrayType{$T}" begin
      cpu = P(image, g; eltype=T)
      ref = P(image, g; eltype=Float64)
      x = rand(imagesize(ref)...)

      dev = adapt(arrayType, cpu)                     # to the device, element type kept
      @test dev isa P && eltype(dev) == T && on_device(storage_array(projection_geometry(dev)), arrayType)
      @test image_geometry(dev) === image
      @test agree(dev * adapt(arrayType{T}, x), ref * x, T)

      back = adapt(Array, dev)                        # and back to the CPU
      @test back isa P && eltype(back) == T && storage_array(projection_geometry(back)) isa Array{T}
      @test agree(back * T.(x), ref * x, T)

      conv = adapt(arrayType{T}, ref)                 # from Float64 on the CPU to T on the device
      @test eltype(conv) == T && on_device(storage_array(projection_geometry(conv)), arrayType)
      @test agree(conv * adapt(arrayType{T}, x), ref * x, T)
    end
  end
end

# Every ray in Float32 agrees with Float64 to Float32 accuracy, on every device. Rays entering
# through the face x = min at heights exactly on planes between voxels, with large voxel coordinates:
# in Float32 they land within rounding of the plane on either side (the regression of the Siddon
# test "Float32 rays entering on planes", here per device and for every projector). Single-ray
# errors are invisible in the norm over all rays, so the test takes the maximum.
@testitem "device: Float32 rays entering on planes" tags = [:operators, :gpu] setup = [Backends, DeviceProblem] begin
  using Tomograms: axiscoords
  using Random
  Random.seed!(1)
  image = GridGeometry((64, 128, 128); center=(-0.375, -0.125, 0.25))   # planes exact in Float32
  planes(d) = axiscoords(image, d)[1:end-1] .+ 0.5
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
  for P in (SiddonProjector, JosephProjector), arrayType in arrayTypes   # ray-driven: ray lists
    @testset "$P, $arrayType{Float32}" begin
      y64 = P(image, g; eltype=Float64) * x
      y32 = Array(P(image, g; eltype=Float32, storage=arrayType) * adapt(arrayType{Float32}, x))
      @test maximum(abs.(y32 .- y64)) < 1e-4 * maximum(y64)
    end
  end
end

# The pullback of op * x with device arrays: adjoint(op) * ybar on the device, as on the CPU
@testitem "device: ChainRules" tags = [:chainrules, :gpu] setup = [Backends, DeviceProblem] begin
  using ChainRulesCore
  image, g = device_problem()
  for P in PROJECTORS, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $arrayType{$T}" begin
      op = P(image, g; eltype=T, storage=arrayType)
      ref = P(image, g; eltype=Float64)
      x, ybar = rand(imagesize(ref)...), rand(datasize(ref)...)
      y, pullback = rrule(*, op, adapt(arrayType{T}, x))
      @test on_device(y, arrayType) && agree(y, ref * x, T)
      xbar = unthunk(pullback(adapt(arrayType{T}, ybar))[3])
      @test on_device(xbar, arrayType) && eltype(xbar) == T && agree(xbar, adjoint(ref) * ybar, T)
    end
  end
end

# The default launch per device: on GPUs the tiles of the geometry in workgroups of 64 (data
# order for ray lists), for the voxel-driven projector runs of 2 voxels; on the CPU data order,
# for the voxel-driven projector runs of 8; otherwise the backend's workgroups. An explicit
# configuration gives the same results.
@testitem "device: launch configuration" tags = [:operators, :gpu] setup = [Backends, DeviceProblem] begin
  using CTOperators: launch_layout, launch_workgroupsize, launch_tile
  # workgroup size and layout of a launch
  settings(op, launch, g, b) = (l = launch_layout(op, launch, g, b); (launch_workgroupsize(op, launch, l, b), l))
  image, g = device_problem()
  for arrayType in arrayTypes
    backend = KA.get_backend(adapt(arrayType, zeros(1)))
    gpu = !(backend isa KA.CPU)
    op = JosephProjector(image, g; storage=arrayType)
    @test settings(op, nothing, projection_geometry(op), backend) == (gpu ? (64, launch_tile(JosephProjector(image, g))) : (nothing, ()))
    rays = JosephProjector(image, RayList(g); storage=arrayType)
    @test settings(rays, nothing, projection_geometry(rays), backend) == (nothing, ())
    vop = VoxelDrivenProjector(image, g; storage=arrayType)
    @test settings(vop, nothing, projection_geometry(vop), backend) == (nothing, gpu ? (2,) : (8,))
    x, y = rand(imagesize(JosephProjector(image, g))...), rand(datasize(g)...)
    for P in PROJECTORS
      ref = P(image, g; eltype=Float64)
      for layout in (P === VoxelDrivenProjector ? ((3,),) : ((4, 8), (4, 1, 8), (1, 4, 8)))
        op = P(image, g; eltype=Float32, storage=arrayType, launch=LaunchConfig(; workgroupsize=32, layout))
        @test agree(op * adapt(arrayType{Float32}, x), ref * x, Float32)
        @test agree(adjoint(op) * adapt(arrayType{Float32}, y), adjoint(ref) * y, Float32)
      end
      # a workgroup size larger than the device allows fails when the projector runs
      big = LaunchConfig(; workgroupsize=KA.KernelInterface.max_work_group_size(backend) + 1)
      op = P(image, g; eltype=Float32, storage=arrayType, launch=big)
      @test_throws ArgumentError op * adapt(arrayType{Float32}, x)
      @test_throws ArgumentError adjoint(op) * adapt(arrayType{Float32}, y)
    end
  end
end

# The element type of the image grid does not matter: the operators convert the grid to their own
# element type. A grid whose numbers are exact in Float32 gives the same operator from a Float32 and
# a Float64 grid: equal forward projections (bitwise for the ray-driven projectors, see
# `same_projection`) and back projections up to the order of the atomic additions. A grid whose
# numbers are not exact in Float32 is a slightly different grid in Float32: equal to Float32
# accuracy.
@testitem "device: element type of the image grid" tags = [:operators, :gpu] setup = [Backends, DeviceProblem, Projections] begin
  g = helical_cone_beam(; angles=range(0, 3pi, 7), pitch=4, dso=30, dsd=60, nu=13, nv=9, du=1.17, dv=0.93)
  grid(G, center) = GridGeometry((8, 7, 6); spacing=G.((1.0, 1.25, 0.75)), center=G.(center))
  for P in PROJECTORS, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $arrayType{$T}" begin
      exact = (-0.375, -0.125, 0.25)
      op32, op64 = (P(grid(G, exact), g; eltype=T, storage=arrayType) for G in (Float32, Float64))
      @test eltype(image_geometry(op32)) == Float32 && eltype(op32) == T
      x = adapt(arrayType, rand(T, imagesize(op64)...))
      y = adapt(arrayType, rand(T, datasize(op64)...))
      @test same_projection(P, Array(op32 * x), Array(op64 * x))
      @test isapprox(Array(adjoint(op32) * y), Array(adjoint(op64) * y); rtol=sqrt(eps(T)))

      rounded = (-0.37, -0.1375, 0.184)
      op32, op64 = (P(grid(G, rounded), g; eltype=T, storage=arrayType) for G in (Float32, Float64))
      @test agree(op32 * x, Array(op64 * x), Float32)
      @test agree(adjoint(op32) * y, Array(adjoint(op64) * y), Float32)
    end
  end
end
