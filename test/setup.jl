# Setups shared by the test items.

# Ray helpers: the bridge to ImagePhantoms.jl's exact line integrals.
@testsnippet Rays begin
  using LinearAlgebra, StaticArrays

  # Coordinates (u, v, ϕ, θ) of ImagePhantoms.jl's 3D `radon` for the line through a and b. Its
  # lines are u e₁ + v e₃ + t e₂ with e₁ = (cos ϕ, sin ϕ, 0), e₂ = (−sin ϕ cos θ, cos ϕ cos θ, sin θ)
  # (the direction) and e₃ = (sin ϕ sin θ, −cos ϕ sin θ, cos θ).
  function line_coordinates(a, b)
    d = normalize(b - a)
    theta = asin(clamp(d[3], -1, 1))
    phi = atan(-d[1], d[2])
    sphi, cphi = sincos(phi)
    stheta, ctheta = sincos(theta)
    e1 = SVector(cphi, sphi, 0)
    e3 = SVector(sphi * stheta, -cphi * stheta, ctheta)
    dot(a, e1), dot(a, e3), phi, theta
  end

  # distance of the origin from the line through a and b
  line_distance(a, b) = norm(cross(a, normalize(b - a)))

  # all rays of a geometry on the CPU
  allrays(g) = [ray(g, i) for i in 1:nrays(g)]
end

# Array and element types under test: Array (KernelAbstractions' CPU backend) and, with
# test/gpu/run.jl, the backend chosen by CTOPERATORS_TEST_DEVICE: a GPU, or JLArrays (the GPU code
# path run on the CPU).
@testsnippet Backends begin
  using Adapt

  arrayTypes = Any[Array]
  floatTypes = [Float32, Float64]
  let device = get(ENV, "CTOPERATORS_TEST_DEVICE", "")
    if !isempty(device)
      pkg, name = Dict("jlarrays" => ("JLArrays", :JLArray), "cuda" => ("CUDA", :CuArray),
                       "rocm" => ("AMDGPU", :ROCArray), "metal" => ("Metal", :MtlArray))[device]
      push!(arrayTypes, getproperty(Base.require(Base.identify_package(pkg)), name))
      device == "metal" && (floatTypes = [Float32])   # Metal has no Float64
    end
  end
end

# How two forward projections of the same input compare, per projector. The ray-driven projectors
# gather: one thread sums each data value in a fixed order, so repeated projections are bitwise
# equal, and data stored in a lower precision are the result rounded once. The voxel-driven
# projector adds into the data with atomic additions in no fixed order, in the element type of the
# data: equal up to the rounding of that type.
@testsnippet Projections begin
  atomic_forward(P) = P <: VoxelDrivenProjector
  same_projection(P, a, b; rtol=sqrt(eps(eltype(a)))) = atomic_forward(P) ? isapprox(a, b; rtol) : a == b
end

# An image that throws an error for an index outside, also in code with @inbounds, and rays of many kinds
# through an image: random ones, along axes and diagonals, through corners of voxels, in planes between
# voxels, almost parallel to the boundaries and along them.
@testsnippet RayTraversal begin
  using LinearAlgebra, Random, StaticArrays
  using CTOperators: VoxelGrid, Gather, RayLine, RaySegment

  struct CheckedImage{T} <: AbstractVector{T}
    values::Vector{T}
  end
  Base.size(image::CheckedImage) = size(image.values)
  Base.getindex(image::CheckedImage, i::Int) =
    1 <= i <= length(image.values) ? image.values[i] : error("index $i outside of the image")

  function rays_of_all_kinds(rng, image, center, n)
    dims, c = SVector(size(image)), SVector(center)
    one_of(xs) = rand(rng, xs)
    map(1:n) do r
      kind = mod(r, 5)
      d = kind == 0 ? randn(rng, SVector{3,Float64}) :
          kind == 1 ? SVector{3,Float64}(one_of((-1, 1)), one_of(-1:1), one_of(-1:1)) :
          kind == 2 ? SVector(randn(rng), randn(rng), 0.0) :
          kind == 3 ? SVector(1.0, 1e-6randn(rng), 1e-4randn(rng)) :
          SVector(ntuple(k -> k == argmax(dims) ? 1.0 : one_of(0:1) * randn(rng) * 10.0^one_of(-9:-1), 3))
      m = kind == 4 ? SVector(ntuple(k -> k == argmax(dims) ? 0.0 : one_of((-1, 1)) * (dims[k] - 1) / 2, 3)) :
          (rand(rng, SVector{3,Float64}) .- 0.5) .* 1.2 .* dims
      if one_of(1:3) == 1
        m = round.(2m) / 2
      end
      d = normalize(d)
      s = one_of((0.3, 3.0, 2.0 * maximum(dims)))
      c + m - s * d, c + m + s * d, one_of((RayLine(), RaySegment()))
    end
  end
end
