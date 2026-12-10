# Masks (src/operators/masks.jl): a projector with an image mask (keyword `imagemask`) and a ray
# mask (keyword `raymask`) applies M_rays A M_image, the exact adjoint M_image Aᵀ M_rays, on every
# device. The projectors of the package skip masked rays in their kernels and clip the rays to the
# box of the image mask; the results must equal those of the unmasked projector applied to masked
# inputs.

@testsnippet MaskProblem begin
  using ImageGeoms: ImageGeom, MaskCircle
  using LinearAlgebra, Adapt
  using CTOperators: image_mask, ray_mask, handles_raymask

  # a 3D image with two masks, the circular field of view and a box-shaped region of interest, a
  # helical cone beam and a random ray mask with about 20 % masked rays
  function mask_problem()
    dims = (10, 9, 7)
    image = GridGeometry(dims; spacing=(1.0, 1.25, 0.8), center=(-0.37, -0.1375, 0.184))
    circle = ImageGeom(MaskCircle(); dims, deltas=(1.0, 1.25, 0.8), offsets=(0.37, 0.11, -0.23)).mask
    roi = falses(dims...)
    roi[3:7, 2:6, 2:5] .= true
    g = helical_cone_beam(; angles=range(0, 3pi, 7), pitch=4, dso=30, dsd=60, nu=13, nv=9, du=1.17, dv=0.93)
    raymask = rand(datasize(g)...) .> 0.2
    image, circle, roi, g, raymask
  end
end

@testitem "masks: semantics and adjoint" tags = [:operators, :gpu] setup = [Backends, MaskProblem] begin
  using Random
  Random.seed!(3)
  image, circle, roi, g, raymask = mask_problem()
  for P in (SiddonProjector, JosephProjector, DistanceDrivenProjector, VoxelDrivenProjector), m in (circle, roi),
      arrayType in arrayTypes, T in floatTypes
    @testset "$P, mask of $(count(m)) voxels, $arrayType{$T}" begin
      op = P(image, g; imagemask=adapt(arrayType, m), eltype=T, storage=arrayType, raymask)
      plain = P(image, g; eltype=Float64)
      x, y = rand(size(image)...), rand(datasize(g)...)
      fx = Array(op * adapt(arrayType{T}, x))
      by = Array(adjoint(op) * adapt(arrayType{T}, y))
      # equal to the unmasked projector on masked inputs (also checks the clipping to the mask's box)
      @test isapprox(fx, raymask .* (plain * (m .* x)); rtol=sqrt(eps(T)))
      @test isapprox(by, m .* (adjoint(plain) * (raymask .* y)); rtol=sqrt(eps(T)))
      # exact zeros outside the masks
      @test all(iszero, fx[.!raymask]) && all(iszero, by[.!m])
      # exact adjoint
      xd, yd = adapt(arrayType{T}, rand(T, size(image)...)), adapt(arrayType{T}, rand(T, datasize(g)...))
      @test isapprox(sum(vec(op * xd) .* vec(yd)), sum(vec(xd) .* vec(adjoint(op) * yd)); rtol=100eps(T))
    end
  end
end

@testitem "masks: interface, subset, adapt" tags = [:operators] setup = [MaskProblem] begin
  image, circle, roi, g, raymask = mask_problem()
  op = JosephProjector(image, g; imagemask=circle, eltype=Float64, raymask)
  @test image_mask(op) == circle && ray_mask(op) == raymask && handles_raymask(op)
  plain = JosephProjector(image, g)
  @test isnothing(image_mask(plain)) && isnothing(ray_mask(plain))
  # a mask without false entries is no mask
  @test isnothing(image_mask(JosephProjector(image, g; imagemask=trues(size(image)))))
  # subset takes the views of the ray mask; adapt and similar projectors keep the masks
  sub = subset(op, [2, 5])
  @test ray_mask(sub) == raymask[:, :, [2, 5]] && image_mask(sub) == circle
  x = rand(size(image)...)
  @test sub * x ≈ (op * x)[:, :, [2, 5]]
  op32 = adapt(Array{Float32}, op)
  @test ray_mask(op32) == raymask && image_mask(op32) == circle
  # the ray mask also as a vector; masks of the wrong size
  @test ray_mask(JosephProjector(image, g; raymask=vec(raymask))) == raymask
  @test_throws DimensionMismatch JosephProjector(image, g; raymask=trues(3))
  @test_throws DimensionMismatch JosephProjector(image, g; imagemask=trues(3, 3, 3))
  # an empty image mask: no voxel, all projections zero
  @test all(iszero, SiddonProjector(image, g; imagemask=falses(size(image)), eltype=Float64) * x)
  # an ImageGeom (ImageGeoms extension) gives the grid and its mask as the image mask
  ig = ImageGeom(MaskCircle(); dims=size(image), deltas=(1.0, 1.25, 0.8), offsets=(0.37, 0.11, -0.23))
  fromig = JosephProjector(ig, g; eltype=Float64, raymask)
  @test image_geometry(fromig) ≈ image && image_mask(fromig) == circle
  @test isapprox(fromig * x, op * x; rtol=1e-6)   # ImageGeoms positions are Float32
  @test isnothing(image_mask(JosephProjector(ig, g; imagemask=nothing)))
end

# A projector of another package that stores an image mask but does not apply it gets the semantics
# of the mask from the generic layer.
@testitem "masks: generic layer for other projectors" tags = [:operators] setup = [MaskProblem] begin
  using CTOperators: AbstractProjector, ProjectorMasks
  import CTOperators: projection_geometry, image_geometry, projector_masks, forward!, backward!
  struct WrappedProjector{T,G,P,M} <: AbstractProjector{T,G}
    inner::P    # a projector without mask, doing the work
    mask::M
  end
  WrappedProjector(image, g, mask) =
    WrappedProjector{Float64,typeof(g),Any,typeof(mask)}(SiddonProjector(image, g; eltype=Float64), mask)
  projection_geometry(op::WrappedProjector) = projection_geometry(op.inner)
  image_geometry(op::WrappedProjector) = image_geometry(op.inner)
  projector_masks(op::WrappedProjector) = ProjectorMasks(op.mask, nothing)
  CTOperators.KA.get_backend(op::WrappedProjector) = CTOperators.KA.get_backend(op.inner)
  forward!(y, op::WrappedProjector, x) = forward!(y, op.inner, x)
  backward!(x, op::WrappedProjector, y) = backward!(x, op.inner, y)

  image, circle, roi, g, raymask = mask_problem()
  op = WrappedProjector(image, g, roi)
  @test !handles_raymask(op) && image_mask(op) == roi
  x, y = rand(size(image)...), rand(datasize(g)...)
  @test op * x ≈ op.inner * (roi .* x)
  @test adjoint(op) * y ≈ roi .* (adjoint(op.inner) * y)
end
