# LinearOperatorCollection.jl: the normal operator of a projector, on which the solvers of
# RegularizedLeastSquares.jl rely, equals the back projection of the weighted forward projection, with
# masks and several rays per cell, also for a weighted projector ProdOp(WeightingOp(w), op).

@testitem "LinearOperatorCollection: normal operator" tags = [:operators, :gpu] setup = [Backends] begin
  using Adapt, LinearAlgebra, LinearOperatorCollection, LinearOperators
  image = GridGeometry((12, 10, 6); spacing=(1.0, 1.1, 0.9), center=(0, 0, 0))
  imagemask = [hypot(i - 6.5, j - 5.5) < 5 for i in 1:12, j in 1:10, k in 1:6]
  g = circular_cone_beam(; angles=range(0, 2pi, 7)[1:6], dso=40, dsd=70, nu=14, nv=8, du=1.6)
  raymask = rand(datasize(g)...) .> 0.2
  multi = CTOperators.CellSampled(g, JitteredPoints(2; seed=1))
  cases = ((SiddonProjector, g), (SiddonProjector, multi), (JosephProjector, g), (JosephProjector, multi),
           (DistanceDrivenProjector, g), (VoxelDrivenProjector, g))
  for (P, geometry) in cases, arrayType in arrayTypes, T in floatTypes
    @testset "$P, $(nameof(typeof(geometry))), $arrayType{$T}" begin
      op = P(image, geometry; eltype=T, storage=arrayType, imagemask, raymask)
      x = adapt(arrayType{T}, rand(T, prod(size(image))))
      w = adapt(arrayType{T}, rand(T, prod(datasize(g))))
      N, Nw = normalOperator(op), normalOperator(op, w)
      @test LinearOperators.storage_type(N) == typeof(x) && size(N) == (length(x), length(x))
      @test isapprox(Array(N * x), Array(vec(adjoint(op) * (op * x))); rtol=sqrt(eps(T)))
      @test isapprox(Array(Nw * x), Array(vec(adjoint(op) * (w .* vec(op * x)))); rtol=sqrt(eps(T)))
      Np = normalOperator(ProdOp(WeightingOp(w), op))
      @test isapprox(Array(Np * x), Array(vec(adjoint(op) * (w .^ 2 .* vec(op * x)))); rtol=sqrt(eps(T)))
    end
  end
end
