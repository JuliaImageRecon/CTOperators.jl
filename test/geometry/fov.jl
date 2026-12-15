@testitem "Field of view: position and extent" tags = [:geometry] begin
  using Adapt, LinearAlgebra
  angles = range(0, 2pi, 25)[1:24]
  # parallel beams: the detector itself
  g = parallel_beam(; angles=range(0, pi, 13)[1:12], nu=20, nv=10, du=0.5, dv=0.8)
  @test fov(g) ≈ [10, 10, 8] && norm(fov_center(g)) < 1e-10
  # cone beams: the edge ray of the fan and the height at the axis
  scan = (; angles, dso=60, dsd=100, nu=24, nv=12, du=1.2, dv=1.5)
  flat, arc = circular_cone_beam(; scan...), circular_cone_beam(; scan..., detector=:arc)
  @test fov(flat) ≈ [2 * 60 * sin(atan(14.4, 100)), 2 * 60 * sin(atan(14.4, 100)), 18 * 0.6]
  @test fov(arc) ≈ [2 * 60 * sin(0.144), 2 * 60 * sin(0.144), 18 * 0.6]
  @test norm(fov_center(flat)) < 1e-10 && norm(fov_center(arc)) < 1e-10
  # a shifted detector: the edge farther from the axis; along the axis the center moves
  for detector in (:flat, :arc)
    h = circular_cone_beam(; scan..., offset_u=8, offset_v=3, source_z=5, detector)
    far = 20 * 1.2
    @test fov(h)[1] ≈ 2 * 60 * sin(detector === :flat ? atan(far, 100) : far / 100)
    @test fov(h)[3] ≈ 18 * 0.6 && fov_center(h) ≈ [0, 0, 5 - 3 * 1.5 * 0.6]
  end
  h = parallel_beam(; angles=range(0, pi, 13)[1:12], nu=20, nv=10, du=0.5, offset_u=-4)
  @test fov(h) ≈ [14, 14, 5] && norm(fov_center(h)) < 1e-10
  # an axis along x that does not pass through the origin
  R, t = [0.0 0 1; 1 0 0; 0 1 0], [3.0, -2, 7]
  moved = ConeBeam(R * flat.source .+ t, R * flat.center .+ t, R * flat.u, R * flat.v; nu=24, nv=12)
  @test fov(moved) ≈ fov(flat)[[3, 1, 2]] && fov_center(moved) ≈ t
  # a part of the circle, and the element type of the geometry
  short = circular_cone_beam(; scan..., angles=range(0, 1, 10))
  @test fov(short) ≈ fov(flat) && norm(fov_center(short)) < 1e-8
  g32 = adapt(Array{Float32}, flat)
  @test eltype(fov(g32)) == Float32
  @test fov(g32) ≈ fov(flat) rtol = 1e-4
  # the grid of the example
  n = (16, 16, 8)
  image = GridGeometry(n; spacing=Tuple(fov(flat)) ./ n, center=Tuple(fov_center(flat)))
  @test fov(image) ≈ fov(flat)
end

@testitem "Field of view: agrees with the projection" tags = [:geometry] begin
  using CTOperators: project_point
  angles = range(0, 2pi, 25)[1:24]
  scan = (; angles, dso=60, dsd=100, nu=24, nv=12, du=1.2)
  onrows(h, g) = 1 / 2 <= h.cu <= detectorsize(g)[1] + 1 / 2
  oncolumns(h, g) = 1 / 2 <= h.cv <= detectorsize(g)[2] + 1 / 2
  for (g, centered) in ((circular_cone_beam(; scan...), true), (circular_cone_beam(; scan..., detector=:arc), true),
                        (parallel_beam(; angles, nu=24, nv=12, du=1.2), true),
                        (circular_cone_beam(; scan..., offset_u=8), false),
                        (circular_cone_beam(; scan..., offset_u=8, detector=:arc), false))
    c, (wx, _, wz) = fov_center(g), fov(g)
    seen(r, test) = [test(project_point(g, c + r * [cos(a), sin(a), 0], k), g)
                     for a in range(0, 2pi, 720), k in 1:nviews(g)]
    inside, outside = seen(0.999wx / 2, onrows), seen(1.001wx / 2, onrows)
    # just inside the circle every view (shifted detector: some view) sees a point; just outside some view misses it
    @test centered ? all(inside) : all(any(inside; dims=2)) && !all(inside)
    @test !all(outside)
    for (s, hit) in ((0.999, true), (1.001, false)), sign in (-1, 1)
      @test all(oncolumns(project_point(g, c + [0, 0, sign * s * wz / 2], k), g) == hit for k in 1:nviews(g))
    end
  end
end

@testitem "Field of view: scans without one" tags = [:geometry] begin
  angles = range(0, 4pi, 49)
  helix = helical_cone_beam(; angles, pitch=10, z0=-3, dso=60, dsd=100, nu=24, nv=12, du=1.2)
  @test_throws "along the rotation axis" fov(helix)
  @test fov_center(helix) ≈ [0, 0, 7] atol = 1e-8
  rays = RayList(circular_cone_beam(; angles=range(0, 2pi, 9)[1:8], dso=60, dsd=100, nu=4, nv=2, du=1.2))
  @test_throws "no default field of view" fov(rays)
  @test_throws "no default field of view" fov_center(rays)
  @test_throws "at least 3 views" fov(parallel_beam(; angles=[0, 1], nu=8, nv=4, du=1.0))
  @test_throws "3 different angles" fov(parallel_beam(; angles=[0, 0, pi], nu=8, nv=4, du=1.0))
  g = circular_cone_beam(; angles=range(0, 2pi, 9)[1:8], dso=60, dsd=100, nu=4, nv=2, du=1.2)
  source = copy(g.source)
  source[:, 1] .*= 1.2
  @test_throws "circle or a helix" fov(ConeBeam(source, g.center, g.u, g.v; nu=4, nv=2))
end
