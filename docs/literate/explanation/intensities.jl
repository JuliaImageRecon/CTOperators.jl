# # From Intensities to Line Integrals
#
# The projectors compute line integrals of the attenuation coefficient. A scanner counts photons.
# This page shows how the two are related, for one ray and for a detector cell that many rays reach.
#
# ## One ray
#
# The source sends photons along a ray toward a detector cell. Without an object the cell counts
# ``I_0`` of them (per unit of time), measured in a scan without the object. With the object in
# the beam it counts ``I``. On a short piece ``ds`` of the ray, a photon is absorbed or scattered out
# of the ray with the probability ``\mu \, ds``, where ``\mu`` is the linear attenuation coefficient
# at that point (per mm, if lengths are in mm). Of the ``I(s)`` photons that reach the piece,
# ``\mu(s) \, I(s) \, ds`` are removed on average:
#
# ```math
# \frac{dI}{ds} = -\mu(s) \, I(s).
# ```
#
# The loss is proportional to the number of photons present, and the solution is the Beer-Lambert
# law,
#
# ```math
# I = I_0 \exp\left(-\int_\text{ray} \mu \, ds\right) = I_0 \exp(-p).
# ```
#
# The attenuation coefficient is the image ``x``, and ``p`` is the line integral a projector
# computes. Through 2 mm of a material with ``\mu = 0.5`` per mm, ``p = 1`` and a fraction
# ``\exp(-1) \approx 0.37`` of the photons arrives; through 8 mm, ``p = 4`` and ``0.018``.
#
# The logarithm turns the measured fraction back into the line integral,
#
# ```math
# p = -\log \frac{I}{I_0},
# ```
#
# which is linear in the image. This is why a projector is a linear operator, and why the data of
# the projectors are line integrals, not photon counts.
#
# The model assumes:
#
# * **One attenuation image.** Every voxel has one value ``\mu``, the same for all photons of the
#   beam.
# * **No scattered photons in the cells.** A photon scattered out of a ray is lost; it is not counted
#   in another cell.
# * **Mean counts.** ``I`` is the mean number of photons; the counts of a real scan are random
#   around it. The reconstructions in these docs fit line integrals by least squares.
#
# ## Several rays per data element
#
# A data element does not belong to one ray. Its cell has an area: the photons that reach one cell
# come along many rays, each with its own line integral ``p_k``. [`sampled`](@ref) averages the line
# integrals of such rays with normalized weights ``w_k`` ([Sampling the Detector Cells](@ref)),
#
# ```math
# \bar p = \sum_k w_k p_k,
# ```
#
# which is linear in the image. The cell itself sums the photons of all its rays before the logarithm
# is taken, ``-\log \sum_k w_k \exp(-p_k)``. The two agree when all rays of the data element see the
# same line integral, and differ at the edges of dense objects. CTReco.jl provides the second model:
# [Averaging over a Detector Cell](https://JuliaImageRecon.github.io/CTReco.jl/dev/generated/explanation/intensity_model/)
# explains it.
