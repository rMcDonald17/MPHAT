#pragma once

#include "Particles.hpp"
#include "SpeciesState.hpp"
#include <Kokkos_Core.hpp>

// Template on Dimension!
template <int Dim>
void scatter_charge(int num_particles, double dx, int n_points,
                    ParticlesSoA<Dim> particles, Kokkos::View<double *> rho_q,
                    SpeciesState species) {

  // 1. Zero out the charge density array before every new time step
  // Note: For future 2D/3D scaling, rho_q will likely become a
  // multi-dimensional View, but deep_copy works perfectly regardless of the
  // View's rank
  Kokkos::deep_copy(rho_q, 0.0);

  // 2. Parallel loop over all PARTICLES (not grid points)
  Kokkos::parallel_for(
      "ScatterKernel", num_particles, KOKKOS_LAMBDA(const int p) {
        // nvcc: an extended __host__ __device__ lambda cannot first-capture a
        // variable inside `if constexpr`, so bind everything up front.
        const double dx_l = dx;
        const auto rho_l = rho_q;
        const auto species_l = species;

        if (!particles.active(p))
          return;

        const int id = particles.species_id(p);

        if constexpr (Dim == 1) {
          const double x_p = particles.pos(p, 0);
          const int i = static_cast<int>(Kokkos::floor(x_p / dx_l));
          const double fraction = (x_p - (i * dx_l)) / dx_l;
          const double q_p = species_l.charges[id];

          Kokkos::atomic_add(&rho_l(i), (q_p * (1.0 - fraction)) / dx_l);
          Kokkos::atomic_add(&rho_l(i + 1), (q_p * fraction) / dx_l);
        }
      });
}