#pragma once
#include "Boundaries.hpp"
#include "Particles.hpp" //
#include "SpeciesState.hpp"
#include <Kokkos_Core.hpp>

// We now template on dimensionality
template <int Dim>
void gather_and_push(int num_particles, double dx, double dt,
                     ParticlesSoA<Dim> particles,
                     Kokkos::View<double *> E_field, SpeciesState species,
                     const BoundaryConfig<Dim> &bc_config) {

  Kokkos::parallel_for(
      "GatherPushAndBoundaries", num_particles, KOKKOS_LAMBDA(const int p) {
        const double dx_l = dx;
        const double dt_l = dt;
        const auto E_l = E_field;
        const auto species_l = species;

        if (!particles.active(p))
          return;

        const int id = particles.species_id(p);

        if constexpr (Dim == 1) {
          const double x_p = particles.pos(p, 0);
          const int i = static_cast<int>(Kokkos::floor(x_p / dx_l));
          const double fraction = (x_p - (i * dx_l)) / dx_l;

          const double E_particle =
              E_l(i) * (1.0 - fraction) + E_l(i + 1) * fraction;

          particles.vel(p, 0) += species_l.q_over_m[id] * E_particle * dt_l;
          particles.pos(p, 0) += particles.vel(p, 0) * dt_l;
        }

        apply_all_boundaries<Dim>(p, particles, bc_config);
      });
}