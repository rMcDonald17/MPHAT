#pragma once

#include "Particles.hpp"
#include "PoissonSolver.hpp"
#include "SpeciesState.hpp"
#include "Units.hpp"
#include <Kokkos_Core.hpp>
#include <iostream>

namespace Diagnostics {

// Helper function to compute and print system energy
template <int Dim>
inline void print_energy(int total_particles,
                         ParticlesSoA<Dim> particles, // <-- SoA Signature
                         const PoissonSolver<Dim> &solver,
                         SpeciesState species) {

  // ---------------------------------------------------------
  // 1. Kinetic Energy Reduction
  // ---------------------------------------------------------
  const auto masses = species.masses;

  double total_ke = 0.0;
  Kokkos::parallel_reduce(
      "KineticEnergy", total_particles,
      KOKKOS_LAMBDA(const int p, double &lsum) {
        if (!particles.active(p))
          return;

        const int id = particles.species_id(p);
        const double m = masses[id];

        double v2 = 0.0;
        for (int d = 0; d < 3; ++d)
          v2 += particles.vel(p, d) * particles.vel(p, d);

        lsum += 0.5 * m * v2;
      },
      total_ke);

  // ---------------------------------------------------------
  // 2. Field Energy Reduction
  // ---------------------------------------------------------
  auto E_field = solver.E_field;
  double dx = solver.dx;
  const double eps0 = UnitSystem::epsilon0;

  double total_field_energy = 0.0;
  const int n_phys = solver.N_phys;
  Kokkos::parallel_reduce(
      "FieldEnergy", n_phys,
      KOKKOS_LAMBDA(const int i, double &lsum) {
        lsum += 0.5 * eps0 * E_field(i) * E_field(i) * dx;
      },
      total_field_energy);

  // Energies in Joules

  std::cout << "  -> Total KE (J): " << total_ke
            << " | Field Energy: " << total_field_energy
            << " | Total: " << (total_ke + total_field_energy) << std::endl;
}

// Helper function to track active particles
template <int Dim>
inline void
print_particle_loss(int total_particles,
                    ParticlesSoA<Dim> particles) { // <-- SoA Signature
  int active_count = 0;
  Kokkos::parallel_reduce(
      "ActiveParticles", total_particles,
      KOKKOS_LAMBDA(const int p, int &lsum) {
        if (particles.active(p)) { // <-- SoA Syntax
          lsum += 1;
        }
      },
      active_count);

  std::cout << "  -> Active Particles: " << active_count << " / "
            << total_particles << " (" << total_particles - active_count
            << " lost)" << std::endl;
}

// NEW: Helper function to track and print interval timing
inline void print_step_time(Kokkos::Timer &timer, int step, int dump_interval) {
  double elapsed_seconds = timer.seconds();

  // Calculate average time per step (handle the step == 0 edge case)
  int steps_in_interval = (step == 0) ? 1 : dump_interval;
  double avg_step_time = elapsed_seconds / steps_in_interval;

  std::cout << "  -> Interval Time: " << elapsed_seconds << " s "
            << "(~" << avg_step_time << " s/step)" << std::endl;

  // Reset the timer for the next interval
  timer.reset();
}

template <int Dim>
void print_max_cfl(int num_particles, ParticlesSoA<Dim> particles, double dt,
                   double dx) {
  double max_cfl = 0.0;
  Kokkos::parallel_reduce(
      "MaxCFL", num_particles,
      KOKKOS_LAMBDA(const int p, double &m) {
        double d = Kokkos::fabs(particles.vel(p, 0) * dt) / dx;
        if (d > m)
          m = d;
      },
      Kokkos::Max<double>(max_cfl));
  Kokkos::printf("max move / dx this step: %g\n", max_cfl);
}

} // namespace Diagnostics
