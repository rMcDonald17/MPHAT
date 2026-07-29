#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <cmath>
#include <vector>

#include "InputParser.hpp"
#include "Units.hpp"

// =======================================================================
// STRUCT-OF-ARRAYS (SoA) PARTICLE DATA STRUCTURE
// =======================================================================
template <int Dim> struct ParticlesSoA {
  int num_particles;

  Kokkos::View<double **> pos;       // Extents: (num_particles, Dim)
  Kokkos::View<double **> vel;       // Extents: (num_particles, 3)
  Kokkos::View<bool *> active;       // Extents: (num_particles)
  Kokkos::View<int8_t *> species_id; // Extents: (num_particles)

  // Constructor dynamically allocates the internal views
  ParticlesSoA(int n) : num_particles(n) {
    pos = Kokkos::View<double **>("pos", n, Dim);
    vel = Kokkos::View<double **>("vel", n, 3);
    active = Kokkos::View<bool *>("active", n);
    species_id = Kokkos::View<int8_t *>("species_id", n);
  }

  // Default constructor required by Kokkos to pass the struct to the GPU
  ParticlesSoA() = default;
};

// =======================================================================
// PARTICLE INITIALIZATION ROUTINE (UPDATED FOR SoA)
// =======================================================================
template <int Dim>
void initialize_particles(ParticlesSoA<Dim> particles, // <-- Updated Signature
                          const std::vector<SpeciesConfig> &species_configs,
                          double length,
                          Kokkos::Random_XorShift64_Pool<> rand_pool,
                          bool pert_enabled, double pert_amplitude,
                          int pert_mode) {
  int offset = 0;
  int species_index = 0;

  // Pre-calculate the wave number
  double k = (pert_mode * 2.0 * M_PI) / length;

  for (const auto &sp : species_configs) {
    int n_sp = sp.num_particles;

    // 1. Calculate the true SI thermal velocity
    double v_th = std::sqrt(
        (UnitSystem::Boltzmann_constant * sp.temperature_K) / sp.mass);
    double drift = sp.drift_velocity;

    Kokkos::parallel_for(
        "InitSpecies_" + sp.name, Kokkos::RangePolicy<>(offset, offset + n_sp),
        KOKKOS_LAMBDA(const int p) {
          auto rand_gen = rand_pool.get_state();
          double x_pos = 0.0;

          if (pert_enabled) {
            // ACCEPT-REJECT ALGORITHM FOR DENSITY PERTURBATION
            bool accepted = false;
            while (!accepted) {
              x_pos = Kokkos::rand<decltype(rand_gen), double>::draw(
                  rand_gen, 0.0, length);

              double target_prob =
                  (1.0 + pert_amplitude * Kokkos::cos(k * x_pos)) /
                  (1.0 + pert_amplitude);
              double dice_roll = Kokkos::rand<decltype(rand_gen), double>::draw(
                  rand_gen, 0.0, 1.0);

              if (dice_roll < target_prob) {
                accepted = true;
              }
            }
          } else {
            // STANDARD UNIFORM DISTRIBUTION
            x_pos = Kokkos::rand<decltype(rand_gen), double>::draw(rand_gen,
                                                                   0.0, length);
          }

          // --- SoA SYNTAX ---
          particles.pos(p, 0) = x_pos;
          particles.vel(p, 0) = drift + (rand_gen.normal() * v_th);
          particles.vel(p, 1) = rand_gen.normal() * v_th;
          particles.vel(p, 2) = rand_gen.normal() * v_th;

          particles.species_id(p) = species_index;
          particles.active(p) = true;

          rand_pool.free_state(rand_gen);
        });

    offset += n_sp;
    species_index++;
  }
  Kokkos::fence();
}
