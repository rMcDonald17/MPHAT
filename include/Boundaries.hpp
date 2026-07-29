#pragma once
#include "Particles.hpp"
#include <Kokkos_Core.hpp>
#include <string> // Added to support the string declaration below

// 1. The Enum remains unchanged (Runtime flexibility)
enum class BoundaryType { Vacuum, Reflecting, Periodic };

// ====================================================================
// HOST-ONLY HELPER DECLARATION
// The implementation safely lives in Boundaries.cpp
// ====================================================================
BoundaryType get_boundary_enum(const std::string &input_string);

// 2. The Templated Config (Compile-time strictness)
template <int Dim> struct BoundaryConfig {
  double min_bounds[Dim];
  double max_bounds[Dim];

  BoundaryType min_bc[Dim];
  BoundaryType max_bc[Dim];
};

// 3. The Core Logic (Agnostic to total dimensions, just handles a 1D slice)
KOKKOS_INLINE_FUNCTION
void apply_single_axis_boundary(double &pos, double &vel, double min_val,
                                double max_val, BoundaryType min_bc,
                                BoundaryType max_bc, bool &active) {
  const double L = max_val - min_val;

  // Periodic is symmetric — handle it once for both edges.
  if (min_bc == BoundaryType::Periodic && max_bc == BoundaryType::Periodic) {
    // Wrap any position into [min_val, max_val) regardless of how many
    // domain widths it overshot.
    pos = pos - L * Kokkos::floor((pos - min_val) / L);
    return;
  }

  if (pos < min_val) {
    switch (min_bc) {
    case BoundaryType::Reflecting:
      pos = 2.0 * min_val - pos;
      vel = -vel;
      break;
    case BoundaryType::Vacuum:
      active = false;
      break;
    case BoundaryType::Periodic: /* handled above */
      break;
    }
  } else if (pos > max_val) {
    switch (max_bc) {
    case BoundaryType::Reflecting:
      pos = 2.0 * max_val - pos;
      vel = -vel;
      break;
    case BoundaryType::Vacuum:
      active = false;
      break;
    case BoundaryType::Periodic: /* handled above */
      break;
    }
  }
}

// 4. The Dispatcher Kernel Function
template <int Dim>
KOKKOS_INLINE_FUNCTION void
apply_all_boundaries(int p, ParticlesSoA<Dim> particles,
                     const BoundaryConfig<Dim> &config) {
  for (int d = 0; d < Dim; ++d) {
    if (!particles.active(p))
      return;

    // Pass the specific 2D view indices directly to the 1D solver by reference
    apply_single_axis_boundary(particles.pos(p, d), particles.vel(p, d),
                               config.min_bounds[d], config.max_bounds[d],
                               config.min_bc[d], config.max_bc[d],
                               particles.active(p));
  }
}