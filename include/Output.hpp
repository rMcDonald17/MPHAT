#pragma once

#include "Particles.hpp"
#include "PoissonSolver.hpp"
#include <Kokkos_Core.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

// ========================================================================
// FIELD IO (Currently 1D specific)
// ========================================================================
template <int Dim>
inline void dump_fields(int step, const PoissonSolver<Dim> &solver,
                        const std::string &prefix) {
  auto phi_host = Kokkos::create_mirror_view(solver.phi);
  auto rho_host = Kokkos::create_mirror_view(solver.rho_q);
  auto E_host = Kokkos::create_mirror_view(solver.E_field);

  Kokkos::deep_copy(phi_host, solver.phi);
  Kokkos::deep_copy(rho_host, solver.rho_q);
  Kokkos::deep_copy(E_host, solver.E_field);

  // Use the dynamic prefix here
  std::string filename = prefix + "_" + std::to_string(step) + ".csv";
  std::ofstream file(filename);

  if (file.is_open()) {
    file << "x,rho,phi,E\n";
    for (int i = 0; i < solver.N; ++i) {
      double x = i * solver.dx;
      file << std::scientific << std::setprecision(6) << x << "," << rho_host(i)
           << "," << phi_host(i) << "," << E_host(i) << "\n";
    }
    file.close();
  } else {
    std::cerr << "Failed to open " << filename << " for writing.\n";
  }
}

// ========================================================================
// PARTICLE IO (Dimensionally Agnostic)
// ========================================================================
template <int Dim>
void dump_particles(int step, ParticlesSoA<Dim> particles, // <-- SoA Signature
                    const std::string &prefix, const std::string &species_name,
                    int start_idx, int end_idx, int stride = 1) {

  // 1. Slice the specific Device Views using Kokkos::subview
  // We use Kokkos::ALL to keep all columns (dimensions) while slicing rows
  // (particles)
  auto pos_sub = Kokkos::subview(
      particles.pos, std::make_pair(start_idx, end_idx), Kokkos::ALL);
  auto vel_sub = Kokkos::subview(
      particles.vel, std::make_pair(start_idx, end_idx), Kokkos::ALL);
  auto active_sub =
      Kokkos::subview(particles.active, std::make_pair(start_idx, end_idx));

  // 2. Mirror and copy these specific subviews to the Host CPU
  auto pos_host = Kokkos::create_mirror_view(pos_sub);
  auto vel_host = Kokkos::create_mirror_view(vel_sub);
  auto active_host = Kokkos::create_mirror_view(active_sub);

  Kokkos::deep_copy(pos_host, pos_sub);
  Kokkos::deep_copy(vel_host, vel_sub);
  Kokkos::deep_copy(active_host, active_sub);

  std::string filename =
      prefix + "_" + species_name + "_" + std::to_string(step) + ".csv";
  std::ofstream file(filename);

  if (file.is_open()) {
    file << "id";
    for (int d = 0; d < Dim; ++d)
      file << ",pos_" << d;

    // Velocity is always 3 for 1D3V, 2D3V, or 3D3V
    for (int d = 0; d < 3; ++d)
      file << ",vel_" << d;
    file << "\n";

    for (int p = 0; p < pos_host.extent(0); p += stride) {
      if (active_host(p)) {
        file << std::scientific << std::setprecision(6) << (p + start_idx);

        // Position uses Dim
        for (int d = 0; d < Dim; ++d)
          file << "," << pos_host(p, d);

        // Velocity uses 3
        for (int d = 0; d < 3; ++d)
          file << "," << vel_host(p, d);
        file << "\n";
      }
    }
    file.close();
  } else {
    std::cerr << "Failed to open " << filename << " for writing.\n";
  }
}