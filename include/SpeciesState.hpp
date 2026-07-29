#pragma once

#include <Kokkos_Array.hpp>
#include <Kokkos_Core.hpp>

// Set a safe maximum for the number of species
constexpr int MAX_SPECIES = 4;

struct SpeciesState {
  int num_species;

  // Fixed-size arrays guarantee O(1) constant memory or register access
  Kokkos::Array<double, MAX_SPECIES> masses;
  Kokkos::Array<double, MAX_SPECIES> charges;
  Kokkos::Array<double, MAX_SPECIES> q_over_m;
  Kokkos::Array<double, MAX_SPECIES> weights;
};