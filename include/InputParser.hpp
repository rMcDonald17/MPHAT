#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

// Struct to hold individual species data
struct SpeciesConfig {
  std::string name;
  int num_particles;
  double density;
  double temperature_K;
  double drift_velocity;
  double mass;
  double charge;
};

// Struct to hold the global simulation configuration
struct SimConfig {
  int max_iterations;
  double solver_tolerance;
  int diagnostic_interval;
  uint64_t random_seed;
  std::string field_solver;

  double length;
  int num_cells;
  std::string bc_left;
  std::string bc_right;

  double dt;
  int max_steps;

  // Output Settings
  std::string field_prefix;
  std::string particle_prefix;
  bool dump_fields_enabled;
  int dump_fields_stride;
  int dump_fields_interval;
  bool dump_particles_enabled;
  int dump_particles_stride;
  int dump_particles_interval;
  std::vector<std::string> dump_species;

  // Perturbation Settings
  bool pert_enabled;
  double pert_amplitude;
  int pert_mode;

  std::vector<SpeciesConfig> species;
};

// Function declaration
SimConfig parse_input_file(const std::string &filename);

// wrapper function
SimConfig parse_command_line(int argc, char *argv[]);