#include "InputParser.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

SimConfig parse_input_file(const std::string &filename) {
  std::ifstream f(filename);
  if (!f.is_open()) {
    throw std::runtime_error("CRITICAL ERROR: Failed to open input file.");
  }

  json j = json::parse(f, nullptr, true, true);
  SimConfig config;

  // Control (Now includes time parameters)
  config.max_iterations = j["control"]["max_iterations"];
  config.solver_tolerance = j["control"]["solver_tolerance"];
  config.field_solver =
      j["control"].value("field_solver", std::string("direct"));
  config.diagnostic_interval = j["control"]["diagnostic_interval"];
  config.random_seed = j["control"]["random_seed"];
  config.dt = j["control"]["dt"];
  config.max_steps = j["control"]["max_steps"];

  // Geometry & Boundaries
  config.length = j["geometry"]["length"];
  config.num_cells = j["geometry"]["num_cells"];
  config.bc_left = j["boundaries"]["left"];
  config.bc_right = j["boundaries"]["right"];

  // Parse Species Array
  for (const auto &sp : j["species"]) {
    SpeciesConfig species;
    species.name = sp["name"];
    species.num_particles = sp["num_particles"];
    species.density = sp["density_m3"];
    species.temperature_K = sp["temperature_K"];
    species.drift_velocity = sp["drift_velocity_m_s"];
    species.mass = sp["mass_kg"];
    species.charge = sp["charge_C"];
    config.species.push_back(species);
  }

  /// ---- Output settings (top-level "output"), opt-in everywhere ----
  // Philosophy: nothing dumps unless explicitly enabled. Missing block and
  // missing key both resolve to "off", so "unspecified" has one meaning.
  if (j.contains("output")) {
    auto &out = j["output"];

    config.field_prefix =
        out.value("file_prefix_fields", std::string("fields"));
    config.particle_prefix =
        out.value("file_prefix_particles", std::string("particles"));

    // dump_fields: { "enabled": bool, "stride": int, "interval": int }
    auto df = out.value("dump_fields", json::object());
    config.dump_fields_enabled = df.value("enabled", false); // opt-in
    config.dump_fields_stride = df.value("stride", 1);
    config.dump_fields_interval =
        df.value("interval", config.diagnostic_interval);

    // dump_particles: same shape
    auto dp = out.value("dump_particles", json::object());
    config.dump_particles_enabled = dp.value("enabled", false); // opt-in
    config.dump_particles_stride = dp.value("stride", 1);
    config.dump_particles_interval =
        dp.value("interval", config.diagnostic_interval);

    if (out.contains("dump_species")) {
      for (const auto &sp : out["dump_species"])
        config.dump_species.push_back(sp);
    }
  } else {
    // No output block at all -> everything off, but every field still set
    // (unset ints are UB, and a zero interval would crash on step % interval).
    config.field_prefix = "fields";
    config.particle_prefix = "particles";
    config.dump_fields_enabled = false;
    config.dump_fields_stride = 1;
    config.dump_fields_interval = config.diagnostic_interval;
    config.dump_particles_enabled = false;
    config.dump_particles_stride = 1;
    config.dump_particles_interval = config.diagnostic_interval;
  }

  // Safely parse perturbation if it exists
  if (j["control"].contains("perturbation")) {
    config.pert_enabled = j["control"]["perturbation"]["enabled"];
    config.pert_amplitude = j["control"]["perturbation"]["amplitude"];
    config.pert_mode = j["control"]["perturbation"]["mode"];
  } else {
    config.pert_enabled = false;
    config.pert_amplitude = 0.0;
    config.pert_mode = 1;
  }

  return config;
}

SimConfig parse_command_line(int argc, char *argv[]) {
  std::string config_filename = "input.json";

  if (argc > 1) {
    config_filename = argv[1];
  } else {
    std::cout << "[INFO] No input file specified. Defaulting to: "
              << config_filename << std::endl;
  }

  try {
    // Attempt to parse and return the config
    return parse_input_file(config_filename);
  } catch (const std::exception &e) {
    // If it fails, print the error and terminate the program
    std::cerr << "CRITICAL ERROR during initialization:\n"
              << e.what() << std::endl;
    std::exit(EXIT_FAILURE);
  }
}