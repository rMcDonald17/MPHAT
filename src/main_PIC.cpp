#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <exception>
#include <iostream>

// Your Project Headers
#include "Boundaries.hpp"
#include "Diagnostics.hpp"
#include "GatherPush.hpp"
#include "InputParser.hpp"
#include "Output.hpp"
#include "Particles.hpp"
#include "PoissonSolver.hpp"
#include "Scatter_Charge.hpp"
#include "SpeciesState.hpp"
#include "Units.hpp"

// ==========================================================
// HOC ARCHITECTURE: Define Dimension at Compile Time
// ==========================================================
#ifndef DIMENSION
#define DIMENSION 1
#endif
constexpr int Dim = DIMENSION;

int main(int argc, char *argv[]) {

  // ==========================================================
  // DYNAMIC INPUT FILE PARSING
  // ==========================================================
  SimConfig config_data = parse_command_line(argc, argv);

  // ==========================================
  // Startup Check
  // ==========================================

  // Plasma parameters from the species actually loaded
  double n_total = 0.0, omega_sq = 0.0, inv_lambda_sq = 0.0, v_max = 0.0;
  for (const auto &s : config_data.species) {
    n_total += s.density;
    omega_sq +=
        s.density * s.charge * s.charge / (UnitSystem::epsilon0 * s.mass);
    if (s.temperature_K > 0.0)
      inv_lambda_sq += s.density * s.charge * s.charge /
                       (UnitSystem::epsilon0 * UnitSystem::Boltzmann_constant *
                        s.temperature_K);
    const double v_th =
        std::sqrt(UnitSystem::Boltzmann_constant * s.temperature_K / s.mass);
    v_max = std::max(v_max, std::abs(s.drift_velocity) + v_th);
  }
  const double omega_pe = std::sqrt(omega_sq);
  const double lambda_D = 1.0 / std::sqrt(inv_lambda_sq);

  int num_cells = config_data.num_cells;

  // --- Startup stability check (host-side, runs once) ---
  double dt = config_data.dt;
  double length = config_data.length;
  double dx = length / config_data.num_cells;

  std::cout << "Plasma: n_total = " << n_total << " m^-3"
            << " | omega_pe = " << omega_pe << " rad/s"
            << " | lambda_D = " << lambda_D << " m\n";

  if (omega_pe * dt > 0.2)
    std::cerr << "WARNING: omega_pe*dt = " << omega_pe * dt << " > 0.2\n";
  if (dx / lambda_D > 1.0)
    std::cerr << "WARNING: dx/lambda_D = " << dx / lambda_D << " > 1\n";
  if (v_max * dt / dx > 1.0)
    std::cerr << "WARNING: v_max*dt/dx = " << v_max * dt / dx << " > 1\n";

  // GHOST CELL ALLOCATION:
  // +1 for the standard physical end node (i = num_cells)
  // +2 extra padding nodes (ghost cells) to guarantee memory safety
  // for Cloud-in-Cell interpolation at the boundaries. etc
  int n_points = num_cells + 3;

  BoundaryConfig<Dim> config;
  config.min_bounds[0] = 0.0;
  config.max_bounds[0] = length;

  // Convert the strings from JSON into the strong Enums
  try {
    config.min_bc[0] = get_boundary_enum(config_data.bc_left);
    config.max_bc[0] = get_boundary_enum(config_data.bc_right);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }

  // Calculate total number of particles across all defined species
  int total_particles = 0;
  for (const auto &sp : config_data.species) {
    total_particles += sp.num_particles;
  }

  // ==========================================
  // KOKKOS EXECUTION SCOPE
  // ==========================================
  Kokkos::initialize(argc, argv);
  {
    std::cout << "space: " << Kokkos::DefaultExecutionSpace::name()
              << std::endl;

    Kokkos::Random_XorShift64_Pool<> rand_pool(config_data.random_seed);

    // 1. Instantiate the Solver Object
    PoissonSolver<Dim> solver(n_points, length, config,
                              get_field_solver_enum(config_data.field_solver));

    // 2. Allocate particles using the new SoA constructor
    ParticlesSoA<Dim> particles(total_particles);

    // 3. Initialize All Species
    initialize_particles<Dim>(particles, config_data.species, length, rand_pool,
                              config_data.pert_enabled,
                              config_data.pert_amplitude,
                              config_data.pert_mode);

    std::cout << "D: init_particles" << std::endl;

    // 1. Initialize the struct directly on the host
    SpeciesState species_data;
    species_data.num_species = config_data.species.size();

    // 2. Populate the arrays and pre-calculate the heavy math
    for (int s = 0; s < species_data.num_species; ++s) {
      double mass = config_data.species[s].mass;
      double charge = config_data.species[s].charge;
      int n_sp = config_data.species[s].num_particles;

      // weight FIRST — everything else depends on it
      double W = (config_data.species[s].density * config_data.length) / n_sp;
      species_data.masses[s] = config_data.species[s].mass * W;
      species_data.charges[s] = config_data.species[s].charge * W;
      species_data.q_over_m[s] =
          config_data.species[s].charge / config_data.species[s].mass;

      // q/m from BARE values — W cancels, must not use weighted arrays
      species_data.q_over_m[s] = charge / mass;

      // macroparticle charge and mass carry the weight
      species_data.charges[s] = charge * W;
      species_data.masses[s] = mass * W;
    }

    std::cout << "E: species_data" << std::endl;

    // ==========================================
    // THE MAIN TIME LOOP (The PIC Engine)
    // ==========================================
    std::cout << "Starting Simulation Loop..." << std::endl;

    Kokkos::Timer step_timer;  // Instantiate timer once
    Kokkos::Timer total_timer; // new, whole run

    // ---- Prime the leapfrog ONCE, before the time loop ----
    scatter_charge(total_particles, solver.dx, solver.N, particles,
                   solver.rho_q, species_data);

    Kokkos::fence();
    std::cout << "F: first scatter" << std::endl;

    solver.solve(config_data.max_iterations, config_data.solver_tolerance);

    Kokkos::fence();
    std::cout << "G: first solve" << std::endl;

    Kokkos::parallel_for(
        "PrimeLeapfrog", total_particles, KOKKOS_LAMBDA(const int p) {
          if (!particles.active(p))
            return;
          int id = particles.species_id(p);
          double x = particles.pos(p, 0);
          int i = (int)(x / solver.dx);
          double f = (x - i * solver.dx) / solver.dx;
          double E = solver.E_field(i) * (1.0 - f) + solver.E_field(i + 1) * f;
          particles.vel(p, 0) -= 0.5 * species_data.q_over_m[id] * E * dt;
        });

    for (int step = 0; step < config_data.max_steps; ++step) {
      /////////////
      if (step == 0) {
        // Kokkos::Array elements are already accessible on the host! No mirrors
        // needed.
        std::cout << "--- SPECIES CONSTANTS CHECK (STEP 0) ---" << std::endl;
        std::cout << "Species 0 Mass: " << species_data.masses[0]
                  << " | Charge: " << species_data.charges[0] << std::endl;
      }
      ////////////
      // STEP A: Particles -> Grid
      scatter_charge(total_particles, solver.dx, solver.N, particles,
                     solver.rho_q, species_data);

      // STEP B: Solve Physics on Grid
      solver.solve(config_data.max_iterations, config_data.solver_tolerance);

      // STEP C & D (FUSED): Grid -> Particles Push and Apply Boundaries
      // Notice we are now passing 'config' as the final argument
      gather_and_push<Dim>(total_particles, solver.dx, dt, particles,
                           solver.E_field, species_data, config);

      // ==========================================
      // FILE OUTPUT (Always executed)
      // ==========================================

      // Fields — own interval
      if (config_data.dump_fields_enabled &&
          step % config_data.dump_fields_interval == 0) {
        dump_fields(step, solver, config_data.field_prefix);
      }

      // Particles — own interval
      if (config_data.dump_particles_enabled &&
          step % config_data.dump_particles_interval == 0) {
        int current_offset = 0;
        for (const auto &sp : config_data.species) {
          int start_idx = current_offset;
          int end_idx = current_offset + sp.num_particles;
          current_offset += sp.num_particles;

          auto &requested = config_data.dump_species;
          bool dump_this =
              requested.empty() || std::find(requested.begin(), requested.end(),
                                             sp.name) != requested.end();
          if (dump_this) {
            dump_particles(step, particles, config_data.particle_prefix,
                           sp.name, start_idx, end_idx,
                           config_data.dump_particles_stride);
          }
        }
      }

// ==========================================
// OPTIONAL COMPILE-TIME DIAGNOSTICS
// ==========================================
#ifdef ENABLE_DIAGNOSTICS
      if (step % config_data.diagnostic_interval == 0) {
        std::cout << "\nWriting diagnostics at step " << step << "..."
                  << std::endl;

        // Print Timing and Physics Data
        Diagnostics::print_step_time(step_timer, step,
                                     config_data.diagnostic_interval);
        Diagnostics::print_energy<Dim>(total_particles, particles, solver,
                                       species_data);
        Diagnostics::print_particle_loss<Dim>(total_particles, particles);

        Diagnostics::print_max_cfl<Dim>(total_particles, particles, dt, dx);
      }
#endif

    } // ================= END OF MAIN TIME LOOP =================

    Kokkos::fence(); // ensure all kernels finished before stopping the clock
    const double elapsed = total_timer.seconds();
    const double steps = static_cast<double>(config_data.max_steps);

    std::cout << "\n=== Run summary ===" << std::endl;
    std::cout << "  Backend:        " << Kokkos::DefaultExecutionSpace::name()
              << std::endl;
    std::cout << "  Total time:     " << elapsed << " s" << std::endl;
    std::cout << "  Steps:          " << config_data.max_steps << std::endl;
    std::cout << "  Time per step:  " << elapsed / steps << " s" << std::endl;
    std::cout << "  Throughput:     " << (total_particles * steps) / elapsed
              << " particle-steps/s" << std::endl;

    std::cout << "Simulation Complete." << std::endl;

  } // End of Kokkos Execution Scope (Frees device memory)

  Kokkos::finalize();
  return 0;
}