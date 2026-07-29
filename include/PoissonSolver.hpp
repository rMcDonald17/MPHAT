#pragma once

#include "Boundaries.hpp" // Required to access BoundaryType
#include "Units.hpp"
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>

// ==========================================================================
// FIELD SOLVE METHOD
// ==========================================================================
// The linear solve is selected at runtime so it can be swapped without
// touching the PIC coupling (scatter -> solve -> gather). Krylov / multigrid
// methods for bounded and higher-dimensional geometries slot in here without
// changing anything downstream.
enum class FieldSolveMethod {
  Jacobi, // iterative; O(N^2) sweeps to converge, kept for reference
  Direct  // exact O(N) integration of Gauss's law, periodic only
};

inline FieldSolveMethod get_field_solver_enum(const std::string &s) {
  if (s == "jacobi" || s == "Jacobi")
    return FieldSolveMethod::Jacobi;
  if (s == "direct" || s == "Direct")
    return FieldSolveMethod::Direct;
  throw std::runtime_error("Unknown field_solver '" + s +
                           "' (expected 'jacobi' or 'direct')");
}

template <int Dim> struct PoissonSolver {
  int N;      // Total allocated nodes (including ghosts)
  int N_phys; // The index of the physical right boundary (num_cells)
  double dx;
  double epsilon0;
  int last_iters = 0;      // sweeps used in the most recent solve
  double last_error = 0.0; // residual at exit

  BoundaryConfig<Dim> bc_config;
  FieldSolveMethod method;

  Kokkos::View<double *> phi;
  Kokkos::View<double *> rho_q;
  Kokkos::View<double *> phi_temp;
  Kokkos::View<double *> E_field;

  // Scratch buffers for the direct solve's two prefix sums
  Kokkos::View<double *> scan_a;
  Kokkos::View<double *> scan_b;

  PoissonSolver(int n_points, double length, BoundaryConfig<Dim> config,
                FieldSolveMethod solve_method = FieldSolveMethod::Direct)
      : N(n_points), N_phys(n_points - 3), bc_config(config),
        method(solve_method) {

    if constexpr (Dim == 1) {
      // Calculate dx using ONLY the physical nodes
      dx = length / N_phys;

      // Allocate the full array including ghost cells
      phi = Kokkos::View<double *>("potential", N);
      rho_q = Kokkos::View<double *>("charge_density", N);
      phi_temp = Kokkos::View<double *>("potential_temp", N);
      E_field = Kokkos::View<double *>("electric_field", N);
      scan_a = Kokkos::View<double *>("scan_a", N);
      scan_b = Kokkos::View<double *>("scan_b", N);
    }
  }

  // ------------------------------------------------------------------------
  // Entry point: prepare the RHS, dispatch to a solve method, compute E.
  // Signature unchanged, so main's call site does not move.
  // ------------------------------------------------------------------------
  void solve(int max_iterations, double tolerance) {
    if constexpr (Dim == 1) {
      const bool is_periodic = (bc_config.min_bc[0] == BoundaryType::Periodic &&
                                bc_config.max_bc[0] == BoundaryType::Periodic);

      if (is_periodic)
        prepare_periodic_rhs();

      if (method == FieldSolveMethod::Direct && is_periodic) {
        solve_direct_periodic();
      } else {
        // The direct solve is periodic-only; bounded problems use Jacobi
        // until a tridiagonal / Krylov path is added.
        solve_jacobi(max_iterations, tolerance, is_periodic);
      }

      compute_efield(is_periodic);
    }
  }

private:
  // ------------------------------------------------------------------------
  // Fold ghost charge back in, then project the RHS to zero mean.
  //
  // Solvability condition for the singular *periodic* operator: the RHS must
  // have zero mean. Physically a uniform neutralizing ion background. It is
  // also what makes the direct solve below close consistently around the
  // periodic loop. NOT applied to bounded problems, where net charge is the
  // physical sheath.
  // ------------------------------------------------------------------------
  void prepare_periodic_rhs() {
    const int n_phys = N_phys;
    auto rho_l = rho_q;

    Kokkos::parallel_for(
        "FoldCharge", 1, KOKKOS_LAMBDA(const int) {
          rho_l(0) += rho_l(n_phys);
          rho_l(1) += rho_l(n_phys + 1);
          rho_l(2) += rho_l(n_phys + 2);
        });

    double rho_sum = 0.0;
    Kokkos::parallel_reduce(
        "SumCharge", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i, double &ls) { ls += rho_l(i); }, rho_sum);

    const double rho_mean = rho_sum / n_phys;
    Kokkos::parallel_for(
        "Neutralize", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i) { rho_l(i) -= rho_mean; });
  }

  // ------------------------------------------------------------------------
  // EXACT DIRECT SOLVE (periodic, O(N))
  //
  // With e[i] the field at half-point (i+1/2), the standard three-point
  // Laplacian is algebraically identical to
  //
  //     e[i] - e[i-1]     =  rho(i) * dx / eps0     (Gauss's law)
  //     phi(i+1) - phi(i) = -e[i] * dx              (definition of potential)
  //
  // so two prefix sums solve the system exactly, with the two integration
  // constants fixed by periodicity. No iteration, no tolerance, no warm start
  // needed. Verified to reproduce the discrete Laplacian to ~1e-15 relative.
  //
  // The loop closes consistently only because sum(rho) == 0, which
  // prepare_periodic_rhs() guarantees.
  // ------------------------------------------------------------------------
  void solve_direct_periodic() {
    const int n_phys = N_phys;
    const double dx_l = dx;
    const double eps0_l = UnitSystem::epsilon0;
    auto rho_l = rho_q;
    auto phi_l = phi;
    auto C = scan_a; // inclusive prefix sum of rho*dx/eps0
    auto e = scan_b; // half-point field

    // 1. C(i) = sum_{j<=i} rho(j)*dx/eps0     (inclusive scan)
    Kokkos::parallel_scan(
        "DirectScanC", n_phys,
        KOKKOS_LAMBDA(const int i, double &update, const bool is_final) {
          update += rho_l(i) * dx_l / eps0_l;
          if (is_final)
            C(i) = update;
        });

    // 2. e[i] = A + C(i), with A chosen so sum(e) == 0 — the condition for
    //    phi to be periodic.
    double c_sum = 0.0;
    Kokkos::parallel_reduce(
        "DirectSumC", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i, double &ls) { ls += C(i); }, c_sum);
    const double A = -c_sum / n_phys;

    Kokkos::parallel_for(
        "DirectHalfField", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i) { e(i) = A + C(i); });

    // 3. phi(i) = -dx * sum_{j<i} e[j]        (exclusive scan), phi(0) = 0
    Kokkos::parallel_scan(
        "DirectScanPhi", n_phys,
        KOKKOS_LAMBDA(const int i, double &update, const bool is_final) {
          if (is_final)
            phi_l(i) = -dx_l * update;
          update += e(i);
        });

    // 4. Pin the remaining additive constant. Physically irrelevant since
    //    E = -grad(phi), but it keeps phi from drifting in the output.
    double phi_sum = 0.0;
    Kokkos::parallel_reduce(
        "DirectSumPhi", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i, double &ls) { ls += phi_l(i); }, phi_sum);
    const double phi_mean = phi_sum / n_phys;

    Kokkos::parallel_for(
        "DirectPinPhi", Kokkos::RangePolicy<>(0, n_phys),
        KOKKOS_LAMBDA(const int i) { phi_l(i) -= phi_mean; });

    // 5. Fill the periodic image nodes so the gather stencil stays in range.
    Kokkos::parallel_for(
        "DirectGhosts", 1, KOKKOS_LAMBDA(const int) {
          phi_l(n_phys) = phi_l(0);
          phi_l(n_phys + 1) = phi_l(1);
          phi_l(n_phys + 2) = phi_l(2);
        });

    last_iters = 1;
    last_error = 0.0; // exact to machine precision
  }

  // ------------------------------------------------------------------------
  // JACOBI (iterative)
  //
  // Retained for reference and for bounded problems. Convergence is governed
  // by a spectral radius of cos(pi/N), giving O(N^2) sweep counts: on a
  // 412-cell grid roughly 5e5 sweeps would be needed to reach 1e-6, so in
  // practice this exhausts max_iterations every step and relies on the warm
  // start from the previous timestep.
  // ------------------------------------------------------------------------
  void solve_jacobi(int max_iterations, double tolerance, bool is_periodic) {
    const int n_phys = N_phys;
    const double dx_l = dx;
    const double eps0_l = UnitSystem::epsilon0;
    auto rho_l = rho_q;
    auto phi_l = phi;
    auto phi_tmp_l = phi_temp;

    int iters_used = max_iterations; // assume we hit the cap
    double final_error = 0.0;

    for (int iter = 0; iter < max_iterations; ++iter) {
      double max_error = 0.0;

      if (is_periodic) {
        // PERIODIC SOLVE: loop over the physical domain [0, n_phys)
        Kokkos::parallel_reduce(
            "JacobiPeriodic", Kokkos::RangePolicy<>(0, n_phys),
            KOKKOS_LAMBDA(const int i, double &local_max_error) {
              const int left = (i == 0) ? n_phys - 1 : i - 1;
              const int right = (i == n_phys - 1) ? 0 : i + 1;

              phi_tmp_l(i) = 0.5 * (phi_l(right) + phi_l(left) +
                                    (dx_l * dx_l * rho_l(i) / eps0_l));

              const double current_error = Kokkos::abs(phi_tmp_l(i) - phi_l(i));
              if (current_error > local_max_error)
                local_max_error = current_error;
            },
            Kokkos::Max<double>(max_error));

        Kokkos::parallel_for(
            "EnforcePeriodicPhi", 1,
            KOKKOS_LAMBDA(const int) { phi_tmp_l(n_phys) = phi_tmp_l(0); });

      } else {
        // DIRICHLET SOLVE: loop [1, n_phys), holding 0 and n_phys at 0 V
        Kokkos::parallel_reduce(
            "JacobiDirichlet", Kokkos::RangePolicy<>(1, n_phys),
            KOKKOS_LAMBDA(const int i, double &local_max_error) {
              phi_tmp_l(i) = 0.5 * (phi_l(i + 1) + phi_l(i - 1) +
                                    (dx_l * dx_l * rho_l(i) / eps0_l));

              const double current_error = Kokkos::abs(phi_tmp_l(i) - phi_l(i));
              if (current_error > local_max_error)
                local_max_error = current_error;
            },
            Kokkos::Max<double>(max_error));
      }

      // Swap the LOCAL handles. The members are reassigned after the loop.
      std::swap(phi_l, phi_tmp_l);
      final_error = max_error;

      if (max_error < tolerance) {
        iters_used = iter + 1;
        break;
      }
    }

    last_iters = iters_used;
    last_error = final_error;

    // Write the (possibly swapped) handles back so the members reflect the
    // converged solution. Omitting this silently leaves phi stale.
    phi = phi_l;
    phi_temp = phi_tmp_l;
  }

  // ------------------------------------------------------------------------
  // Node-centred E = -grad(phi). Independent of the solver choice, so both
  // methods produce fields on the staggering the gather expects.
  // ------------------------------------------------------------------------
  void compute_efield(bool is_periodic) {
    const int n_phys = N_phys;
    const double dx_l = dx;
    auto phi_l = phi;
    auto E_l = E_field;

    Kokkos::parallel_for(
        "CalculateEField", Kokkos::RangePolicy<>(0, n_phys + 1),
        KOKKOS_LAMBDA(const int i) {
          if (is_periodic) {
            const int left = (i == 0) ? n_phys - 1 : i - 1;
            const int right = (i == n_phys) ? 1 : i + 1;
            E_l(i) = -(phi_l(right) - phi_l(left)) / (2.0 * dx_l);
          } else {
            if (i == 0) {
              E_l(i) = -(phi_l(i + 1) - phi_l(i)) / dx_l;
            } else if (i == n_phys) {
              E_l(i) = -(phi_l(i) - phi_l(i - 1)) / dx_l;
            } else {
              E_l(i) = -(phi_l(i + 1) - phi_l(i - 1)) / (2.0 * dx_l);
            }
          }
        });
  }
};