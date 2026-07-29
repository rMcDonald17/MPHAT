// ==========================================================================
// test_poisson.cpp
//
// Verifies the field solve against an analytic solution.
//
// For rho(x) = rho0 * sin(kx) with k = 2*pi/L on a periodic domain, the
// continuum solution of  d2(phi)/dx2 = -rho/eps0  is
//
//     phi(x) = rho0 * sin(kx) / (eps0 * k^2)
//
// The code solves the *discrete* system, whose eigenvalue for the three-point
// stencil is -(4/dx^2) sin^2(k dx / 2) rather than -k^2. Two checks follow:
//
//   1. Against the discrete-exact solution, to machine precision. This tests
//      that the solver inverts the operator it claims to.
//   2. Against the continuum solution, which should agree to O(dx^2). This
//      confirms the discretisation is second order.
//
// A solver with an incorrect charge normalisation, a missing 1/eps0, or a
// missing zero-mean projection fails check 1 immediately.
// ==========================================================================

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>

#include "Boundaries.hpp"
#include "PoissonSolver.hpp"
#include "Units.hpp"

namespace {

int failures = 0;

void check(bool condition, const char *what) {
  std::printf("  [%s] %s\n", condition ? "PASS" : "FAIL", what);
  if (!condition)
    ++failures;
}

// Run one solve of rho = rho0*sin(kx) on num_cells and return the max
// absolute deviation from the discrete-exact and continuum solutions.
struct Errors {
  double vs_discrete;
  double vs_continuum;
  double phi_scale;
};

Errors run_case(int num_cells, double L, FieldSolveMethod method) {
  constexpr int Dim = 1;
  const double eps0 = UnitSystem::epsilon0;
  const double rho0 = 1.0e-8; // C/m^3, arbitrary
  const double k = 2.0 * M_PI / L;
  const int n_points = num_cells + 3;
  const double dx = L / num_cells;

  BoundaryConfig<Dim> bc;
  bc.min_bounds[0] = 0.0;
  bc.max_bounds[0] = L;
  bc.min_bc[0] = BoundaryType::Periodic;
  bc.max_bc[0] = BoundaryType::Periodic;

  PoissonSolver<Dim> solver(n_points, L, bc, method);

  // Fill rho with the analytic profile over the physical cells.
  auto rho = solver.rho_q;
  Kokkos::deep_copy(rho, 0.0);
  Kokkos::parallel_for(
      "FillRho", Kokkos::RangePolicy<>(0, num_cells),
      KOKKOS_LAMBDA(const int i) { rho(i) = rho0 * Kokkos::sin(k * i * dx); });

  solver.solve(20000, 1.0e-14);

  // Discrete eigenvalue of the three-point Laplacian for this mode.
  const double s = std::sin(0.5 * k * dx);
  const double lambda_discrete = (4.0 / (dx * dx)) * s * s;
  const double amp_discrete = rho0 / (eps0 * lambda_discrete);
  const double amp_continuum = rho0 / (eps0 * k * k);

  auto phi_host = Kokkos::create_mirror_view(solver.phi);
  Kokkos::deep_copy(phi_host, solver.phi);

  Errors e{0.0, 0.0, amp_continuum};
  for (int i = 0; i < num_cells; ++i) {
    const double x = i * dx;
    e.vs_discrete = std::max(
        e.vs_discrete, std::abs(phi_host(i) - amp_discrete * std::sin(k * x)));
    e.vs_continuum =
        std::max(e.vs_continuum,
                 std::abs(phi_host(i) - amp_continuum * std::sin(k * x)));
  }
  return e;
}

} // namespace

int main(int argc, char *argv[]) {
  Kokkos::initialize(argc, argv);
  {
    const double L = 0.002;

    std::printf("Poisson solver: rho = rho0*sin(2*pi*x/L), periodic\n\n");

    // ------------------------------------------------------------------
    // 1. Direct solver reproduces the discrete operator exactly.
    // ------------------------------------------------------------------
    std::printf("Direct solver, 412 cells:\n");
    Errors d = run_case(412, L, FieldSolveMethod::Direct);
    const double rel_discrete = d.vs_discrete / d.phi_scale;
    const double rel_continuum = d.vs_continuum / d.phi_scale;
    std::printf("  relative error vs discrete-exact : %.3e\n", rel_discrete);
    std::printf("  relative error vs continuum      : %.3e\n", rel_continuum);
    check(rel_discrete < 1.0e-10,
          "direct solve matches the discrete solution to ~machine precision");
    check(
        rel_continuum < 1.0e-4,
        "direct solve matches the continuum solution to discretisation order");

    // ------------------------------------------------------------------
    // 2. Second-order convergence: halving dx should quarter the error
    //    against the continuum solution.
    // ------------------------------------------------------------------
    std::printf("\nGrid convergence (vs continuum):\n");
    Errors c1 = run_case(128, L, FieldSolveMethod::Direct);
    Errors c2 = run_case(256, L, FieldSolveMethod::Direct);
    const double ratio = c1.vs_continuum / c2.vs_continuum;
    std::printf("  err(128) = %.3e, err(256) = %.3e, ratio = %.2f\n",
                c1.vs_continuum, c2.vs_continuum, ratio);
    check(ratio > 3.5 && ratio < 4.5,
          "error decreases as O(dx^2) under grid refinement");

    // ------------------------------------------------------------------
    // 3. Jacobi agrees with the direct solve, given enough sweeps.
    //    Uses a coarse grid because Jacobi converges as O(N^2) in sweeps.
    // ------------------------------------------------------------------
    std::printf("\nJacobi cross-check, 64 cells:\n");
    Errors j = run_case(64, L, FieldSolveMethod::Jacobi);
    const double rel_j = j.vs_discrete / j.phi_scale;
    std::printf("  relative error vs discrete-exact : %.3e\n", rel_j);
    check(rel_j < 1.0e-3,
          "jacobi converges toward the same solution as the direct solve");

    std::printf("\n%s (%d failure%s)\n",
                failures == 0 ? "ALL PASSED" : "FAILED", failures,
                failures == 1 ? "" : "s");
  }
  Kokkos::finalize();
  return failures == 0 ? 0 : 1;
}