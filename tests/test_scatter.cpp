// ==========================================================================
// test_scatter.cpp
//
// Verifies charge deposition.
//
//   1. Conservation: the charge deposited on the grid equals the charge
//      carried by the particles, sum(rho * dx) == N * q * W. This catches a
//      missing or doubled macroparticle weight, which otherwise shows up only
//      as fields that are wrong by orders of magnitude.
//
//   2. Cloud-in-cell weighting: a single particle placed exactly on a node
//      deposits entirely to that node; one placed at a cell centre splits
//      evenly between the two adjacent nodes.
//
//   3. Uniform loading produces uniform density: particles spread evenly
//      across the domain give rho ~= n * q at every interior node.
//
// The scatter kernel deposits into nodes i and i+1, so the sum runs over the
// full allocation including ghost padding.
// ==========================================================================

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>

#include "Particles.hpp"
#include "Scatter_Charge.hpp"
#include "SpeciesState.hpp"

namespace {

int failures = 0;

void check(bool condition, const char *what) {
  std::printf("  [%s] %s\n", condition ? "PASS" : "FAIL", what);
  if (!condition)
    ++failures;
}

constexpr int Dim = 1;

// Sum rho*dx over the whole allocation -> total deposited charge.
double total_deposited_charge(Kokkos::View<double *> rho, int n_points,
                              double dx) {
  double sum = 0.0;
  Kokkos::parallel_reduce(
      "SumRho", Kokkos::RangePolicy<>(0, n_points),
      KOKKOS_LAMBDA(const int i, double &ls) { ls += rho(i) * dx; }, sum);
  return sum;
}

SpeciesState make_species(double q, double m, double W) {
  SpeciesState s;
  s.num_species = 1;
  s.weights[0] = W;
  s.charges[0] = q * W; // macroparticle charge carries the weight
  s.masses[0] = m * W;
  s.q_over_m[0] = q / m; // weight cancels in the ratio
  return s;
}

} // namespace

int main(int argc, char *argv[]) {
  Kokkos::initialize(argc, argv);
  {
    const double L = 0.002;
    const int num_cells = 412;
    const int n_points = num_cells + 3;
    const double dx = L / num_cells;

    const double q = -1.602176634e-19;
    const double m = 9.10938356e-31;
    const double density = 5.0e15;

    // ------------------------------------------------------------------
    // 1. Charge conservation with uniformly distributed particles
    // ------------------------------------------------------------------
    std::printf("Charge deposition\n\n");

    const int n_part = 10000;
    const double W = density * L / n_part;
    SpeciesState species = make_species(q, m, W);

    ParticlesSoA<Dim> particles(n_part);
    Kokkos::parallel_for(
        "PlaceUniform", n_part, KOKKOS_LAMBDA(const int p) {
          particles.pos(p, 0) = (p + 0.5) * (L / n_part);
          particles.vel(p, 0) = 0.0;
          particles.vel(p, 1) = 0.0;
          particles.vel(p, 2) = 0.0;
          particles.active(p) = true;
          particles.species_id(p) = 0;
        });

    Kokkos::View<double *> rho("rho", n_points);
    scatter_charge<Dim>(n_part, dx, n_points, particles, rho, species);

    const double deposited = total_deposited_charge(rho, n_points, dx);
    const double expected = n_part * q * W;
    const double rel = std::abs(deposited - expected) / std::abs(expected);

    std::printf("  expected total charge  : %.6e C\n", expected);
    std::printf("  deposited total charge : %.6e C\n", deposited);
    std::printf("  relative error         : %.3e\n", rel);
    check(rel < 1.0e-12, "scatter conserves total charge");

    // Physical density recovered: rho ~= density * q away from the edges.
    auto rho_host = Kokkos::create_mirror_view(rho);
    Kokkos::deep_copy(rho_host, rho);
    const double rho_expected = density * q;
    double worst = 0.0;
    for (int i = 2; i < num_cells - 2; ++i)
      worst = std::max(worst, std::abs(rho_host(i) - rho_expected) /
                                  std::abs(rho_expected));
    std::printf("\n  expected rho (interior): %.6e C/m^3\n", rho_expected);
    std::printf("  worst interior deviation: %.3e\n", worst);
    check(worst < 1.0e-3,
          "uniform loading recovers the declared number density");

    // ------------------------------------------------------------------
    // 2. Cloud-in-cell weighting for single particles
    // ------------------------------------------------------------------
    std::printf("\nCloud-in-cell weighting\n\n");

    ParticlesSoA<Dim> one(1);
    Kokkos::View<double *> rho1("rho1", n_points);
    const double qW = q * W;

    // (a) exactly on node 10 -> all charge to node 10
    Kokkos::parallel_for(
        "PlaceOnNode", 1, KOKKOS_LAMBDA(const int) {
          one.pos(0, 0) = 10.0 * dx;
          one.active(0) = true;
          one.species_id(0) = 0;
        });
    scatter_charge<Dim>(1, dx, n_points, one, rho1, species);
    auto h1 = Kokkos::create_mirror_view(rho1);
    Kokkos::deep_copy(h1, rho1);

    const double on_node = h1(10) * dx;
    const double neighbour = h1(11) * dx;
    std::printf("  particle at node 10: node10 = %.4f qW, node11 = %.4f qW\n",
                on_node / qW, neighbour / qW);
    check(std::abs(on_node / qW - 1.0) < 1.0e-12,
          "particle on a node deposits fully to that node");
    check(std::abs(neighbour / qW) < 1.0e-12,
          "particle on a node deposits nothing to its neighbour");

    // (b) at the centre of cell 10 -> split evenly
    Kokkos::parallel_for(
        "PlaceMidCell", 1,
        KOKKOS_LAMBDA(const int) { one.pos(0, 0) = 10.5 * dx; });
    scatter_charge<Dim>(1, dx, n_points, one, rho1, species);
    Kokkos::deep_copy(h1, rho1);

    const double left = h1(10) * dx;
    const double right = h1(11) * dx;
    std::printf(
        "  particle at cell centre: node10 = %.4f qW, node11 = %.4f qW\n",
        left / qW, right / qW);
    check(std::abs(left / qW - 0.5) < 1.0e-12,
          "particle at a cell centre deposits half to the left node");
    check(std::abs(right / qW - 0.5) < 1.0e-12,
          "particle at a cell centre deposits half to the right node");

    // (c) conservation holds for the single particle too
    const double single_total = total_deposited_charge(rho1, n_points, dx);
    check(std::abs(single_total / qW - 1.0) < 1.0e-12,
          "single-particle deposition conserves charge");

    std::printf("\n%s (%d failure%s)\n",
                failures == 0 ? "ALL PASSED" : "FAILED", failures,
                failures == 1 ? "" : "s");
  }
  Kokkos::finalize();
  return failures == 0 ? 0 : 1;
}