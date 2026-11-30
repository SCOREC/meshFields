/**
 * Checks that the SPR error and size factor do not depend on the partition.
 *
 * The same box mesh is built serially on each rank (the reference) and
 * distributed across all ranks with a ghost layer. The SPR error, size
 * factor, and the extrema of the vertex size field computed on the
 * distributed mesh must match the serial reference.
 */
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "Omega_h_build.hpp"
#include "Omega_h_for.hpp"
#include "Omega_h_recover.hpp" //project_by_fit
#include "Omega_h_shape.hpp"

#include "MeshField_SPR_ErrorEstimator.hpp"

using ExecutionSpace = Kokkos::DefaultExecutionSpace;

using namespace Omega_h;

struct SprResult {
  Real error;
  Real sizeFactor;
  Real sizeMin;
  Real sizeMax;
};

/* a smooth non-polynomial field evaluated at element centroids. a
   polynomial field can be recovered exactly on some elements of the uniform
   box, giving zero error there (which SPR::Error asserts against) */
Reals getElementField(Mesh &mesh) {
  assert(mesh.dim() == 2);
  const auto coords = mesh.coords();
  const auto faces2verts = mesh.ask_elem_verts();
  Write<Real> eps(mesh.nelems(), "eps");
  parallel_for(
      "evalFieldAtCentroids", mesh.nelems(), OMEGA_H_LAMBDA(const LO elm) {
        const auto elmVerts = gather_verts<3>(faces2verts, elm);
        const auto elmCoords = gather_vectors<3, 2>(coords, elmVerts);
        const auto c = average(elmCoords);
        eps[elm] = Kokkos::exp(c[0] + 2 * c[1]);
      });
  return read(eps);
}

template <typename ShapeField>
void setFieldAtVertices(Mesh &mesh, Reals vtxValues, ShapeField field) {
  auto setFieldAtVertices = KOKKOS_LAMBDA(const int &vtx) {
    field(vtx, 0, 0, MeshField::Vertex) = vtxValues[vtx];
  };
  MeshField::parallel_for<typename ShapeField::Ctrlr>(
      {0}, {mesh.nverts()}, setFieldAtVertices, "setFieldAtVertices");
}

/* global min and max of the vertex size field over owned vertices */
std::pair<Real, Real> getOwnedMinMax(Mesh &mesh,
                                     Kokkos::View<MeshField::Real *> size) {
  const auto owned = mesh.owned(VERT);
  Real localMin, localMax;
  Kokkos::parallel_reduce(
      "ownedMinMax", mesh.nverts(),
      KOKKOS_LAMBDA(const int vtx, Real &lmin, Real &lmax) {
        if (owned[vtx]) {
          lmin = Kokkos::min(lmin, size(vtx));
          lmax = Kokkos::max(lmax, size(vtx));
        }
      },
      Kokkos::Min<Real>(localMin), Kokkos::Max<Real>(localMax));
  const auto comm = mesh.comm();
  return {comm->allreduce(localMin, OMEGA_H_MIN),
          comm->allreduce(localMax, OMEGA_H_MAX)};
}

SprResult runSpr(Mesh &mesh) {
  const auto eps = getElementField(mesh);
  const auto epsStar = mesh.sync_array(VERT, project_by_fit(&mesh, eps), 1);

  const auto MeshDim = 2;
  const auto ShapeOrder = 1;
  MeshField::OmegahMeshField<ExecutionSpace, MeshDim,
                             MeshField::KokkosController>
      omf(mesh);
  auto epsStarField =
      omf.CreateLagrangeField<Real, ShapeOrder, MeshDim>().field;
  setFieldAtVertices(mesh, epsStar, epsStarField);

  auto coordField = omf.getCoordField().field;
  const auto [shp, map] =
      MeshField::Omegah::getTriangleElement<ShapeOrder>(mesh);
  MeshField::FieldElement coordFe(mesh.nelems(), coordField, shp, map);

  const Real tolerance = 0.1;
  auto estimation =
      MeshField::SPR::Estimation(mesh, eps, epsStarField, tolerance);
  const auto [size, error] =
      MeshField::SPR::getSprSizeField(estimation, omf, coordFe);
  const auto [sizeMin, sizeMax] = getOwnedMinMax(mesh, size);
  return {error, estimation.size_factor, sizeMin, sizeMax};
}

bool isClose(Real a, Real b, Real tol = 1e-12) {
  return std::abs(a - b) <= tol * std::max(std::abs(a), std::abs(b));
}

bool check(const char *name, Real ref, Real dist, bool verbose) {
  const bool ok = isClose(ref, dist);
  if (verbose) {
    std::cout << std::scientific << std::setprecision(16) << name << " serial "
              << ref << " distributed " << dist << (ok ? "" : " MISMATCH")
              << "\n";
  }
  return ok;
}

int main(int argc, char **argv) {
  auto lib = Library(&argc, &argv);
  auto world = lib.world();
  bool ok = true;
  {
    auto ref = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 0, 8, 8, 0);
    auto dist = build_box(world, OMEGA_H_SIMPLEX, 1, 1, 0, 8, 8, 0);
    // Omega_h::project_by_fit used by spr requires ghosts
    dist.set_parting(OMEGA_H_GHOSTED);

    const auto refResult = runSpr(ref);
    const auto distResult = runSpr(dist);

    const bool verbose = !world->rank();
    if (verbose)
      std::cout << "ranks " << world->size() << "\n";
    ok &= std::isfinite(refResult.error) && refResult.error > 0;
    ok &= check("error", refResult.error, distResult.error, verbose);
    ok &= check("size_factor", refResult.sizeFactor, distResult.sizeFactor,
                verbose);
    ok &= check("size_min", refResult.sizeMin, distResult.sizeMin, verbose);
    ok &= check("size_max", refResult.sizeMax, distResult.sizeMax, verbose);
  }
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
