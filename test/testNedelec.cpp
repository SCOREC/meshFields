#include "MeshField.hpp"
#include "Omega_h_build.hpp"
#include "Omega_h_file.hpp"
#include "Omega_h_simplex.hpp"
#include <cmath>
#include <iostream>
#include <cmath>

using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;

Omega_h::Mesh createMeshBox2D(Omega_h::Library &lib, int nx = 2, int ny = 2,
    double len = 1.0) {
  auto world = lib.world();
  const auto family = OMEGA_H_SIMPLEX;
  // build_box creates 2 * nx * ny triangles (2x2 -> 8 triangles)
  return Omega_h::build_box(world, family, len, len, 0.0, nx, ny, 0);
}

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  auto lib = Omega_h::Library(&argc, &argv);
  {
    constexpr int k = 5;

    auto mesh = createMeshBox2D(lib, 10, 10, 1.0);
    MeshField::OmegahMeshField<ExecutionSpace, 2, MeshField::KokkosController>
      omf(mesh);
    auto fieldWithController =
      omf.template CreateNedelecField<MeshField::Real, k>();

    MeshField::NedelecTriangle<k> ned = fieldWithController.field.shape;
    // Target constant vector field u(x, y) = (ux, uy)
    constexpr MeshField::Real ux = 41.93;
    constexpr MeshField::Real uy = -58.5;

    const auto edgeVerts = mesh.ask_down(1, 0).ab2b;
    const auto coords = mesh.coords();
    const int numEdges = mesh.nedges();

    // Analytically set edge DOFs:
    // integral_0^1 s^r * (u . dx) ds = (u . dx) / (r + 1)
    Kokkos::parallel_for(
        "set_analytic_const_edge_dofs", numEdges,
        KOKKOS_LAMBDA(int edge) {
        const int v0 = edgeVerts[edge * 2];
        const int v1 = edgeVerts[edge * 2 + 1];

        // set edge orientation to be lower global edge index to higher
        const int va = (v0 < v1) ? v0 : v1;
        const int vb = (v0 < v1) ? v1 : v0;

        const MeshField::Real dx = coords[vb * 2] - coords[va * 2];
        const MeshField::Real dy = coords[vb * 2 + 1] - coords[va * 2 + 1];
        const MeshField::Real uDotDx = ux * dx + uy * dy;

        for (int r = 0; r < k; ++r) {
        fieldWithController.field(edge, r, 0, MeshField::Edge) =
        uDotDx / (r + 1);
        }
        });

    const auto triVerts = mesh.ask_down(2, 0).ab2b;
    const int numElems = mesh.nelems();

    if constexpr (k >= 2) {
      //analytically set triangle dofs;
      Kokkos::parallel_for(
          "set_analytic_const_tri_dofs", numElems,
          KOKKOS_LAMBDA(int tri) {
          const int v0 = triVerts[tri * 3 + 0];
          const int v1 = triVerts[tri * 3 + 1];
          const int v2 = triVerts[tri * 3 + 2];

          const MeshField::Real ax = coords[v1 * 2 + 0] - coords[v0 * 2 + 0];
          const MeshField::Real ay = coords[v1 * 2 + 1] - coords[v0 * 2 + 1];
          const MeshField::Real bx = coords[v2 * 2 + 0] - coords[v0 * 2 + 0];
          const MeshField::Real by = coords[v2 * 2 + 1] - coords[v0 * 2 + 1];

          //Jacobian transpose * function u
          const MeshField::Real piolaX = ax * ux + ay * uy;
          const MeshField::Real piolaY = bx * ux + by * uy;

          int d = 0;
          for (int deg = 0; deg < k - 1; ++deg) {
          for (int qX = 0; qX <= deg; ++qX) {
          const int qY = deg - qX;
          const MeshField::Real integral =
            static_cast<MeshField::Real>(ned.factorial(qX) * ned.factorial(qY)) /
            static_cast<MeshField::Real>(ned.factorial(qX + qY + 2));
          fieldWithController.field(tri, d++, 0, MeshField::Triangle) = piolaX * integral;
          fieldWithController.field(tri, d++, 0, MeshField::Triangle) = piolaY * integral;
          }
          }
          });
    } 

    MeshField::FieldElement field(
        numElems, fieldWithController.field, ned,
        MeshField::Omegah::NedelecTriangleToField<k>(mesh));
    const auto [shp, map] = MeshField::Omegah::getTriangleElement<1>(mesh);
    MeshField::FieldElement coordField(numElems,
        omf.getCoordField().field, shp, map);
    MeshField::MappedElement<decltype(field), decltype(coordField),
      MeshField::NedelecTriangleDofTransformation,
      MeshField::CovariantPiolaMap>
        mappedElem(field, coordField,
            MeshField::NedelecTriangleDofTransformation{},
            MeshField::CovariantPiolaMap{});
    Kokkos::View<MeshField::Real **> localCoords("localCoords", 4, 2);
    Kokkos::parallel_for(1, KOKKOS_LAMBDA(int) {
        localCoords(0, 0) = 0.5;
        localCoords(0, 1) = 0.0;
        localCoords(0, 0) = 0.5;
        localCoords(0, 1) = 0.5;
        localCoords(0, 0) = 0.0;
        localCoords(0, 1) = 0.5;
        localCoords(0, 0) = 1.0 / 3.0;
        localCoords(0, 1) = 1.0 / 3.0;
        });
    auto res = evaluateStaticLength(mappedElem, localCoords);
    Kokkos::parallel_for(
        "test_const_vector_eval", 1, KOKKOS_LAMBDA(int) {
        for (int tri = 0; tri < numElems; ++tri) {
        for (int p = 0; p < 4; ++p) {
        Kokkos::printf(
            "tri %d pt %d (%.2f, %.2f) -> val=(% .6f, % .6f) target=(% .6f, % .6f)\n",
            tri, p, localCoords(p, 0), localCoords(p, 1), res(tri * localCoords.extent(0) + p, 0), res(tri * localCoords.extent(0) + p, 1), ux, uy);
        }
        }
        });
  }
  Kokkos::finalize();
  return 0;
}
