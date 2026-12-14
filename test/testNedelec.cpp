#include "MeshField.hpp"
#include "Omega_h_build.hpp"
#include "Omega_h_file.hpp"
#include "Omega_h_simplex.hpp"
#include <cmath>
#include <iostream>
#include <cmath>

using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;

KOKKOS_INLINE_FUNCTION
MeshField::Real factorial(int n) {
  MeshField::Real result = 1;
  for (int i = 2; i <= n; ++i) {
    result *= i;
  }
  return result;
}

KOKKOS_INLINE_FUNCTION
MeshField::Real BetaFunction(int m, int n) {
  return factorial(m - 1) * factorial(n - 1) / factorial(m + n - 1);
}

const double uxConst = 29;
const double uyConst = 76;

KOKKOS_INLINE_FUNCTION
double ux(double x, double y) {
  return 37 * x + 54 * y + uxConst;
}
KOKKOS_INLINE_FUNCTION
double uy(double x, double y) {
  return  82 * x + 34 * y + uyConst;
}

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
    constexpr int k = 2;

    auto mesh = createMeshBox2D(lib, 10, 10, 1.0);
    MeshField::OmegahMeshField<ExecutionSpace, 2, MeshField::KokkosController>
      omf(mesh);
    auto fieldWithController =
      omf.template CreateNedelecField<MeshField::Real, k>();

    MeshField::NedelecTriangle<k> ned = fieldWithController.field.shape;

    const auto edgeVerts = mesh.ask_down(1, 0).ab2b;
    const auto coords = mesh.coords();
    const int numEdges = mesh.nedges();

    // Analytically set edge DOFs:
    Kokkos::parallel_for(
        "setEdgeDofs", numEdges,
        KOKKOS_LAMBDA(int edge) {
        const int v0 = edgeVerts[edge * 2];
        const int v1 = edgeVerts[edge * 2 + 1];

        // set edge orientation to be lower global vertex index to higher
        const int va = (v0 < v1) ? v0 : v1;
        const int vb = (v0 < v1) ? v1 : v0;

        const MeshField::Real dx = coords[vb * 2] - coords[va * 2];
        const MeshField::Real dy = coords[vb * 2 + 1] - coords[va * 2 + 1];
        const MeshField::Real uDotDx = ux(coords[va * 2], coords[va * 2 + 1]) * dx + uy(coords[va * 2], coords[va * 2 + 1]) * dy;
        const MeshField::Real uDotDxDiff = (ux(coords[vb * 2], coords[vb * 2 + 1]) - ux(coords[va * 2], coords[va * 2 + 1])) * dx + (uy(coords[vb * 2], coords[vb * 2 + 1]) - uy(coords[va * 2], coords[va * 2 + 1])) * dy;
        Kokkos::Array<MeshField::Real, k> tmp;
        for (int r = 0; r < k; ++r) {
          /*fieldWithController.field(edge, r, 0, MeshField::Edge)*/tmp[r] = uDotDx / (r + 1) + uDotDxDiff / (r + 2);
        }
        constexpr auto binomCoeffs = MeshField::createBinom<k>();
        for (int r = 0; r < k; ++r) {
          for (int i = 0; i <= r; ++i) {
            fieldWithController.field(edge, r, 0, MeshField::Edge) += binomCoeffs[r][i] * tmp[i];
          }
        }
        });

    const auto triVerts = mesh.ask_down(2, 0).ab2b;
    const int numElems = mesh.nelems();

    if constexpr (k >= 2) {
      //analytically set triangle dofs;
      Kokkos::parallel_for(
          "setTriDofs", numElems,
          KOKKOS_LAMBDA(int tri) {
          const int v0 = triVerts[tri * 3];
          const int v1 = triVerts[tri * 3 + 1];
          const int v2 = triVerts[tri * 3 + 2];

          const MeshField::Real ax = coords[v1 * 2] - coords[v0 * 2];
          const MeshField::Real ay = coords[v1 * 2 + 1] - coords[v0 * 2 + 1];
          const MeshField::Real bx = coords[v2 * 2] - coords[v0 * 2];
          const MeshField::Real by = coords[v2 * 2 + 1] - coords[v0 * 2 + 1];
          int d = 0;
          for (int deg = 0; deg < k - 1; ++deg) {
          for (int qX = 0; qX <= deg; ++qX) {
          const int qY = deg - qX;
          //applying beta function where B(m, n) = ((m - 1)!(n - 1)!/(m + n - 1)!)
          const MeshField::Real I1 = BetaFunction(qX + 1, qY + 2) / (qY + 1);
          const MeshField::Real I2 = BetaFunction(qX + 2, qY + 2) / (qY + 1);
          const MeshField::Real I3 = BetaFunction(qX + 1, qY + 3) / (qY + 2);
          fieldWithController.field(tri, d++, 0, MeshField::Triangle) = I1 * (ax * ux(coords[v0 * 2], coords[v0 * 2 + 1]) + ay * uy(coords[v0 * 2], coords[v0 * 2 + 1])) + I2 * (ax * (ux(ax, ay) - uxConst) + ay * (uy(ax, ay) - uyConst)) + I3 * (ax * (ux(bx, by) - uxConst) + ay * (uy(bx, by) - uyConst));
          fieldWithController.field(tri, d++, 0, MeshField::Triangle) = I1 * (bx * ux(coords[v0 * 2], coords[v0 * 2 + 1]) + by * uy(coords[v0 * 2], coords[v0 * 2 + 1])) + I2 * (bx * (ux(ax, ay) - uxConst) + by * (uy(ax, ay) - uyConst)) + I3 * (bx * (ux(bx, by) - uxConst) + by * (uy(bx, by) - uyConst));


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
        localCoords(1, 0) = 0.5;
        localCoords(1, 1) = 0.5;
        localCoords(2, 0) = 0.0;
        localCoords(2, 1) = 0.5;
        localCoords(3, 0) = 1.0 / 3.0;
        localCoords(3, 1) = 1.0 / 3.0;
        });
    auto res = evaluateStaticLength(mappedElem, localCoords);
    auto coordinateEval = evaluateStaticLength(coordField, localCoords);
    MeshField::LO numErrors = 0;
    Kokkos::parallel_reduce(
        "testVectorEvaluation", numElems, KOKKOS_LAMBDA(const int &tri, MeshField::LO &lerrors) {
          constexpr double err = 1e-10;
          for (int p = 0; p < 4; ++p) {
          double expectedX = ux(coordinateEval(tri * localCoords.extent(0) + p, 0), coordinateEval(tri * localCoords.extent(0) + p, 1));
          double expectedY = uy(coordinateEval(tri * localCoords.extent(0) + p, 0), coordinateEval(tri * localCoords.extent(0) + p, 1));
          if (Kokkos::fabs(res(tri * localCoords.extent(0) + p, 0) - expectedX) > MeshField::Epsilon || Kokkos::fabs(res(tri * localCoords.extent(0) + p, 1) - expectedY) > MeshField::Epsilon) {
          Kokkos::printf("result for elm %d, pt %d, does not match expected (%f, %f) computed (%f, %f)\n", tri, p, expectedX, expectedY, res(tri * localCoords.extent(0) + p, 0), res(tri * localCoords.extent(0) + p, 1));
            lerrors += 1;
          }
          Kokkos::Array<MeshField::Real, 2> localCoord;
          localCoord[0] = localCoords(p, 0);
          localCoord[1] = localCoords(p, 1);
          auto curl = mappedElem.getCurl(tri, localCoord);
          if (Kokkos::fabs(curl[0] - 28.) > err) {
          Kokkos::printf("curl for elm %d, pt %d, does not match expected %f computed %f\n", tri, p, 28., curl[0]);
            lerrors += 1;
          }
          auto c = mappedElem.coefficients(tri);
          auto g = mappedElem.geometry(tri);
          auto ga = mappedElem.gradientFromCoefficients(c, g, localCoord);
          if (Kokkos::fabs(ga[0] - 37.) > err) {
            Kokkos::printf("jacobian dux/dx for elm %d, pt %d, does not match expected %lf computed %lf\n", tri, p, 37., ga[0]);
            lerrors += 1;
          }
          if (Kokkos::fabs(ga[1] - 82.) > err) {
            Kokkos::printf("jacobian duy/dx for elm %d, pt %d, does not match expected %f computed %f\n", tri, p, 82., ga[1]);
            lerrors += 1;
          }
          if (Kokkos::fabs(ga[2] - 54.) > err) {
            Kokkos::printf("jacobian dux/dy for elm %d, pt %d, does not match expected %f computed %f\n", tri, p, 54., ga[2]);
            lerrors += 1;
          }
          if (Kokkos::fabs(ga[3] - 34.) > err) {
            Kokkos::printf("jacobian duy/dy for elm %d, pt %d, does not match expected %f computed %f\n", tri, p, 34., ga[3]);
            lerrors += 1;
          }
          }
        }, numErrors);
    if (numErrors > 0) {
      MeshField::fail("nedelec triangle test failed");
    }
  }
  Kokkos::finalize();
  return 0;
}
