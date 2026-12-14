#ifndef MESHFIELD_ELEMENT_H
#define MESHFIELD_ELEMENT_H

#include <Kokkos_Core.hpp>
#include <MeshField_Defines.hpp>
#include <MeshField_Fail.hpp>
#include <MeshField_For.hpp>
#include <MeshField_Shape.hpp>
#include <MeshField_Utility.hpp> // getLastValue
#include <iostream>
#include <type_traits> // has_static_size helper

namespace {
Kokkos::View<MeshField::LO *> getOffsets(MeshField::LO numItems,
                                         MeshField::LO numEntriesPerItem) {
  Kokkos::View<MeshField::LO *> offsets("offsets", numItems + 1);
  auto first = Kokkos::subview(offsets, 0);
  Kokkos::deep_copy(first, 0); // write 0 to the first item
  Kokkos::parallel_for(
      numItems, KOKKOS_LAMBDA(const int i) {
        offsets(i + 1) = (i + 1) * numEntriesPerItem;
      });
  return offsets;
}

// chatgpt prompt 2/20/2025:
//  c++ static assert that checks that a type
//  provides a function named size
template <typename T> class has_size_method {
private:
  template <typename U>
  static auto test(int) -> decltype(std::declval<U>().size(), std::true_type());
  template <typename> static std::false_type test(...);

public:
  static constexpr bool value = decltype(test<T>(0))::value;
};

template <typename T> class has_static_rank {
private:
  template <typename U>
  static auto test(int) -> decltype(U::rank(), std::true_type());
  template <typename> static std::false_type test(...);

public:
  static constexpr bool value = decltype(test<T>(0))::value;
};

template <typename T> class has_extent_method {
private:
  template <typename U>
  static auto
  test(int) -> decltype(std::declval<U>().extent(std::declval<std::size_t>()),
                        std::true_type());
  template <typename> static std::false_type test(...);

public:
  static constexpr bool value = decltype(test<T>(0))::value;
};

// FIXME - addTensorProduct(...) likely needs performance improvements
/** \brief tensor product of two vectors */
template <typename VecA, typename VecB, typename Matrix>
KOKKOS_INLINE_FUNCTION auto addTensorProduct(VecA const &a, VecB const &b,
                                             Matrix &A) {
  static_assert(has_size_method<VecA>::value,
                "VecA must have a size() method.");
  static_assert(has_size_method<VecB>::value,
                "VecB must have a size() method.");
  static_assert(has_static_rank<VecA>::value,
                "VecA must have a static rank() method.");
  static_assert(has_static_rank<VecB>::value,
                "VecB must have a static rank() method.");
  static_assert(
      std::is_same_v<typename VecA::value_type, typename VecB::value_type>);
  static_assert(VecA::rank() == 1);
  static_assert(VecB::rank() == 1);
  static_assert(has_extent_method<Matrix>::value,
                "Matrix must have an extent(size_t) method.");
  const auto M = a.size();
  const auto N = b.size();
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      A(i, j) += b[j] * a[i];
    }
  }
}
} // namespace

namespace MeshField {


//

/**
 * @brief Supports mapping between mesh (i.e., Omega_h) ordering and MeshFields
 * ordering
 *
 * Return type used by structs/classes that implement the ElementDofHolderAccessor parenthesis operator.  See @ref adding-shape-functions-omegah "Adding Shape Functions Omega_h Element Topologies" 
 */
struct ElementToDofHolderMap {
  /** Which node is being accessed; non-zero 
   *  for mesh entities associated with multiple nodes
   */
  LO node;

  /** Index into the vector quantity associated with the node; for linear and
   *  quadratic Lagrange shape functions over triangles and tetrahedra this is
   *  passed through as \f$d=0\ldots\mathtt{meshEntDim}-1\f$
   */
  LO component;

  /** On-process index of the Omega_h mesh entity - mapped to from the input
   *  nodeIndex and elementIndex passed to the parenthesis operator
   */
  LO entity;

  /** Topological type of the entity at entityIndex 
   *  (e.g., Vertex, Edge, Triangle)
   */
  Mesh_Topology topo;
};

/**
 * @brief
 * Supports the evaluation of a field, and other per-element
 * operations, given the definition of the element ((the topological type of
 * mesh entity to operate over (i.e., edge, tri, quad, tet,
 * etc.)) and shape functions used by the field.
 * Operations are expected to be executed concurrently across all (or a subset
 * of) elements in the on-process mesh (e.g., within a parallel for loop).
 *
 * @tparam FieldAccessor provides parenthesis operator to access the field (see
 * CreateLagrangeField and CreateCoordinateField)
 * @tparam ShapeType Defines the shape function order and mesh topology (i.e.,
 * QuadraticTriangleShape, QuadraticTetrahedronShape, ...)
 * @tparam ElementDofHolderAccessor provides the mapping from
 * the element indices to the underlying field storage
 *
 * @todo add static asserts for functions provided by the templated types
 *
 * @param in_numMeshEnts number of mesh entities that are associated with the
 * ElementType
 * @param fieldIn see FieldAccessor
 * @param elmIn see ElementType
 */
template <typename FieldAccessor, typename ShapeType,
          typename ElementDofHolderAccessor>
struct FieldElement {
  const size_t numMeshEnts;
  const FieldAccessor field;
  ShapeType shapeFn;
  ElementDofHolderAccessor elm2dof;

  static const size_t MeshEntDim = ShapeType::meshEntDim;
  FieldElement(size_t numMeshEntsIn, const FieldAccessor &fieldIn,
               const ShapeType shapeFnIn,
               const ElementDofHolderAccessor elm2dofIn)
      : numMeshEnts(numMeshEntsIn), field(fieldIn), shapeFn(shapeFnIn),
        elm2dof(elm2dofIn) {}

  using Ctrlr = FieldAccessor::Ctrlr;

  /** @brief the topology of the element's reference element */
  static constexpr KOKKOS_FUNCTION auto getTopology() {
    return ElementDofHolderAccessor::getTopology();
  }

  /* general template for baseType which simply sets type
   */
  template <typename T> struct baseType {
    using type = T;
  };
  /* template specialization to recursively strip type to get base type
   * Example: int[5][6] => int[6] => int
   */
  template <typename T, size_t N> struct baseType<T[N]> {
    using type = typename baseType<T>::type;
  };
  using ValArray =
      Kokkos::Array<typename baseType<typename FieldAccessor::BaseType>::type,
                    ShapeType::numComponentsPerShape == 1 ? FieldAccessor::numComp :ShapeType::numComponentsPerShape>;
  static const size_t NumComponents = FieldAccessor::numComp;

  /** @brief every dof of one element, indexed [node * NumComponents + comp] */
  using DofArray =
      Kokkos::Array<typename baseType<typename FieldAccessor::BaseType>::type,
                    ShapeType::numNodes * NumComponents>;

  /** @brief parametric gradients of every component at one point, indexed
   *  [direction * NumComponents + comp] */
  using LocalGradArray =
      Kokkos::Array<typename baseType<typename FieldAccessor::BaseType>::type,
                    ShapeType::numComponentsPerShape == 1 ? MeshEntDim * NumComponents : MeshEntDim * MeshEntDim>;
  
  /** @brief array of the curl of each shape function */
  using LocalCurlArray = 
      Kokkos::Array<typename baseType<typename FieldAccessor::BaseType>::type,
                    (MeshEntDim == 3 ? 3 : 1)>;

  /**
   * @brief
   * gather element's dofs into an array
   *
   *
   * @param ent the mesh entity index
   * @return the element's dofs, indexed [node * NumComponents + component]
   */
  KOKKOS_INLINE_FUNCTION DofArray gatherDofs(int ent) const {
    assert(ent >= 0);
    assert(static_cast<size_t>(ent) < numMeshEnts);
    DofArray dofs;
    for (auto topo : elm2dof.getTopology()) { // element topology
      for (size_t ni = 0; ni < ShapeType::numNodes; ++ni) {
        for (size_t ci = 0; ci < NumComponents; ++ci) {
          const auto map = elm2dof(ni, ci, ent, topo);
          dofs[ni * NumComponents + ci] =
              field(map.entity, map.node, map.component, map.topo);
        }
      }
    }
    return dofs;
  }

  /**
   * @brief
   * the coefficients of one element on its reference basis
   *
   * @details
   * The coefficients depend only on the element, not on the evaluation point,
   * so compute them once per element and pass them to valueFromCoefficients
   * and localGradientFromCoefficients for each point.  For a FieldElement the
   * stored dofs are the coefficients; elements whose dofs must be transformed
   * to the reference element (e.g., the Bell element) override this.
   *
   * @param ent the mesh entity index
   * @return coefficients, indexed [node * NumComponents + component]
   */
  KOKKOS_INLINE_FUNCTION DofArray coefficients(int ent) const {
    return gatherDofs(ent);
  }

  /**
   * @brief
   * compute dot product between the basis functions and the coefficients
   * I.e., $$\sum_{A=1}^{N} c_A N_A$$
   *
   * @details
   * heavily based on SCOREC/core @ 7cd76473 apf/apfElement.cc
   *
   * @param c coefficients from coefficients(ent)
   * @param localCoord the parametric coordinate
   * @return the field value
   */
  template <typename Coefficients>
  KOKKOS_INLINE_FUNCTION ValArray valueFromCoefficients(
      Coefficients const &c, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    const auto shapeValues = shapeFn.getValues(localCoord);
    ValArray v;
    if constexpr (ShapeType::numComponentsPerShape == 1) {
      for (size_t ci = 0; ci < NumComponents; ++ci)
        v[ci] = 0;
      for (size_t ni = 0; ni < ShapeType::numNodes; ++ni)
        for (size_t ci = 0; ci < NumComponents; ++ci)
          v[ci] += c[ni * NumComponents + ci] * shapeValues[ni];
    }
    else {
      for (size_t ci = 0; ci < ShapeType::numComponentsPerShape; ++ci)
        v[ci] = 0;
      for (size_t ni = 0; ni < ShapeType::numNodes; ++ni)
        for (size_t ci = 0; ci < ShapeType::numComponentsPerShape; ++ci)
          v[ci] += c[ni] * shapeValues[ni * ShapeType::numComponentsPerShape + ci];
    }
    return v;
  }

  /**
   * @brief
   * compute dot product between the basis function gradients and the coefficients
   * I.e., $$\sum_{A=1}^{N} c_A N_{A,x}$$
   *
   * @details
   * The result is the gradient with respect to the parametric coordinates,
   * not the physical coordinates; mapping it to the physical element requires
   * the geometry's Jacobian.
   *
   * @param c coefficients from coefficients(ent)
   * @param localCoord the parametric coordinate
   * @return parametric gradients, indexed [direction * NumComponents + component]
   */
  template <typename Coefficients>
  KOKKOS_INLINE_FUNCTION LocalGradArray localGradientFromCoefficients(
      Coefficients const &c, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return localGradientFromShapeGradients(
        c, shapeFn.getLocalGradients(localCoord));
  }

  /**
   * @brief
   * localGradientFromCoefficients with the shape function gradients already
   * evaluated, so they can be shared with a geometry that uses the same shape
   *
   * @param c coefficients from coefficients(ent)
   * @param shapeGrads shapeFn.getLocalGradients at the parametric coordinate
   * @return parametric gradients, indexed [direction * NumComponents + component]
   */
  template <typename Coefficients, typename ShapeGradients>
  KOKKOS_INLINE_FUNCTION LocalGradArray localGradientFromShapeGradients(
      Coefficients const &c, ShapeGradients const &shapeGrads) const {
    LocalGradArray g;
    for (size_t i = 0; i < LocalGradArray::size(); ++i)
      g[i] = 0;
    for (size_t ni = 0; ni < ShapeType::numNodes; ++ni)
      for (size_t d = 0; d < MeshEntDim; ++d)
        for (size_t ci = 0; ci < (ShapeType::numComponentsPerShape == 1 ? NumComponents : MeshEntDim); ++ci)
          g[ShapeType::numComponentsPerShape == 1 ? d * NumComponents + ci : d * MeshEntDim + ci] +=
              c[ShapeType::numComponentsPerShape == 1 ? ni * NumComponents + ci : ni] * shapeGrads[ShapeType::numComponentsPerShape == 1 ? ni * MeshEntDim + d : ni * MeshEntDim * MeshEntDim + d * MeshEntDim + ci];
    return g;
  }

  /**
   * @brief
   * computes dot product between the basis function curls and the coefficents
   * I.e., $$\sum_{A=1}^{N} c_A N_{A,x}$$
   *
   * @details
   * the result is the curl with respect to the parametric coordinates,
   * not the physical coordinates;  mapping it to the physical element requires
   * the geometry's Jacobian determinant.
   *
   * @param c coefficients from coefficents(ent)
   * @param localCoord the parametric coordinate
   * @return parametric gradients, indexed [nodeIndex * curlDim + curlIndex]
   */
  template <typename Coefficients>
  KOKKOS_INLINE_FUNCTION LocalCurlArray localCurlFromCoefficients(
      Coefficients const &c, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return localCurlFromShapeCurl(c, shapeFn.getLocalCurl(localCoord));
  }

  /**
   * @brief
   * localCurlFromCoefficients with the shape function curls already
   * evaluated, so they can be shared with a geometry that uses the same shape
   *
   * @param c coefficients from coefficients(ent)
   * @param shapeCurls shapeFn.getLocalCurl at the parametric coordinate
   * @return parametric gradients, indexed [nodeIndex * curlDim + curlIndex]
   */
  template <typename Coefficients, typename ShapeCurl>
  KOKKOS_INLINE_FUNCTION LocalCurlArray localCurlFromShapeCurl(
    Coefficients const &c, ShapeCurl const &shapeCurls) const {
    LocalCurlArray curl;
    constexpr size_t CurlDim = MeshEntDim == 3 ? 3 : 1;
    for (size_t i = 0; i < CurlDim; ++i)
      curl[i] = 0;
    for (size_t ni = 0; ni < ShapeType::numNodes; ++ni)
      for (size_t d = 0; d < CurlDim; ++d)
        curl[d] += c[ni] * shapeCurls[ni * CurlDim + d];
    return curl;
  }

  /**
   * @brief
   * evaluate the field in the specified element at the specified
   * parametric/local/area coordinate
   *
   * @details
   * Prefer coefficients and valueFromCoefficients when evaluating an element
   * at more than one point.
   *
   * @param ent the mesh entity index
   * @param localCoord the parametric coordinate
   * @return the result of evaluation
   */
  KOKKOS_INLINE_FUNCTION ValArray
  getValue(int ent, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return valueFromCoefficients(coefficients(ent), localCoord);
  }

  using NodeArray =
      Kokkos::Array<typename baseType<typename FieldAccessor::BaseType>::type,
                    NumComponents * ShapeType::numNodes>;
  KOKKOS_INLINE_FUNCTION NodeArray getNodeValues(int ent) const {
    NodeArray c;
    for (auto topo : elm2dof.getTopology()) { // element topology
      for (size_t ni = 0; ni < ShapeType::numNodes; ++ni) {
        for (size_t d = 0; d < NumComponents; ++d) {
          auto map = elm2dof(ni, d, ent, topo);
          const auto fval =
              field(map.entity, map.node, map.component, map.topo);
          c[ni * NumComponents + d] = fval;
        }
      }
    }
    return c;
  }

  /** @brief the Jacobian at one point, row-major with J[i][j] =
   *  dx_j/dxi_i */
  using JacobianArray = Kokkos::Array<Real, MeshEntDim * MeshEntDim>;

  /**
   * @brief
   * compute the Jacobian at a parametric coordinate from the node coordinates
   *
   * @details
   * The field must be a coordinate field.  
   *
   * heavily based on SCOREC/core @ 7cd76473 apf/apfVectorElement.cc
   *
   * @param x node coordinates from getNodeValues
   * @param localCoord the parametric coordinate
   * @return the Jacobian, row-major with J[i][j] = dx_j/dxi_i
   */
  KOKKOS_INLINE_FUNCTION JacobianArray jacobianFromNodeValues(
      NodeArray const &x, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return jacobianFromShapeGradients(x, shapeFn.getLocalGradients(localCoord));
  }

  /**
   * @brief
   * jacobianFromNodeValues with the shape function gradients already
   * evaluated, so they can be shared with a field that uses the same shape
   *
   * @param x node coordinates from getNodeValues
   * @param grads shapeFn.getLocalGradients at the parametric coordinate
   * @return the Jacobian, row-major with J[i][j] = dx_j/dxi_i
   */
  template <typename ShapeGradients>
  KOKKOS_INLINE_FUNCTION JacobianArray jacobianFromShapeGradients(
      NodeArray const &x, ShapeGradients const &grads) const {
    JacobianArray J;
    for (size_t i = 0; i < MeshEntDim * MeshEntDim; ++i)
      J[i] = 0;
    for (size_t n = 0; n < ShapeType::numNodes; ++n)
      for (size_t i = 0; i < MeshEntDim; ++i)
        for (size_t j = 0; j < MeshEntDim; ++j)
          J[i * MeshEntDim + j] +=
              grads[ShapeType::numComponentsPerShape == 1 ? n * MeshEntDim + i : n * MeshEntDim * MeshEntDim + i * MeshEntDim + j] * x[ShapeType::numComponentsPerShape == 1 ? n * MeshEntDim + j : n];
    return J;
  }

  /**
   * @brief
   * compute the Jacobian of an edge
   *
   * @TODO use the same approach taken for 2d
   *
   * @details
   * heavily based on SCOREC/core @ 7cd76473 apf/apfVectorElement.cc
   *
   * @param ent the mesh entity index
   * @return the result of evaluation
   */
  KOKKOS_INLINE_FUNCTION Real getJacobian1d(int ent) const {
    assert(ent >= 0);
    assert(static_cast<size_t>(ent) < numMeshEnts);
    Vector1 ignored;
    const auto nodalGradients = shapeFn.getLocalGradients(ignored);
    const auto nodeValues = getNodeValues(ent);
    auto g = nodalGradients[0] * nodeValues[0];
    for (size_t i = 1; i < shapeFn.numNodes; ++i) {
      g = g + nodalGradients[i] * nodeValues[i];
    }
    return g;
  }

  /**
   * @details
   * heavily based on SCOREC/core @ 7cd76473 apf/apfVectorElement.cc
   */
  template <typename Matrices>
  Kokkos::View<Real *> getJacobianDeterminants(Matrices const &J) const {
    static_assert(has_static_rank<Matrices>::value,
                  "Matrices must have a static rank() method.");
    static_assert(has_extent_method<Matrices>::value,
                  "Matrices must have an extent(size_t) method.");
    static_assert(Matrices::rank() == 3); // array of rank two matrices
    if (J.extent(1) != J.extent(2)) {
      fail("getJacobianDeterminant only supports square matrices.  "
           "The given matrices have dimension %lu x %lu \n",
           J.extent(1), J.extent(2));
    }
    const auto dimension = J.extent(1);
    if (dimension > 3 || dimension < 1) {
      fail("getJacobianDeterminant: invalid dimension of input matrix.  "
           "The given matrices have dimension %lu x %lu \n",
           J.extent(0), J.extent(1));
    }
    if (dimension == 3) {
      /* det(J) is also the triple product of the
         "tangent vectors" in 3D, the volume of their
         parallelpiped, which is the differential volume
         of the coordinate field */
      Kokkos::View<Real *> determinants("3dJacobianDeterminants", J.extent(0));
      Kokkos::parallel_for(
          J.extent(0), KOKKOS_LAMBDA(const int i) {
            const auto Ji = Kokkos::subview(J, i, Kokkos::ALL(), Kokkos::ALL());
            const auto cofactorSum =
                Ji(0, 0) * (Ji(1, 1) * Ji(2, 2) - Ji(1, 2) * Ji(2, 1)) -
                Ji(0, 1) * (Ji(1, 0) * Ji(2, 2) - Ji(1, 2) * Ji(2, 0)) +
                Ji(0, 2) * (Ji(1, 0) * Ji(2, 1) - Ji(1, 1) * Ji(2, 0));
            determinants(i) = cofactorSum;
          });
      return determinants;
    }
    if (dimension == 2) {
      if (J.extent(1) != 2) {
        fail("getJacobianDeterminant only supports 2x2 matrices in 2d.  "
             "The given matrices have dimension %lu x %lu \n",
             J.extent(1), J.extent(2));
      }
      /* |\frac{\partial x}{\partial s}\times
         \frac{\partial x}{\partial t}|,
         the area spanned by the tangent vectors
         at this point, surface integral. */
      Kokkos::View<Real *> determinants("2dJacobianDeterminants", J.extent(0));
      // compute the cross product of the 2x2 jacobian matrix
      Kokkos::parallel_for(
          J.extent(0), KOKKOS_LAMBDA(const int i) {
            // TODO use nested parallel for?
            auto Ji = Kokkos::subview(J, i, Kokkos::ALL(), Kokkos::ALL());
            const auto cross = Ji(0, 0) * Ji(1, 1) - Ji(1, 0) * Ji(0, 1);
            determinants(i) = cross;
          });
      return determinants;
    }
    if (dimension == 1) {
      fail("getJacobianDeterminant doesn't yet support 1d.  "
           "The given matrices have dimension %lu x %lu \n",
           J.extent(0), J.extent(1));
    }
    // assuming at this point dimension=1
    /* \|\vec{x}_{,\xi}\| the length
       of the tangent vector at this point.
       line integral:
       ds = sqrt(dx^2 + dy^2 + dz^2) */
    return Kokkos::View<Real *>("foo", J.extent(0));
  }

  Kokkos::View<Real ***>
  getJacobiansStaticLength(Kokkos::View<Real **> localCoords) const {
    if (Debug) {
      LO numErrors = 0;
      Kokkos::parallel_reduce(
          "checkCoords", localCoords.extent(0),
          KOKKOS_LAMBDA(const int &ent, LO &lerrors) {
            Real sum = 0;
            LO isError = 0;
            for (size_t i = 0; i < localCoords.extent(1); i++) {
              if (localCoords(ent, i) < 0)
                isError++;
              sum += localCoords(ent, i);
            }
            if (sum > 1.0)
              isError++;
            lerrors += isError;
          },
          numErrors);
      if (numErrors) {
        fail("One or more of the parametric coordinates passed "
             "to evaluate(...) were invalid\n");
      }
    }
    if (MeshEntDim != 1 && MeshEntDim != 2 && MeshEntDim != 3) {
      fail("getJacobians only currently supports 1d, 2d, and 3d meshes.  Input "
           "mesh "
           "has %zu dimensions.\n",
           numMeshEnts);
    }

    if constexpr (MeshEntDim == 1) {
      const auto numPts = localCoords.extent(0);
      Kokkos::View<Real ***> res("result", numPts * numMeshEnts, 1, 1);
      auto jacobianFunc = KOKKOS_CLASS_LAMBDA(const int ent, const int pt) {
        const auto val = getJacobian1d(ent);
        res(pt, 0, 0) = val;
      };
        MeshField::parallel_for<typename FieldAccessor::Ctrlr, true>({0, 0},
            {numMeshEnts, numPts}, jacobianFunc, "1dJacobian");
      return res;
    } else if constexpr (MeshEntDim == 2 || MeshEntDim == 3) {
      const auto numPts = localCoords.extent(0);
      Kokkos::View<Real ***> res("result", numPts * numMeshEnts, MeshEntDim,
                                 MeshEntDim);
      Kokkos::deep_copy(res, 0.0);
      auto jacobianFunc = KOKKOS_CLASS_LAMBDA(const int ent, const int pt) {
        const auto vals = getNodeValues(ent);
        Kokkos::Array<Real, MeshEntDim> xi;
              for (size_t d = 0; d < MeshEntDim; d++)
                xi[d] = localCoords(pt, d);
	auto A = Kokkos::subview(res, ent * numPts + pt, Kokkos::ALL(),
                                 Kokkos::ALL());
        auto localA = jacobianFromNodeValues(vals, xi); 
        for (size_t i = 0; i < MeshEntDim; ++i) {
          for (size_t j = 0; j < MeshEntDim; ++j) {
            A(i, j) = localA[i * MeshEntDim + j];
          }
        }
      };
        MeshField::parallel_for<typename FieldAccessor::Ctrlr, true>({0, 0},
            {numMeshEnts, numPts}, jacobianFunc, "2d3dJacobian");
      return res;
    }
  }

  /**
   * @brief
   * Given an array of parametric coordinates 'localCoords', one per mesh
   * element, compute the jacobian within each element.
   *
   * @todo add static asserts for values and functions provided by the templated
   * types
   * @todo consider making this a member function of FieldElement
   *
   * @param localCoords 2D Kokkos::View containing the local/parametric/area
   * coordinates for each element
   * @param offsets 1D Kokkos::View containing the offsets into localCoords,
   *                size = localCoords.extent(0)+1
   * @return Kokkos::View containing the jacobian for all the mesh elements
   */
  Kokkos::View<Real ***> getJacobians(Kokkos::View<Real **> localCoords,
                                      Kokkos::View<LO *> offsets) const {
    if (Debug) {
      // check input parametric coords are positive and sum to one
      // TODO move this to helper function
      LO numErrors = 0;
      Kokkos::parallel_reduce(
          "checkCoords", numMeshEnts,
          KOKKOS_LAMBDA(const int &ent, LO &lerrors) {
            Real sum = 0;
            LO isError = 0;
            for (size_t i = 0; i < localCoords.extent(1); i++) {
              if (localCoords(ent, i) < 0)
                isError++;
              sum += localCoords(ent, i);
            }
            if (sum > 1.0)
              isError++;
            lerrors += isError;
          },
          numErrors);
      if (numErrors) {
        fail("One or more of the parametric coordinates passed "
             "to evaluate(...) were invalid\n");
      }
    }
    if (localCoords.extent(0) < numMeshEnts) {
      fail("The size of dimension 0 of the local coordinates input array "
           "must be at least %zu.\n",
           numMeshEnts);
    }
    if (localCoords.extent(1) != MeshEntDim) {
      fail("Dimension 1 of the input array of local coordinates "
           "must have size = %zu.\n",
           MeshEntDim);
    }
    if (offsets.size() != numMeshEnts + 1) {
      fail("The input array of offsets must have size = %zu\n",
           numMeshEnts + 1);
    }
    if (MeshEntDim != 1 && MeshEntDim != 2 && MeshEntDim != 3) {
      fail("getJacobians only currently supports 1d, 2d, and 3d meshes.  Input "
           "mesh "
           "has %zu dimensions.\n",
           numMeshEnts);
    }
    if constexpr (MeshEntDim == 1) {
      const auto numPts = MeshFieldUtil::getLastValue(offsets);
      Kokkos::View<Real ***> res("result", numPts, 1, 1);
      Kokkos::parallel_for(
          numMeshEnts, KOKKOS_CLASS_LAMBDA(const int ent) {
            // TODO use nested parallel for?
            for (auto pt = offsets(ent); pt < offsets(ent + 1); pt++) {
              const auto val = getJacobian1d(ent);
              res(pt, 0, 0) = val;
            }
          });
      return res;
    } else if constexpr (MeshEntDim == 2 || MeshEntDim == 3) {
      const auto numPts = MeshFieldUtil::getLastValue(offsets);
      // one matrix per point
      Kokkos::View<Real ***> res("result", numPts, MeshEntDim, MeshEntDim);
      Kokkos::deep_copy(res, 0.0); // initialize all entries to zero
      Kokkos::parallel_for(
          numMeshEnts, KOKKOS_CLASS_LAMBDA(const int ent) {
            const auto vals = getNodeValues(ent);
            assert(vals.size() == MeshEntDim * ShapeType::numNodes);
            for (auto pt = offsets(ent); pt < offsets(ent + 1); pt++) {
              auto A = Kokkos::subview(res, pt, Kokkos::ALL(), Kokkos::ALL());
              Kokkos::Array<Real, MeshEntDim> xi;
              for (size_t d = 0; d < MeshEntDim; d++)
                xi[d] = localCoords(pt, d);
              auto localA = jacobianFromNodeValues(vals, xi);
              for (size_t i = 0; i < MeshEntDim; ++i) {
                for (size_t j = 0; j < MeshEntDim; ++j) {
                  A(i, j) = localA[i * MeshEntDim + j];
                }
              }
            }
          });

      return res;
    }
  }
};

template <typename FieldElement>
Kokkos::View<Real *[FieldElement::ValArray::size()]>
evaluateStaticLength(FieldElement &fes, Kokkos::View<Real **> localCoords) {
  if (Debug) {
    LO numErrors = 0;
    Kokkos::parallel_reduce(
        "checkCoords", localCoords.extent(0),
        KOKKOS_LAMBDA(const int &ent, LO &lerrors) {
          Real sum = 0;
          LO isError = 0;
          for (size_t i = 0; i < localCoords.extent(1); i++) {
            if (localCoords(ent, i) < 0)
              isError++;
            sum += localCoords(ent, i);
          }
          if (sum > 1.0)
            isError++;
          lerrors += isError;
        },
        numErrors);
    if (numErrors) {
      fail("One or more of the parametric coordinates passed "
           "to evaluate(...) were invalid\n");
    }
  }
  constexpr const auto numComponents = FieldElement::ValArray::size();
  const auto numPts = localCoords.extent(0);
  Kokkos::View<Real *[numComponents]> res("result", numPts * fes.numMeshEnts);
  auto evaluateFunc = KOKKOS_LAMBDA(const int ent, const int pt) {
    Kokkos::Array<Real, FieldElement::MeshEntDim> lc;
    for (size_t i = 0; i < localCoords.extent(1); ++i)
      lc[i] = localCoords(pt, i);
    const auto val = fes.getValue(ent, lc);
    for (size_t i = 0; i < numComponents; ++i) {
      res(ent * numPts + pt, i) = val[i];
    }
  };
    MeshField::parallel_for<typename FieldElement::Ctrlr, true>({0, 0}, {fes.numMeshEnts, numPts}, evaluateFunc,
                            "evaluate");
  return res;
}

/**
 * @brief
 * Given an array of parametric coordinates 'localCoords', one per mesh element,
 * evaluate the fields value within each element.
 *
 * @todo add static asserts for values and functions provided by the templated
 * types
 * @todo consider making this a member function of FieldElement
 *
 * @tparam FieldElement see FieldElement struct
 *
 * @param fes see FieldElement
 * @param localCoords 2D Kokkos::View containing the local/parametric/area
 * coordinates for each element
 * @param offsets 1D Kokkos::View containing the offsets into localCoords,
 *                size = localCoords.extent(0)+1
 * @return Kokkos::View of evaluation results for all the mesh elements
 */
template <typename FieldElement>
Kokkos::View<Real *[FieldElement::ValArray::size()]> evaluate(
    FieldElement &fes, Kokkos::View<Real **> localCoords,
    Kokkos::View<LO *> offsets) {
  if (Debug) {
    // check input parametric coords are positive and sum to one
    LO numErrors = 0;
    Kokkos::parallel_reduce(
        "checkCoords", fes.numMeshEnts,
        KOKKOS_LAMBDA(const int &ent, LO &lerrors) {
          Real sum = 0;
          LO isError = 0;
          for (size_t i = 0; i < localCoords.extent(1); i++) {
            if (localCoords(ent, i) < 0)
              isError++;
            sum += localCoords(ent, i);
          }
          if (sum > 1.0)
            isError++;
          lerrors += isError;
        },
        numErrors);
    if (numErrors) {
      fail("One or more of the parametric coordinates passed "
           "to evaluate(...) were invalid\n");
    }
  }

  if (localCoords.extent(1) != fes.MeshEntDim) {
    fail("Dimension 1 of the input array of local coordinates "
         "must have size = %zu.\n",
         fes.MeshEntDim);
  }
  if (offsets.size() != fes.numMeshEnts + 1) {
    fail("The input array of offsets must have size = %zu\n",
         fes.numMeshEnts + 1);
  }
  LO numLocalCoords;
  Kokkos::deep_copy(numLocalCoords,
                    Kokkos::subview(offsets, offsets.size() - 1));
  if (localCoords.extent(0) != static_cast<size_t>(numLocalCoords)) {
    fail("The size of dimension 0 of the local coordinates input array (%zu) "
         "does not match the last entry of the offsets array (%d).\n",
         localCoords.extent(0), numLocalCoords);
  }

  const auto numPts = MeshFieldUtil::getLastValue(offsets);
  Kokkos::View<Real *[FieldElement::ValArray::size()]> res("result", numPts);
  Kokkos::parallel_for(
      fes.numMeshEnts, KOKKOS_LAMBDA(const int ent) {
        Kokkos::Array<Real, FieldElement::MeshEntDim> lc;
        const auto c = fes.coefficients(ent);
        // TODO use nested parallel for?
        for (auto pt = offsets(ent); pt < offsets(ent + 1); pt++) {
          for (size_t i = 0; i < localCoords.extent(1); i++) // better way?
            lc[i] = localCoords(pt, i);
          const auto val = fes.valueFromCoefficients(c, lc);
          for (size_t i = 0; i < FieldElement::ValArray::size(); i++)
            res(pt, i) = val[i];
        }
      });
  return res;
}

/**
 * @brief
 * Given an array of parametric coordinates 'localCoords', one per mesh element,
 * evaluate the fields value within each element.
 *
 * @details
 * see evaluate function accepting offsets
 */
template <typename FieldElement>
Kokkos::View<Real *[FieldElement::ValArray::size()]> evaluate(
    FieldElement &fes, Kokkos::View<Real **> localCoords) {
  const auto numPtsPerElement = 1;
  return evaluate(fes, localCoords, numPtsPerElement);
}

/**
 * @brief
 * Given an array of parametric coordinates 'localCoords',
 * with numPtsPerElement points per mesh element,
 * evaluate the fields value within each element.
 *
 * @param (in) numPtsPerElement
 *
 * @details
 * see evaluate function accepting offsets
 */
template <typename FieldElement>
Kokkos::View<Real *[FieldElement::ValArray::size()]> evaluate(
    FieldElement &fes, Kokkos::View<Real **> localCoords,
    size_t numPtsPerElement) {
  const auto offsets = getOffsets(fes.numMeshEnts, numPtsPerElement);
  return evaluate(fes, localCoords, offsets);
}

/**
 * @brief
 * Given an array of parametric coordinates 'localCoords',
 * with numPtsPerElement points per mesh element,
 * compute the jacobian for each element at the specified point
 *
 * @param (in) numPtsPerElement
 *
 * @return an array of rank2 matrices stored in a Kokkos 3d View.  The dimension
 * are sized (from left to right):
 *  - number of points where the jacobian is evaluated
 *  - number of rows in each rank2 matrix
 *  - number of columns in each rank2 matrix
 */
template <typename FieldElement>
Kokkos::View<Real ***> getJacobians(FieldElement &fes,
                                    Kokkos::View<Real **> localCoords,
                                    size_t numPtsPerElement) {
  const auto offsets = getOffsets(fes.numMeshEnts, numPtsPerElement);
  return fes.getJacobians(localCoords, offsets);
}

/**
 * @brief
 * Given an array of Jacobian matrices
 * compute the determinant for each
 *
 * @param (in) array of Jacobian matrices
 *
 * @return an array of scalars that are the jacobian determinant for each
 * input Jacobian matrix
 */
template <typename FieldElement, typename Matrices>
Kokkos::View<Real *> getJacobianDeterminants(FieldElement &fes, Matrices J) {
  return fes.getJacobianDeterminants(J);
}

/**
 * @brief
 * For each dof holder of a field, the element
 * that owns it; see getDofHolderOwningEntities
 */
struct DofHolderOwningEntities {
  static constexpr size_t NumTopologies = Pyramid + 1;
  Kokkos::Array<LO, NumTopologies + 1> offset;
  Kokkos::View<LO *> owner;

  /** @brief the index of the element that owns the given dof holder */
  KOKKOS_INLINE_FUNCTION LO operator()(Mesh_Topology topo, LO entity) const {
    return owner(offset[topo] + entity);
  }
};

/**
 * @brief
 * the owning entity of a dof that is shared, i.e., vertex or edge nodes
 * is the shared entity with the lowest id
 */
template <typename FieldElement>
DofHolderOwningEntities getDofHolderOwningEntities(FieldElement const &fes) {
  constexpr size_t numNodes = decltype(fes.shapeFn)::numNodes;
  constexpr size_t numTopologies = DofHolderOwningEntities::NumTopologies;
  const auto &meshInfo = fes.field.meshInfo;
  const LO numElements = fes.numMeshEnts;
  DofHolderOwningEntities owners;
  owners.offset[0] = 0;
  for (size_t t = 0; t < numTopologies; ++t)
    owners.offset[t + 1] =
        owners.offset[t] + meshInfo.numEntities(static_cast<Mesh_Topology>(t));
  owners.owner = Kokkos::View<LO *>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "dofHolderOwner"),
      owners.offset[numTopologies]);
  Kokkos::deep_copy(owners.owner, numElements);
  const auto offset = owners.offset;
  const auto owner = owners.owner;
  Kokkos::parallel_for(
      "getDofHolderOwningEntities", numElements, KOKKOS_LAMBDA(const int ent) {
        for (auto topo : fes.elm2dof.getTopology()) {
          for (size_t n = 0; n < numNodes; ++n) {
            const auto map = fes.elm2dof(n, 0, ent, topo);
            Kokkos::atomic_min(&owner(offset[map.topo] + map.entity), ent);
          }
        }
      });
  return owners;
}

/**
 * @brief
 * evaluates a source function at the target field element dof holder locations
 * after this function runs, the target's field values will modified
 *
 * @details
 * Reference space interpolation. To interpolate in physical space see MappedElement overload.
 */
template <typename FieldElement, typename Source>
void setDofByInterpolation(FieldElement &target, Source const &source) {
  constexpr size_t numNodes = decltype(target.shapeFn)::numNodes;
  constexpr size_t meshEntDim = FieldElement::MeshEntDim;
  constexpr size_t numComp = FieldElement::NumComponents;
  // we get a list of owners so that we only perform evaluation once
  // per shared dof
  const auto owners = getDofHolderOwningEntities(target);
  Kokkos::parallel_for(
      "interpolate", target.numMeshEnts, KOKKOS_LAMBDA(const int ent) {
        const auto nodeCoords = target.shapeFn.getNodeParametricCoords();
        for (auto topo : target.elm2dof.getTopology()) {
          for (size_t n = 0; n < numNodes; ++n) {
            const auto holder = target.elm2dof(n, 0, ent, topo);
            if (owners(holder.topo, holder.entity) != ent)
              continue;
            Kokkos::Array<Real, meshEntDim> xi;
            for (size_t d = 0; d < meshEntDim; ++d)
              xi[d] = nodeCoords[n * meshEntDim + d];
            const auto val = source(ent, xi);
            for (size_t c = 0; c < numComp; ++c) {
              const auto map = target.elm2dof(n, c, ent, topo);
              target.field(map.entity, map.node, map.component, map.topo) =
                  val[c];
            }
          }
        }
      });
}

} // namespace MeshField
#endif
