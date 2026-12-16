#ifndef MESHFIELD_MAPPEDELEMENT_HPP
#define MESHFIELD_MAPPEDELEMENT_HPP

#include <Kokkos_Core.hpp>
#include <MeshField_Defines.hpp>
#include <MeshField_Element.hpp>
#include <MeshField_Fail.hpp>
#include <MeshField_LinearAlgebra.hpp>
#include <type_traits>
#include <utility> // std::declval

/**
 * @file MeshField_MappedElement.hpp
 * @brief Elements whose geometry, dofs, or values need mapping between the
 * reference element and the physical element.
 *
 * A MappedElement composes three things:
 *
 *  - **a geometry element**: a FieldElement over the coordinate field that
 *    supplies the map from the reference element to the physical element.  
 *  - **a DofTransformation**: converts the dofs stored on mesh entities to
 *    coefficients on the reference basis. See:
 *    R.C. Kirby, "A general approach to transforming finite
 *    elements", SMAI J. Comput. Math. 4 (2018) 197-224 , and https://defelement.org/
 *  - **a MapType**: converts values and derivatives on the reference element
 *    to the physical element.  See: https://defelement.org
 */

namespace MeshField {

struct IdentityDofTransformation {
  template <typename FieldElem, typename GeomElem>
  KOKKOS_INLINE_FUNCTION auto coefficients(FieldElem const &field,
                                           GeomElem const &, int ent) const {
    return field.coefficients(ent);
  }
};

//ordering is (0, 0) -> (1, 0), (1, 0) -> (0, 1), (0, 0) -> (0, 1)
//Edge orientation is lower global vertex index to higher global vertex index
struct NedelecTriangleDofTransformation {
  template <typename FieldElem, typename GeomElem>
  KOKKOS_INLINE_FUNCTION auto coefficients(FieldElem const &field,
                                           GeomElem const &geom, int ent) const {
    auto coeffs = field.coefficients(ent);
    const int edges[3][3] = {{0, 1}, {2, 1}, {0, 2}};
    constexpr size_t order = decltype(field.shapeFn)::Order;
    for (int i = 0; i < 3; ++i) {
      int c1 = edges[i][0];
      int c2 = edges[i][1];
      auto v1 = geom.elm2dof(c1, 0, ent, MeshField::Triangle).entity;
      auto v2 = geom.elm2dof(c2, 0, ent, MeshField::Triangle).entity;
      if (v1 > v2) {
        int sign = -1;
        for (int dof = i * order; dof < (i + 1) * order; ++dof) {
          coeffs[dof] = sign * coeffs[dof];
          sign *= -1;
        }
      }
    }
    return coeffs;
  }
};

struct CovariantPiolaMap {
  static constexpr bool needsJacobian = true;
  template <typename ValArray, typename JacobianArray>
  KOKKOS_INLINE_FUNCTION ValArray value(ValArray const &ref, JacobianArray const &J) const {
    constexpr size_t Dim = JacobianArray::size() == 1   ? 1
                           : JacobianArray::size() == 4 ? 2
                                                        : 3;
    static_assert(Dim * Dim == JacobianArray::size());
    auto Jinv = invert<Dim>(J);
    ValArray physVal;

    for (size_t i = 0; i < Dim; ++i) {
      Real sum = 0;
      for (size_t k = 0; k < Dim; ++k) {
        sum += Jinv[i * Dim + k] * ref[k];
      }
      physVal[i] = sum;
    }
    return physVal;
  }
  template <typename CurlArray, typename JacobianArray>
  KOKKOS_INLINE_FUNCTION CurlArray curl(CurlArray const &refCurl, JacobianArray const &J) const {
    constexpr size_t Dim = JacobianArray::size() == 1   ? 1
                           : JacobianArray::size() == 4 ? 2
                                                        : 3;
    static_assert(Dim * Dim == JacobianArray::size());
    auto JDet = 1.0 / determinant<Dim>(J);
    CurlArray c;
    for (size_t i = 0; i < CurlArray::size(); ++i) {
     c[i] = refCurl[i] * JDet;
    }
    return c;
  }
 template <typename GradArray, typename JacobianArray>
KOKKOS_INLINE_FUNCTION GradArray gradient(GradArray const &refGrad,
                                          JacobianArray const &J) const {
  constexpr size_t Dim = JacobianArray::size() == 1   ? 1
                         : JacobianArray::size() == 4 ? 2
                                                      : 3;
  static_assert(Dim * Dim == JacobianArray::size());
  const auto Jinv = invert<Dim>(J);
  GradArray g;
  for (size_t i = 0; i < Dim; ++i) {
    for (size_t j = 0; j < Dim; ++j) {
      Real sum = 0;
      for (size_t k = 0; k < Dim; ++k) {
        for (size_t l = 0; l < Dim; ++l) {
          sum += Jinv[i * Dim + k] * refGrad[k * Dim + l] * Jinv[j * Dim + l];
        }
      }
      g[i * Dim + j] = sum;
    }
  }
  return g;
} 
};

struct IdentityMap {
  static constexpr bool needsJacobian = false;
  template <typename ValArray>
  KOKKOS_INLINE_FUNCTION ValArray value(ValArray const &ref) const {
    return ref;
  }

  /**
   * @brief computes the physical gradient
   *
   * @details
   * With J[i][j] = dx_j/dxi_i the chain rule gives grad_xi = J grad_x, so
   * grad_x = J^{-1} grad_xi 
   */
  template <typename GradArray, typename JacobianArray>
  KOKKOS_INLINE_FUNCTION GradArray gradient(GradArray const &refGrad,
                                            JacobianArray const &J) const {
    // sqrt not constexpr until C++26. Is there a more sane way to do this?
    constexpr size_t Dim = JacobianArray::size() == 1   ? 1
                           : JacobianArray::size() == 4 ? 2
                                                        : 3;
    static_assert(Dim * Dim == JacobianArray::size());
    constexpr auto numComp = GradArray::size() / Dim;
    const auto Jinv = invert<Dim>(J);
    GradArray g;
    for (size_t i = 0; i < Dim; ++i) {
      for (size_t ci = 0; ci < numComp; ++ci) {
        Real sum = 0;
        for (size_t j = 0; j < Dim; ++j)
          sum += Jinv[i * Dim + j] * refGrad[j * numComp + ci];
        g[i * numComp + ci] = sum;
      }
    }
    return g;
  }
};

/**
 * @brief Element type used for non-isoparametric, and other elements that require mapping
 *
 * @details
 * The field element supplies the basis and the stored dofs.  The geometry
 * element supplies the map from the reference element to the physical
 * element.
 *
 * Evaluation:
 * @code
 * const auto c = elm.coefficients(ent);                  // once per element
 * const auto g = elm.geometry(ent);                      // if needed
 * for (pt : points) {
 *   elm.valueFromCoefficients(c, xi);                    // values
 *   elm.gradientFromCoefficients(c, g, xi);              // gradients
 * }
 * @endcode
 *
 * @tparam FieldElem a FieldElement over the field being evaluated
 * @tparam GeomElem a FieldElement over the coordinate field
 * @tparam DofTransformation see IdentityDofTransformation
 * @tparam MapType see IdentityMap
 */
template <typename FieldElem, typename GeomElem,
          typename DofTransformation = IdentityDofTransformation,
          typename MapType = IdentityMap>
struct MappedElement {
  static_assert(FieldElem::MeshEntDim == GeomElem::MeshEntDim,
                "the field and geometry elements must have the same "
                "parametric dimension");
  static_assert(FieldElem::getTopology()[0] == GeomElem::getTopology()[0],
                "the field and geometry elements must have the same topology");

  FieldElem field;
  GeomElem geom;
  DofTransformation dofTransformation;
  MapType mapType;
  const size_t numMeshEnts;

  static constexpr size_t MeshEntDim = FieldElem::MeshEntDim;
  static constexpr size_t NumComponents = FieldElem::NumComponents;
  using ValArray = typename FieldElem::ValArray;
  using Ctrlr = FieldElem::Ctrlr;

  /** @brief the topology of the reference element */
  static constexpr KOKKOS_FUNCTION auto getTopology() {
    return GeomElem::getTopology();
  }

  /** @brief physical curls
   * [nodeIndex * curlDim + curlIndex] */
  using CurlArray = typename FieldElem::LocalCurlArray;
  /** @brief physical gradients 
   *  [direction * NumComponents + component] */
  using GradArray = typename FieldElem::LocalGradArray;
  /** @brief the Jacobian, J[i][j] = dx_j/dxi_i */
  using JacobianArray = typename GeomElem::JacobianArray;

  // if we know the topology/order combo gives a constant jacobian
  // we can take advantage of this. Long-term, we may want to add this
  // as a property to the GeomElement definition
  static constexpr bool IsAffine =
      decltype(GeomElem::shapeFn)::Order == 1 &&
      (GeomElem::getTopology()[0] == Edge ||
       GeomElem::getTopology()[0] == Triangle ||
       GeomElem::getTopology()[0] == Tetrahedron);
  /** @brief the field and geometry use the same shape functions and dof map */
  static constexpr bool IsIsoparametric =
      std::is_same_v<decltype(FieldElem::shapeFn),
                     decltype(GeomElem::shapeFn)> &&
      std::is_same_v<decltype(FieldElem::elm2dof),
                     decltype(GeomElem::elm2dof)>;

  /** @brief the field's coefficients on the reference basis */
  using Coefficients = decltype(std::declval<DofTransformation>().coefficients(
      std::declval<FieldElem>(), std::declval<GeomElem>(), 0));
  using Geometry =
      std::conditional_t<IsAffine, JacobianArray, typename GeomElem::NodeArray>;

  MappedElement(
      FieldElem const &fieldIn, GeomElem const &geomIn,
      DofTransformation const &dofTransformationIn = DofTransformation(),
      MapType const &mapTypeIn = MapType())
      : field(fieldIn), geom(geomIn), dofTransformation(dofTransformationIn),
        mapType(mapTypeIn), numMeshEnts(fieldIn.numMeshEnts) {
    if (geomIn.numMeshEnts != fieldIn.numMeshEnts) {
      fail("the field and geometry elements must have the same number of "
           "mesh entities (%zu != %zu)\n",
           fieldIn.numMeshEnts, geomIn.numMeshEnts);
    }
  }

  KOKKOS_INLINE_FUNCTION Coefficients coefficients(int ent) const {
    return dofTransformation.coefficients(field, geom, ent);
  }

  /**
   * @brief the geometry of one element
   */
  KOKKOS_INLINE_FUNCTION Geometry geometry(int ent) const {
    if constexpr (IsAffine) {
      return geom.jacobianFromNodeValues(geom.getNodeValues(ent),
                                         Kokkos::Array<Real, MeshEntDim>{});
    } else {
      return geom.getNodeValues(ent);
    }
  }

  /** @brief the physical value of the field at a parametric coordinate */
  KOKKOS_INLINE_FUNCTION ValArray valueFromCoefficients(
      Coefficients const &c, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return mapType.value(field.valueFromCoefficients(c, localCoord));
  }
  KOKKOS_INLINE_FUNCTION ValArray valueFromCoefficients(
      Coefficients const &c, Geometry const &g,
      Kokkos::Array<Real, MeshEntDim> localCoord) const {
    const auto J = jacobianFromGeometry(g, localCoord);
    return mapType.value(field.valueFromCoefficients(c, localCoord), J);
  }

  /** @brief the Jacobian of the geometry at a parametric coordinate */
  KOKKOS_INLINE_FUNCTION JacobianArray jacobianFromGeometry(
      Geometry const &g, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    if constexpr (IsAffine) {
      return g;
    } else {
      return geom.jacobianFromNodeValues(g, localCoord);
    }
  }

  /** @brief the physical gradient of the field at a parametric coordinate */
  KOKKOS_INLINE_FUNCTION GradArray
  gradientFromCoefficients(Coefficients const &c, Geometry const &g,
                           Kokkos::Array<Real, MeshEntDim> localCoord) const {
    if constexpr (IsIsoparametric && !IsAffine) {
      // the field and the geometry share the shape function gradients
      const auto grads = field.shapeFn.getLocalGradients(localCoord);
      return mapType.gradient(field.localGradientFromShapeGradients(c, grads),
                              geom.jacobianFromShapeGradients(g, grads));
    } else {
      return mapType.gradient(
          field.localGradientFromCoefficients(c, localCoord),
          jacobianFromGeometry(g, localCoord));
    }
  }

  /** @brief the physical curl of the field at the parametric coordinate */
  KOKKOS_INLINE_FUNCTION CurlArray
  curlFromCoefficients(Coefficients const &c, Geometry const &g,
                       Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return mapType.curl(
        field.localCurlFromCoefficients(c, localCoord),
        jacobianFromGeometry(g, localCoord));                 
  }
  /** @beirf the physical curl of the field at the parametric coordinate */
  KOKKOS_INLINE_FUNCTION CurlArray
  getCurl(int ent, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    return curlFromCoefficients(coefficients(ent), geometry(ent), localCoord);
  }

  /**
   * @brief evaluate the field at a single parametric coordinate
   *
   * Prefer coefficients and valueFromCoefficients when evaluating an element
   * at more than one point.
   */
  KOKKOS_INLINE_FUNCTION ValArray
  getValue(int ent, Kokkos::Array<Real, MeshEntDim> localCoord) const {
    if constexpr (MapType::needsJacobian) {
      return valueFromCoefficients(coefficients(ent), geometry(ent), localCoord); 
    }
    else {
      return valueFromCoefficients(coefficients(ent), localCoord);
    }
  }

  /** @brief Jacobians, from the geometry element */
  Kokkos::View<Real ***> getJacobians(Kokkos::View<Real **> localCoords,
                                      Kokkos::View<LO *> offsets) const {
    return geom.getJacobians(localCoords, offsets);
  }

  /** @brief Jacobians at the same points in every element, from the geometry
   * element */
  Kokkos::View<Real ***>
  getJacobiansStaticLength(Kokkos::View<Real **> localCoords) const {
    return geom.getJacobiansStaticLength(localCoords);
  }

  /** @brief Jacobian determinants, from the geometry element */
  template <typename Matrices>
  Kokkos::View<Real *> getJacobianDeterminants(Matrices const &J) const {
    return geom.getJacobianDeterminants(J);
  }
};

/**
 * @brief
 * evaluates a source function at the dof holder locations of the target's
 * field, in reference space
 */
template <typename FieldElem, typename GeomElem, typename DofTransformation,
          typename MapType, typename Source>
  requires std::is_invocable_v<Source const &, int,
                               Kokkos::Array<Real, FieldElem::MeshEntDim> const &>
void setDofByInterpolation(
    MappedElement<FieldElem, GeomElem, DofTransformation, MapType> &target,
    Source const &source) {
  setDofByInterpolation(target.field, source);
}

/**
 * @brief
 * evaluates a function at the dof holder locations of the target's field, in
 * physical space
 *
 */
template <typename FieldElem, typename GeomElem, typename DofTransformation,
          typename MapType, typename Function>
  requires std::is_invocable_v<Function const &,
                               Kokkos::Array<Real, GeomElem::NumComponents> const &>
void setDofByInterpolation(
    MappedElement<FieldElem, GeomElem, DofTransformation, MapType> &target,
    Function const &f) {
  const auto geom = target.geom;
  setDofByInterpolation(
      target.field,
      KOKKOS_LAMBDA(const int ent,
                    Kokkos::Array<Real, FieldElem::MeshEntDim> const &xi) {
        return f(geom.getValue(ent, xi));
      });
}

} // namespace MeshField

#endif
