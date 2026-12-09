#ifndef MESHFIELD_SHAPEFIELD_HPP
#define MESHFIELD_SHAPEFIELD_HPP

#ifdef MESHFIELDS_ENABLE_CABANA
#include "CabanaController.hpp"
#endif
#include "KokkosController.hpp"
#include "MeshField_Field.hpp"
#include "MeshField_Shape.hpp"
#include <type_traits> //decltype
#include <utility> // std::forward

namespace MeshField {

/**
 * @brief
 * On-process mesh metadata
 */
struct MeshInfo {
  int numVtx = 0;     // entDim = 0
  int numEdge = 0;    // entDim = 1
  int numTri = 0;     // entDim = 2
  int numQuad = 0;    // entDim = 2
  int numTet = 0;     // entDim = 3
  int numHex = 0;     // entDim = 3
  int numPrism = 0;   // entDim = 3
  int numPyramid = 0; // entDim = 3
  int dim = 0;

  /** @brief runtime map of number of entities based on topology */
  int numEntities(Mesh_Topology topo) const {
    switch (topo) {
    case Vertex:
      return numVtx;
    case Edge:
      return numEdge;
    case Triangle:
      return numTri;
    case Quad:
      return numQuad;
    case Tetrahedron:
      return numTet;
    case Hexahedron:
      return numHex;
    case Prism:
      return numPrism;
    case Pyramid:
      return numPyramid;
    }
    return 0;
  }
};

/**
 * @brief
 * Return type of CreateLagrangeField/CreateCoordinateField.
 * @details
 * Some Controllers (e.g. CabanaController) hand out slices that only stay
 * valid while the Controller that created them is alive. field is safe to
 * copy into device code (KOKKOS_INLINE_FUNCTION contexts), but ctrlr must
 * only ever be used/copied in host code, and must be kept alive by the
 * caller for as long as field is used.
 */
template <typename Ctrlr, typename Field> struct FieldWithController {
  Ctrlr ctrlr;
  Field field;
};

/**
 * @brief
 * Enable definition of field classes with multiple inheritance.
 * @details
 * The field definition (e.g., linear triangle, quadratic tet, etc.) dictates
 * what combination of interfaces need to be exposed.
 * For example, the functions that provide the coefficients (name?) (e.g.,
 * QuadraticTriangleShape) needs to return the values for each dof holder and
 * associated metadata to define their association with mesh entities, the
 * mesh entity topology, and how many components exist per dof.
 * Likewise, the interface that allows getting and setting field values needs to
 * be customized to accomodate the field interface.
 *
 * To avoid inheritance, virtual functions, and to allow RAII, the 'mixin'
 * technique enables definition of a class that inherites from multiple
 * parent classes.
 *
 * @tparam MeshFieldType MeshField type templated on a Controller (i.e.,
 * KokkosController or CabanaController)
 * @tparam Shape Defines the shape function order and mesh topology (i.e.,
 * QuadraticTriangleShape, QuadraticTetrahedronShape, ...)
 * @tparam Mixins Accessor type that provides paren operator to underlying slice
 * (i.e., LinearAccessor, QuadraticAccessor)
 *
 * @param meshFieldIn see MeshFieldType
 * @param meshInfoIn defines on-process mesh metadata
 * @param mixins object(s) needed to construct the Accessor
 */
//! [ShapeField]
template <size_t numCompIn, typename Shape, typename Controller, typename... Mixins>
struct ShapeField : public Mixins... {
  Shape shape;
  static const size_t numComp = numCompIn;
  const MeshInfo meshInfo;
  constexpr static auto Order = Shape::Order;
  using Ctrlr=Controller;
  // Mixins&&... binds only to rvalues/temporaries (braced-init-list call
  // sites like ShapeField(meshInfo, {vtxField}) are fine; passing a named
  // lvalue requires std::move). mixins is moved-from by std::forward below
  // - do not read mixins again after the initializer list.
  ShapeField(const MeshInfo &meshInfoIn, Mixins &&... mixins)
      : meshInfo(meshInfoIn), Mixins( std::forward<Mixins>(mixins) )... {};
};
//! [ShapeField]


template <typename EdgeAccessor>
struct NedelecFirstAccessor {
  constexpr static const Mesh_Topology topo[1] = {Edge};
  EdgeAccessor edgeField;
  using BaseType = typename EdgeAccessor::BaseType;

  KOKKOS_FUNCTION
  auto &operator()(int entity, int node, int component, Mesh_Topology t) const {
    if (t != Edge) {
      Kokkos::printf("%d is not a support topology\n", t);
      assert(false);
    }
    return edgeField(entity, node, component);
  }
};

template <typename EdgeAccessor, typename TriAccessor>
struct NedelecSecondAccessor {
  constexpr static const Mesh_Topology topo[2] = {Edge, Triangle};
  EdgeAccessor edgeField;
  TriAccessor triField;
  using BaseType = typename EdgeAccessor::BaseType;

  KOKKOS_FUNCTION
  auto &operator()(int entity, int node, int component, Mesh_Topology t) const {
    if (t != Edge && t != Triangle) {
      Kokkos::printf("%d is not a support topology\n", t);
      assert(false);
    }
    return t == Edge ? edgeField(entity, node, component) : triField(entity, node, component);
  }
};

/**
 * @brief
 * Defines a parenthesis operator to provide dof component read/write access
 * for fields on simplex (i.e., tri and tet) and hypercube (i.e., quad and hex)
 * meshes using quadratic shape functions
 * @details
 * The dof holders for fields using quadratic shape functions are associated
 * with mesh edges and mesh vertices.
 * Values associated with each topological mesh order (edge, vtx, etc.) are
 * stored in their own structure (a MeshField slice).
 * As such, the QuadraticAccessor is a composition of a VtxAccessor and
 * EdgeAccessor that respectively define the parenthesis operators for vertices
 * and edges.
 *
 * @tparam VtxAccessor defines parenthesis operator for dofs associated with
 * mesh vertices
 * @tparam EdgeAccessor defines parenthesis operator for dofs associated with
 * mesh edges
 */
//! [QuadraticAccessor]
template <typename VtxAccessor, typename EdgeAccessor>
struct QuadraticAccessor {
  constexpr static const Mesh_Topology topo[2] = {Vertex, Edge};
  VtxAccessor vtxField;
  EdgeAccessor edgeField;
  using BaseType = typename VtxAccessor::BaseType;

  KOKKOS_FUNCTION
  auto &operator()(int entity, int node, int component, Mesh_Topology t) const {
    if (t != Vertex && t != Edge) {
      Kokkos::printf("%d is not a support topology\n", t);
      assert(false);
    }
    return (t == Vertex) ? vtxField(entity, node, component)
                         : edgeField(entity, node, component);
  }
};
//! [QuadraticAccessor]

/**
 * @brief
 * Defines a parenthesis operator to provide dof component read/write access
 * for fields on simplex (i.e., tri and tet) and hypercube (i.e., quad and hex)
 * meshes using linear shape functions
 * @details
 * The dof holders for fields using linear shape functions are associated
 * with mesh vertices.
 * As such, the LinearAccessor has a VtxAccessor that defines the parenthesis
 * operators for vertices.
 *
 * @tparam VtxAccessor defines parenthesis operator for dofs associated with
 * mesh vertices
 */
//! [LinearAccessor]
template <typename VtxAccessor> struct LinearAccessor {
  constexpr static const Mesh_Topology topo[1] = {Vertex};
  VtxAccessor vtxField;
  using BaseType = typename VtxAccessor::BaseType;

  KOKKOS_FUNCTION
  auto &operator()(int entity, int node, int component, Mesh_Topology t) const {
    if (t != Vertex) {
      Kokkos::printf("%d is not a support topology\n", t);
      assert(false);
    }
    return vtxField(entity, node, component);
  }
};
//! [LinearAccessor]

/**
 * @brief
 * Create a field using linear or quadratic Lagrange shape functions
 * @details
 * The key to this function is creation of a ShapeField instance from
 * the MeshField, the fields it provides, and the required accessors to those
 * fields.
 *
 * @todo test with the Cabana Controller
 *
 * @tparam ExecutionSpace a Kokkos ExecutionSpace (i.e., Cuda, Serial, etc.)
 * @tparam DataType the primative datatype for storing field entries; 32b or 64b
 * floats are supported
 * @tparam order the order of the shape functions; linear(1) and quadratic(2)
 * are supported
 * @tparam dim the dimension of the mesh
 *
 * @param meshInfo defines on-process mesh metadata
 * @return a linear or quadratic ShapeField
 */
template <typename ExecutionSpace,
          template <typename...>
          typename Controller = MeshField::KokkosController,
          typename DataType, size_t order, size_t dim, size_t numComp>
auto CreateLagrangeField(const MeshInfo &meshInfo) {
  static_assert((std::is_same_v<Real4, DataType> == true ||
                 std::is_same_v<Real8, DataType> == true),
                "CreateLagrangeField only supports single and double precision "
                "floating point fields\n");
  static_assert(
      (order == 1 || order == 2),
      "CreateLagrangeField only supports linear and quadratic fields\n");
  static_assert((dim == 1 || dim == 2 || dim == 3),
                "CreateLagrangeField only supports 1d, 2d, and 3d meshes\n");
  using MemorySpace = typename ExecutionSpace::memory_space;
  if constexpr (order == 1 && (dim == 1 || dim == 2 || dim == 3)) {
    if (meshInfo.numVtx <= 0) {
      fail("mesh has no vertices\n");
    }
#ifdef MESHFIELDS_ENABLE_CABANA
    using Ctrlr = std::conditional_t<
        std::is_same_v<
            Controller<ExecutionSpace, MemorySpace, DataType>,
            MeshField::CabanaController<ExecutionSpace, MemorySpace, DataType>>,
        Controller<ExecutionSpace, MemorySpace, DataType[1][numComp]>,
        Controller<MemorySpace, ExecutionSpace, DataType ***>>;
    // 1 dof with 1 component per vtx
    auto createController = [](auto numVtx) {
      if constexpr (std::is_same_v<
                        Controller<ExecutionSpace, MemorySpace, DataType>,
                        MeshField::CabanaController<ExecutionSpace, MemorySpace,
                                                    DataType>>) {
        return Ctrlr({numVtx});
      } else {
        return Ctrlr({/*field 0*/ numVtx, 1, numComp});
      }
    };
    Ctrlr kk_ctrl = createController(meshInfo.numVtx);
#else
    using Ctrlr = Controller<MemorySpace, ExecutionSpace, DataType ***>;
    Ctrlr kk_ctrl({/*field 0*/ meshInfo.numVtx, 1, numComp});
#endif
    auto vtxField = MeshField::makeField<Ctrlr, 0>(kk_ctrl);
    using LA = LinearAccessor<decltype(vtxField)>;
    // clang-format off
    using LinearLagrangeShapeField = std::conditional_t<
        dim == 3,
        ShapeField<numComp, LinearTetrahedronShape, Ctrlr, LA>,
        ShapeField<numComp, LinearTriangleShape, Ctrlr, LA>>;
    // clang-format on
    LinearLagrangeShapeField llsf(meshInfo, {vtxField});
    return FieldWithController<Ctrlr, LinearLagrangeShapeField>{kk_ctrl, llsf};
  } else if constexpr (order == 2 && (dim == 2 || dim == 3)) {
    //! [CreateFieldControllerQuadratic]
    if (meshInfo.numVtx <= 0) {
      fail("mesh has no vertices\n");
    }
    if (meshInfo.numEdge <= 0) {
      fail("mesh has no edges\n");
    }
#ifdef MESHFIELDS_ENABLE_CABANA
    using Ctrlr = std::conditional_t<
        std::is_same_v<
            Controller<ExecutionSpace, MemorySpace, DataType>,
            MeshField::CabanaController<ExecutionSpace, MemorySpace, DataType>>,
        Controller<ExecutionSpace, MemorySpace, DataType[1][numComp],
                   DataType[1][numComp]>,
        Controller<MemorySpace, ExecutionSpace, DataType ***, DataType ***>>;
    // 1 dof with 1 comp per vtx/edge
    auto createController = [](auto numVtx, auto numEdge) {
      if constexpr (std::is_same_v<
                        Controller<ExecutionSpace, MemorySpace, DataType>,
                        MeshField::CabanaController<ExecutionSpace, MemorySpace,
                                                    DataType>>) {
        return Ctrlr({numVtx, numEdge});
      } else {
        return Ctrlr({/*field 0*/ numVtx, 1, numComp,
                      /*field 1*/ numEdge, 1, numComp});
      }
    };
    Ctrlr kk_ctrl = createController(meshInfo.numVtx, meshInfo.numEdge);
#else
    using Ctrlr =
        Controller<MemorySpace, ExecutionSpace, DataType ***, DataType ***>;
    Ctrlr kk_ctrl({/*field 0*/ meshInfo.numVtx, 1, numComp,
                   /*field 1*/ meshInfo.numEdge, 1, numComp});
#endif
    auto vtxField = MeshField::makeField<Ctrlr, 0>(kk_ctrl);
    auto edgeField = MeshField::makeField<Ctrlr, 1>(kk_ctrl);
    using QA = QuadraticAccessor<decltype(vtxField), decltype(edgeField)>;
    // clang-format off
    using QuadraticLagrangeShapeField = std::conditional_t<
        dim == 3,
        ShapeField<numComp, QuadraticTetrahedronShape, Ctrlr, QA>,
        ShapeField<numComp, QuadraticTriangleShape, Ctrlr, QA>>;
    // clang-format on
    QuadraticLagrangeShapeField qlsf(meshInfo, {vtxField, edgeField});
    return FieldWithController<Ctrlr, QuadraticLagrangeShapeField>{kk_ctrl,
                                                                    qlsf};
    //! [CreateFieldControllerQuadratic]
  } else {
    fail("CreateLagrangeField does not support the specified "
         "combination of order %d and dimension %d.\n",
         order, dim);
    return FieldWithController<int, std::nullptr_t>{}; // silence compiler warning
  }
};

template <typename ExecutionSpace,
          template <typename...>
          typename Controller = MeshField::KokkosController,
          typename DataType, size_t order, size_t dim>
auto CreateNedelecField(const MeshInfo &meshInfo) {
  using MemorySpace = typename ExecutionSpace::memory_space;
  if constexpr (dim == 2) {
    using NedShape = NedelecTriangle<order>;
    if constexpr (order == 1) {
#ifdef MESHFIELDS_ENABLE_CABANA
      using Ctrlr = std::conditional_t<
        std::is_same_v<
        Controller<ExecutionSpace, MemorySpace, DataType>,
      MeshField::CabanaController<ExecutionSpace, MemorySpace, DataType>>,
      Controller<ExecutionSpace, MemorySpace, DataType[order][1]>,
      Controller<MemorySpace, ExecutionSpace, DataType ***>>;
      // 1 dof with 1 comp per vtx/edge
      auto createController = [](auto numEdge, auto numTri) {
        if constexpr (std::is_same_v<
            Controller<ExecutionSpace, MemorySpace, DataType>,
            MeshField::CabanaController<ExecutionSpace, MemorySpace,
            DataType>>) {
          return Ctrlr({numEdge, numTri});
        } else {
          return Ctrlr({/*field 0*/ numEdge, order, 1});
        }
      };
      Ctrlr kk_ctrl = createController(meshInfo.numEdge, meshInfo.numTri);
#else
      using Ctrlr =
        Controller<MemorySpace, ExecutionSpace, DataType ***>;
      Ctrlr kk_ctrl({/*field 0*/ meshInfo.numEdge, order, 1});
#endif
      auto edgeField = MeshField::makeField<Ctrlr, 0>(kk_ctrl);
      using NA = NedelecFirstAccessor<decltype(edgeField)>;
      using NedelecShapeField = ShapeField<1, NedShape, Ctrlr, NA>;
      NedelecShapeField nsf(meshInfo, {edgeField});
      return FieldWithController<Ctrlr, NedelecShapeField>{kk_ctrl, nsf};
    }
    else {
#ifdef MESHFIELDS_ENABLE_CABANA
      using Ctrlr = std::conditional_t<
        std::is_same_v<
        Controller<ExecutionSpace, MemorySpace, DataType>,
      MeshField::CabanaController<ExecutionSpace, MemorySpace, DataType>>,
      Controller<ExecutionSpace, MemorySpace, DataType[order][1],
      DataType[order * (order - 1)][1]>,
      Controller<MemorySpace, ExecutionSpace, DataType ***, DataType ***>>;
      // 1 dof with 1 comp per vtx/edge
      auto createController = [](auto numEdge, auto numTri) {
        if constexpr (std::is_same_v<
            Controller<ExecutionSpace, MemorySpace, DataType>,
            MeshField::CabanaController<ExecutionSpace, MemorySpace,
            DataType>>) {
          return Ctrlr({numEdge, numTri});
        } else {
          return Ctrlr({/*field 0*/ numEdge, order, 1,
              /*field 1*/ numTri, order * (order - 1), 1});
        }
      };
      Ctrlr kk_ctrl = createController(meshInfo.numEdge, meshInfo.numTri);
#else
      using Ctrlr =
        Controller<MemorySpace, ExecutionSpace, DataType ***, DataType ***>;
      Ctrlr kk_ctrl({/*field 0*/ meshInfo.numEdge, order, 1,
          /*field 1*/ meshInfo.numTri, order * (order - 1), 1});
#endif
      auto edgeField = MeshField::makeField<Ctrlr, 0>(kk_ctrl);
      auto triField = MeshField::makeField<Ctrlr, 1>(kk_ctrl);
      using NA = NedelecSecondAccessor<decltype(edgeField), decltype(triField)>;
      using NedelecShapeField = ShapeField<1, NedShape, Ctrlr, NA>;
      NedelecShapeField nsf(meshInfo, {edgeField, triField});
      return FieldWithController<Ctrlr, NedelecShapeField>{kk_ctrl, nsf};
    }
  }
  else {
    fail("CreateNedelecField does not support the specified dimension");
    return FieldWithController<int, std::nullptr_t>{}; // silence compiler warning
  }
};

/**
 * @brief
 * Create a coordinate field using linear Lagrange shape functions
 * @details
 * The key to this function is creation of a ShapeField instance from
 * the MeshField, a vertex field it provides, and a LinearAccessor to it.
 * The field's primative datatype is hardcoded to use 64b floats.
 * Note, the user must set the field entries with coordinates from the mesh.
 *
 * @todo test with Cabana Controller
 *
 * @tparam ExecutionSpace a Kokkos ExecutionSpace (i.e., Cuda, Serial, etc.)
 *
 * @param meshInfo defines on-process mesh metadata
 * @return a linear ShapeField
 */

template <typename ExecutionSpace,
          template <typename...>
          typename Controller = MeshField::KokkosController,
          size_t dim>
auto CreateCoordinateField(const MeshInfo &meshInfo) {
  // current coordinate fields are assumed to be linear over the elements
  return CreateLagrangeField<ExecutionSpace, Controller, Real, 1, dim, dim>(meshInfo);
}

} // namespace MeshField

#endif
