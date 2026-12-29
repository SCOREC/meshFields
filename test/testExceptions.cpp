#include "KokkosController.hpp"
#include "MeshField_Fail.hpp"
#include "MeshField_Field.hpp"
#include "MeshField_For.hpp"
#include "MeshField_Reduce.hpp"
#ifdef MESHFIELDS_ENABLE_CABANA
#include "CabanaController.hpp"
#endif
#include <cstdlib>
#include <iostream>

template <class F> void expectException(F call) {
  try {
    call();
  } catch (const MeshField::exception &ex) {
    std::cerr << ex.what();
    return;
  }
  std::cerr << "Expected a MeshField::exception\n";
  std::exit(EXIT_FAILURE);
}

void testHostChecks() {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Mem = Exec::memory_space;
  using Controller = MeshField::KokkosController<Mem, Exec, int *>;
  Controller c({2});
  expectException([&] { c.size(-1, 0); });
  expectException([&] { c.size(1, 0); });
  expectException([&] { c.size(0, -1); });
  expectException([&] { c.size(0, Controller::MAX_RANK); });
  expectException([] {
    MeshField::KokkosController<Mem, Exec, int ******> invalid(
        {1, 1, 1, 1, 1, 1});
  });

  auto field = MeshField::makeField<Controller, 0>(c);
  Kokkos::View<int *> serial("wrong size", 1);
  expectException([&] { field.serialize(serial); });
  expectException([&] { field.deserialize(serial); });

  auto sum = KOKKOS_LAMBDA(int i, int &value) { value += i; };
  int result = 0;
  expectException([&] {
    MeshField::parallel_reduce(Exec(), "mismatch", {0}, {2, 2}, sum, result);
  });
  auto noIndex = KOKKOS_LAMBDA(){};
  expectException([&] {
    MeshField::parallel_for<Controller>({0}, {2}, noIndex, "missing index");
  });
  expectException([] { MeshFieldUtil::to_kokkos_array<1>({0.5}); });

#ifdef MESHFIELDS_ENABLE_CABANA
  using Cab = MeshField::CabanaController<Exec, Mem, int>;
  Cab cab({2});
  expectException([&] { cab.size(0, Cab::MAX_RANK); });
  auto kernel = KOKKOS_LAMBDA(int, int){};
  expectException([&] {
    MeshField::simd_parallel_for<Cab>({0}, {2, 2}, kernel, "short start");
  });
  expectException([&] {
    MeshField::simd_parallel_for<Cab>({0, 0}, {2}, kernel, "short end");
  });
#endif
}

void viaVariadic() {
  try {
    MeshField::fail("%s\n", "variadic");
  } catch (const std::exception &ex) {
    std::cerr << ex.what();
  }
}

void viaString() {
  try {
    std::string msg = "string\n";
    MeshField::fail(msg);
  } catch (const std::exception &ex) {
    std::cerr << ex.what();
  }
}

int main(int argc, char **argv) {
  Kokkos::ScopeGuard scope_guard(argc, argv);
  testHostChecks();
  viaVariadic();
  viaString();
  return 0;
}
