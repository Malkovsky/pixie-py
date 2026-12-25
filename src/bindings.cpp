#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_rmq(nb::module_& m);
void bind_tree_artifacts(nb::module_& m);
void bind_forest(nb::module_& m);

NB_MODULE(PIXIE_MODULE, m) {
  bind_rmq(m);
  bind_tree_artifacts(m);
#ifdef PIXIE_PY_FOREST
  bind_forest(m);
#endif
  m.attr("core_revision") = PIXIE_PY_CORE_REVISION;
}
