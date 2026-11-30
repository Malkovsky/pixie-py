#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <pixie/adapters/tree_display.h>
#include <pixie/io/artifact_file.h>
#include <pixie/io/staged_artifact.h>
#include <sstream>

namespace nb = nanobind;
namespace {
using pixie::adapters::RuntimeTree;
using pixie::tree::OrderedAdjacency;
using Perm = pixie::StaticPermutation;
using Path = std::filesystem::path;
using pixie::adapters::RuntimeInspection;
using pixie::adapters::RuntimeRootIndex;
using pixie::adapters::RuntimeTraversalContext;
using pixie::io::ArtifactFile;
using pixie::io::StagedArtifact;
template <class Tree>
std::string display(const Tree& tree,
                    pixie::adapters::TreeDisplayFormat format,
                    std::optional<size_t> root,
                    size_t max_nodes) {
  std::ostringstream out;
  write_tree_display(out, tree, format, root, max_nodes);
  auto text = out.str();
  if (!text.empty() && text.back() == '\n')
    text.pop_back();
  return text;
}
size_t ordinal(nb::handle value) {
  if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
    throw nb::type_error("node IDs must be integers");
  auto n = PyLong_AsSize_t(value.ptr());
  if (PyErr_Occurred())
    throw nb::python_error();
  return n;
}
auto numbers(nb::handle value) {
  if (!PyList_Check(value.ptr()) && !PyTuple_Check(value.ptr()))
    throw nb::type_error("expected a sequence of node IDs");
  std::vector<size_t> ids;
  for (auto id : nb::borrow<nb::iterable>(value))
    ids.push_back(ordinal(id));
  return ids;
}
OrderedAdjacency topology(nb::dict doc) {
  if (doc.size() != 1)
    throw std::invalid_argument(
        "expected exactly one of children, parents, edges");
  if (doc.contains("parents"))
    return OrderedAdjacency::from_parents(numbers(doc["parents"]));
  if (!doc.contains("children") && !doc.contains("edges"))
    throw std::invalid_argument("unknown tree field");
  bool children = doc.contains("children");
  nb::object data = doc[children ? "children" : "edges"];
  if (!PyList_Check(data.ptr()) && !PyTuple_Check(data.ptr()))
    throw nb::type_error("expected an array");
  OrderedAdjacency::Rows rows;
  std::vector<std::pair<size_t, size_t>> edges;
  for (auto row : nb::borrow<nb::iterable>(data)) {
    auto ids = numbers(row);
    if (children)
      rows.push_back(std::move(ids));
    else {
      if (ids.size() != 2)
        throw std::invalid_argument("edge must contain two IDs");
      edges.emplace_back(ids[0], ids[1]);
    }
  }
  return children ? OrderedAdjacency(std::move(rows))
                  : OrderedAdjacency::from_edges(edges);
}
template <class T>
void bind_navigation(nb::class_<T>& cls) {
  using namespace nb::literals;
  cls.def("__len__", [](T& t) { return t.size(); })
      .def_prop_ro(
          "root", [](T& t) { return t.root(); },
          "Root ID, or None for an empty tree.")
      .def(
          "parent", [](T& t, nb::int_ n) { return t.parent(ordinal(n)); },
          "node"_a, R"doc(Return the parent ID, or None for the root.

Parameters
----------
node : int
    Node in the exposed numbering.

Returns
-------
int or None
    Parent ID, or None for the root.)doc")
      .def(
          "degree", [](T& t, nb::int_ n) { return t.degree(ordinal(n)); },
          "node"_a, R"doc(Return the number of children.

Parameters
----------
node : int
    Node in the exposed numbering.

Returns
-------
int
    Number of children.)doc")
      .def(
          "child",
          [](T& t, nb::int_ n, nb::int_ i) {
            return t.child(ordinal(n), ordinal(i));
          },
          "node"_a, "index"_a,
          R"doc(Return the child ID at zero-based sibling index.

Parameters
----------
node : int
    Node in the exposed numbering.
index : int
    Zero-based child ordinal, less than the degree.

Returns
-------
int
    Child ID.)doc")
      .def(
          "children", [](T& t, nb::int_ n) { return t.children(ordinal(n)); },
          "node"_a, R"doc(Return child IDs in sibling order.

Parameters
----------
node : int
    Node in the exposed numbering.

Returns
-------
list[int]
    Children in sibling order.)doc")
      .def(
          "path",
          [](T& t, nb::int_ a, nb::int_ b) {
            return t.path(ordinal(a), ordinal(b));
          },
          "source"_a, "destination"_a,
          R"doc(Return the inclusive path between two node IDs.

Parameters
----------
source : int
    First node in the exposed numbering.
destination : int
    Last node in the exposed numbering.

Returns
-------
list[int]
    Node IDs along the path, including both endpoints.)doc");
}

}  // namespace
void bind_tree_artifacts(nb::module_& m) {
  using namespace nb::literals;
  nb::class_<Perm>(
      m, "Permutation",
      "Immutable destination-to-source mapping with an inverse lookup.")
      .def(
          "__init__",
          [](Perm* self, nb::object values) {
            auto ids = numbers(values);
            std::vector<uint64_t> forward(ids.begin(), ids.end());
            new (self) Perm(forward);
          },
          "values"_a,
          R"doc(Build a bijection from destination-ordered source IDs.

Parameters
----------
values : list[int] or tuple[int, ...]
    Source IDs in destination order. Each integer in [0, n) must occur once.)doc")
      .def("__len__", &Perm::size)
      .def(
          "__getitem__",
          [](const Perm& p, nb::int_ i) { return p[ordinal(i)]; },
          "destination"_a,
          R"doc(Return the source ID at the destination ordinal.

Parameters
----------
destination : int
    Zero-based destination ID.

Returns
-------
int
    Corresponding source ID.)doc")
      .def(
          "inverse",
          [](const Perm& p, nb::int_ i) { return p.inverse(ordinal(i)); },
          "source"_a, R"doc(Return the destination ordinal of a source ID.

Parameters
----------
source : int
    Zero-based source ID.

Returns
-------
int
    Corresponding destination ID.)doc")
      .def(
          "save",
          [](const Perm& p, const Path& path) {
            StagedArtifact(path, p).commit();
          },
          "path"_a, R"doc(Write the permutation to a Pixie binary artifact.

Parameters
----------
path : path-like
    Destination for the binary permutation.)doc")
      .def_static(
          "load",
          [](const Path& p, const std::string& mode) {
            return ArtifactFile(p, mode).permutation();
          },
          "path"_a, nb::kw_only(), "load_mode"_a = "mmap",
          R"doc(Read and validate a permutation in mmap or ram mode.

Parameters
----------
path : path-like
    Binary permutation artifact.
load_mode : {"mmap", "ram"}, optional
    Input access mode. Defaults to mmap.

Returns
-------
Permutation
    Independently owned forward and inverse maps.)doc");
  auto tree_class = nb::class_<RuntimeTree>(
      m, "Tree",
      "Immutable ordered tree with integer node IDs and a "
      "selectable succinct encoding.");
  nb::class_<RuntimeRootIndex>(
      m, "NavigationIndex",
      "Immutable root index shared by contexts of one artifact tree.")
      .def_prop_ro("allocated_bytes", &RuntimeRootIndex::allocated_bytes,
                   "Storage charged to the index budget.");
  auto part_class = nb::class_<RuntimeInspection>(
      m, "TreePart",
      "Independent inspection result using the source tree's exposed IDs.");
  bind_navigation(part_class);
  part_class
      .def(
          "to_text",
          [](const RuntimeInspection& part, std::optional<size_t> root,
             size_t max_nodes) {
            return display(part, pixie::adapters::TreeDisplayFormat::kText,
                           root, max_nodes);
          },
          nb::kw_only(), "root"_a = nb::none(), "max_nodes"_a = 50,
          R"doc(Draw the represented topology, one level per line.

Parameters
----------
root : int or None, optional
    Start at this represented node in the exposed numbering. Defaults to all roots.
max_nodes : int, optional
    Positive display limit across all roots. Defaults to 50.

Returns
-------
str
    Nodes with incomplete child lists have a trailing asterisk. An ellipsis
    marks represented roots or children omitted by the display limit.)doc")
      .def_prop_ro(
          "source_tree",
          [](const RuntimeInspection& p) { return p.source_tree(); },
          "Complete tree in the same numbering.")
      .def_prop_ro(
          "roots",
          [](const RuntimeInspection& p) {
            std::vector<size_t> roots;
            for (size_t i = 0; i < p.root_count(); ++i)
              roots.push_back(p.node_at(i));
            return roots;
          },
          "All represented root IDs in local order.")
      .def(
          "nodes",
          [](const RuntimeInspection& p) {
            std::vector<size_t> ids;
            for (size_t i = 0; i < p.size(); ++i)
              ids.push_back(p.node_at(i));
            return ids;
          },
          "Return represented node IDs.")
      .def(
          "children_complete",
          [](const RuntimeInspection& p, nb::int_ n) {
            return p.children_complete(ordinal(n));
          },
          "node"_a, R"doc(Check whether the represented child list is complete.

Parameters
----------
node : int
    Node ID in this snapshot.

Returns
-------
bool
    True if all immediate children are represented.)doc");
  auto ctx_class = nb::class_<RuntimeTraversalContext>(
      m, "NavigationContext",
      "Caller-owned navigation cache for a tree with integer node IDs.");
  bind_navigation(ctx_class);
  ctx_class
      .def_prop_ro(
          "allocated_bytes",
          [](const RuntimeTraversalContext& c) { return c.allocated_bytes(); },
          "Retained cache bytes, excluding the separately owned root index.")
      .def(
          "scan",
          [](const RuntimeTraversalContext& c,
             nb::int_ n) -> std::optional<RuntimeInspection> {
            return c.scan(ordinal(n));
          },
          "node"_a, R"doc(Inspect a bounded part without modifying cache state.

Parameters
----------
node : int
    Node in the exposed numbering.

Returns
-------
TreePart or None
    Detached snapshot. A BP or DFUDS microtree probe that misses returns None.)doc")
      .def(
          "fetch",
          [](RuntimeTraversalContext& c, nb::int_ n) {
            return c.fetch(ordinal(n));
          },
          "node"_a, R"doc(Try to retain the part containing the requested node.

Parameters
----------
node : int
    Node in the exposed numbering.

Returns
-------
bool
    True on a cache hit or successful admission. A miss preserves the cache.)doc");
  tree_class
      .def(
          "root_navigation_index",
          [](const RuntimeTree& t, size_t budget) {
            return t.root_navigation_index(budget);
          },
          nb::kw_only(), "budget_bytes"_a = 32768,
          R"doc(Create an immutable index over a root-connected prefix.

Parameters
----------
budget_bytes : int, optional
    Maximum retained entry and edge bytes. Defaults to 32768.

Returns
-------
NavigationIndex
    Shareable index retaining the tree.)doc")
      .def(
          "traversal_context",
          [](const RuntimeTree& t, std::optional<size_t> budget,
             std::shared_ptr<const RuntimeRootIndex> index) {
            return t.traversal_context(pixie::adapters::NavigationUse::kQueries,
                                       budget, std::move(index));
          },
          nb::kw_only(), "cache_bytes"_a = nb::none(),
          "root_index"_a = nb::none(),
          R"doc(Create a navigation context retaining this tree and its numbering.

Parameters
----------
cache_bytes : int or None, optional
    Retained traversal cache budget in bytes. Zero disables retention.
    None selects the encoding default.
root_index : NavigationIndex or None, optional
    Separately budgeted index over this tree.

Returns
-------
NavigationContext
    Independent cache. Create one per concurrent traversal.)doc")
      .def(
          "to_text",
          [](const RuntimeTree& t, std::optional<size_t> root,
             size_t max_nodes) {
            return display(t, pixie::adapters::TreeDisplayFormat::kText, root,
                           max_nodes);
          },
          nb::kw_only(), "root"_a = nb::none(), "max_nodes"_a = 50,
          "Return a top-down text diagram of up to max_nodes nodes below and "
          "including root.")
      .def(
          "to_dot",
          [](const RuntimeTree& t, std::optional<size_t> root,
             size_t max_nodes) {
            return display(t, pixie::adapters::TreeDisplayFormat::kDot, root,
                           max_nodes);
          },
          nb::kw_only(), "root"_a = nb::none(), "max_nodes"_a = 50,
          "Return Graphviz DOT for up to max_nodes nodes below and including "
          "root.")
      .def_static(
          "from_json",
          [](nb::dict doc, const std::string& to,
             const Perm* source_permutation) {
            return RuntimeTree::build(topology(doc), to, source_permutation);
          },
          "document"_a, nb::kw_only(), "to"_a = "bp",
          "source_permutation"_a = nb::none(),
          R"doc(Build from a decoded JSON object and return (tree, destination-to-input permutation).

Parameters
----------
document : dict
    Exactly one of children, parents or edges, using dense zero-based IDs.
to : {"bp", "dfuds", "louds", "fc"}, optional
    Destination encoding. Defaults to bp.
source_permutation : Permutation or None, optional
    Map the input ordinals back to an earlier source.

Returns
-------
tuple[Tree, Permutation]
    Native-numbered tree and mapping from destination to input IDs.)doc")
      .def_static(
          "load",
          [](const Path& p, const std::string& mode,
             std::shared_ptr<Perm> ids) {
            auto t = ArtifactFile(p, mode).tree();
            return t.with_permutation(std::move(ids));
          },
          "path"_a, nb::kw_only(), "load_mode"_a = "mmap",
          "permutation"_a = nb::none(),
          R"doc(Load a binary tree and optionally expose source IDs using a permutation.

Parameters
----------
path : path-like
    Binary tree artifact.
load_mode : {"mmap", "ram"}, optional
    Input access mode. Borrowing trees retain their mapping.
permutation : Permutation or None, optional
    Source numbering to expose for queries.

Returns
-------
Tree
    Validated tree retaining its storage.)doc")
      .def(
          "save",
          [](const RuntimeTree& t, const Path& p) {
            StagedArtifact(p, t).commit();
          },
          "path"_a, R"doc(Write the native encoding and numbering to disk.

Parameters
----------
path : path-like
    Destination tree artifact. Save any permutation separately.)doc")
      .def(
          "convert",
          [](const RuntimeTree& t, const std::string& to) {
            return t.convert(to);
          },
          "to"_a,
          R"doc(Return the converted tree and its destination-to-source permutation.

Parameters
----------
to : {"bp", "dfuds", "louds", "fc"}
    Destination encoding.

Returns
-------
tuple[Tree, Permutation]
    Native-numbered tree and mapping back to this tree’s exposed IDs.)doc")
      .def(
          "with_permutation", &RuntimeTree::with_permutation, "permutation"_a,
          R"doc(Share the tree and expose source numbering through the supplied mapping.

Parameters
----------
permutation : Permutation
    Map from native to source IDs with one entry per node.

Returns
-------
Tree
    Shared storage with source-numbered queries.)doc")
      .def_prop_ro(
          "encoding", [](const RuntimeTree& t) { return t.encoding(); },
          "Native storage encoding.");
  bind_navigation(tree_class);
}
