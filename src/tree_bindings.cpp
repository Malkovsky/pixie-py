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

#include <algorithm>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "encoding_input.h"

namespace nb = nanobind;
namespace {
using pixie::adapters::RuntimeInspection;
using pixie::adapters::RuntimeRootIndex;
using pixie::adapters::RuntimeTraversalContext;
using pixie::adapters::RuntimeTree;
using pixie::io::ArtifactFile;
using pixie::io::StagedArtifact;
using pixie::tree::OrderedAdjacency;
using Perm = pixie::StaticPermutation;
using Path = std::filesystem::path;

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

std::optional<size_t> optional_ordinal(nb::object value) {
  if (value.is_none())
    return std::nullopt;
  return ordinal(value);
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

std::pair<std::string, std::vector<size_t>> encode_tree_string(
    const RuntimeTree& t,
    InputEncoding encoding) {
  const size_t n = t.size();
  if (n == 0)
    return {{}, {}};

  std::string raw;
  std::vector<size_t> ids;
  ids.reserve(n);

  if (encoding == InputEncoding::BP) {
    raw.reserve(2 * n);
    std::vector<std::pair<size_t, bool>> stack{{*t.root(), true}};
    while (!stack.empty()) {
      auto [node, entering] = stack.back();
      stack.pop_back();
      if (!entering) {
        raw.push_back(')');
        continue;
      }
      raw.push_back('(');
      ids.push_back(node);
      stack.emplace_back(node, false);
      auto children = t.children(node);
      for (auto it = children.rbegin(); it != children.rend(); ++it)
        stack.emplace_back(*it, true);
    }
  } else if (encoding == InputEncoding::DFUDS) {
    raw.reserve(2 * n - 1);
    std::vector<size_t> stack{*t.root()};
    while (!stack.empty()) {
      size_t node = stack.back();
      stack.pop_back();
      ids.push_back(node);
      auto children = t.children(node);
      raw.append(children.size(), '(');
      raw.push_back(')');
      for (auto it = children.rbegin(); it != children.rend(); ++it)
        stack.push_back(*it);
    }
  } else {
    raw.reserve(2 * n - 1);
    std::vector<size_t> queue{*t.root()};
    queue.reserve(n);
    for (size_t i = 0; i < queue.size(); ++i) {
      size_t node = queue[i];
      ids.push_back(node);
      auto children = t.children(node);
      raw.append(children.size(), '(');
      raw.push_back(')');
      queue.insert(queue.end(), children.begin(), children.end());
    }
  }
  return {std::move(raw), std::move(ids)};
}

std::string render_encoding(nb::object self_obj,
                            const RuntimeTree& t,
                            InputEncoding encoding,
                            size_t start,
                            std::optional<size_t> count,
                            bool verbose,
                            size_t max_nodes) {
  if (verbose) {
    if (max_nodes < 1)
      throw std::invalid_argument("max_nodes must be positive");
    if (t.size() == 0)
      return {};
    auto viz = nb::module_::import_("pixie.visualization");
    if (encoding == InputEncoding::LOUDS) {
      return nb::cast<std::string>(
          viz.attr("_louds_verbose")(self_obj, max_nodes));
    }
    auto [raw, ids] = encode_tree_string(t, encoding);
    return nb::cast<std::string>(viz.attr("_bracket_parentheses")(
        raw, max_nodes, encoding == InputEncoding::DFUDS, ids));
  }

  auto [raw, _] = encode_tree_string(t, encoding);
  if (start >= raw.size())
    return {};
  const size_t len =
      std::min(count.value_or(raw.size() - start), raw.size() - start);
  std::string out = raw.substr(start, len);
  if (encoding == InputEncoding::LOUDS && start == 0 && len != 0)
    out.insert(out.begin(), '(');
  return out;
}

class TreeBuilder {
  struct Record {
    std::optional<size_t> parent;
    std::vector<size_t> children;
  };
  std::optional<size_t> root_id_;
  std::unordered_map<size_t, Record> nodes_;
  size_t next_id_ = 0;

  const Record& checked(size_t node) const {
    auto it = nodes_.find(node);
    if (it == nodes_.end())
      throw nb::index_error("node ID not found in builder");
    return it->second;
  }

 public:
  explicit TreeBuilder(std::optional<size_t> root = 0) {
    if (root) {
      root_id_ = *root;
      nodes_.emplace(*root, Record{std::nullopt, {}});
    }
  }

  size_t add_node(std::optional<size_t> parent = std::nullopt,
                  std::optional<size_t> node_id = std::nullopt) {
    if (!parent) {
      if (root_id_)
        throw std::invalid_argument("builder already has a root");
      size_t id = node_id.value_or(0);
      root_id_ = id;
      nodes_.emplace(id, Record{std::nullopt, {}});
      return id;
    }
    auto pit = nodes_.find(*parent);
    if (pit == nodes_.end())
      throw nb::index_error("parent ID not found in builder");
    size_t id = 0;
    if (node_id) {
      if (nodes_.contains(*node_id))
        throw std::invalid_argument("node ID already exists in builder");
      id = *node_id;
    } else {
      while (nodes_.contains(next_id_))
        ++next_id_;
      id = next_id_++;
    }
    nodes_.emplace(id, Record{*parent, {}});
    nodes_.at(*parent).children.push_back(id);
    return id;
  }

  size_t size() const { return nodes_.size(); }
  std::optional<size_t> root() const { return root_id_; }
  std::optional<size_t> parent(size_t node) const {
    return checked(node).parent;
  }
  size_t degree(size_t node) const { return checked(node).children.size(); }
  size_t child(size_t node, size_t index) const {
    const auto& ch = checked(node).children;
    if (index >= ch.size())
      throw nb::index_error("child index out of range");
    return ch[index];
  }
  std::vector<size_t> children(size_t node) const {
    return checked(node).children;
  }

  std::pair<RuntimeTree, Perm> build(const std::string& to) const {
    if (nodes_.empty())
      return RuntimeTree::build(OrderedAdjacency(OrderedAdjacency::Rows{}), to);
    const size_t n = nodes_.size();
    OrderedAdjacency::Rows rows(n);
    for (const auto& [id, rec] : nodes_) {
      if (id >= n)
        throw std::invalid_argument(
            "node IDs must be dense integers in [0, len(builder)) before "
            "build()");
      rows[id] = rec.children;
    }
    return RuntimeTree::build(OrderedAdjacency(std::move(rows)), to);
  }
};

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
      "Immutable root index shared by contexts of one tree.")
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
      .def(
          "to_bp",
          [](nb::object self, size_t start, std::optional<size_t> count,
             bool verbose, size_t max_nodes) {
            return render_encoding(self, nb::cast<const RuntimeTree&>(self),
                                   InputEncoding::BP, start, count, verbose,
                                   max_nodes);
          },
          "start"_a = 0, "count"_a = nb::none(), nb::kw_only(),
          "verbose"_a = false, "max_nodes"_a = 25,
          R"doc(Return the balanced-parentheses encoding string or bracket diagram.

Parameters
----------
start : int, optional
    Zero-based starting bit offset. Defaults to 0.
count : int or None, optional
    Maximum number of bits to return. None returns through the end.
verbose : bool, optional
    When True, return a box-drawing bracket diagram labeled with exposed node IDs.
max_nodes : int, optional
    Maximum number of nodes annotated when verbose=True. Defaults to 25.

Returns
-------
str
    Balanced-parentheses string or bounded bracket diagram.)doc")
      .def(
          "to_dfuds",
          [](nb::object self, size_t start, std::optional<size_t> count,
             bool verbose, size_t max_nodes) {
            return render_encoding(self, nb::cast<const RuntimeTree&>(self),
                                   InputEncoding::DFUDS, start, count, verbose,
                                   max_nodes);
          },
          "start"_a = 0, "count"_a = nb::none(), nb::kw_only(),
          "verbose"_a = false, "max_nodes"_a = 25,
          R"doc(Return the DFUDS encoding string or bracket diagram.

Parameters
----------
start : int, optional
    Zero-based starting bit offset. Defaults to 0.
count : int or None, optional
    Maximum number of bits to return. None returns through the end.
verbose : bool, optional
    When True, return a box-drawing bracket diagram labeled with exposed node IDs.
max_nodes : int, optional
    Maximum number of nodes annotated when verbose=True. Defaults to 25.

Returns
-------
str
    DFUDS string without a leading sentinel, or bounded bracket diagram.)doc")
      .def(
          "to_louds",
          [](nb::object self, size_t start, std::optional<size_t> count,
             bool verbose, size_t max_nodes) {
            return render_encoding(self, nb::cast<const RuntimeTree&>(self),
                                   InputEncoding::LOUDS, start, count, verbose,
                                   max_nodes);
          },
          "start"_a = 0, "count"_a = nb::none(), nb::kw_only(),
          "verbose"_a = false, "max_nodes"_a = 25,
          R"doc(Return the LOUDS encoding string or indented diagram.

Parameters
----------
start : int, optional
    Zero-based starting bit offset in the stored 2n - 1 bits. Defaults to 0.
count : int or None, optional
    Maximum number of stored bits to return. None returns through the end.
verbose : bool, optional
    When True, return an indented topology diagram labeled with exposed node IDs.
max_nodes : int, optional
    Maximum number of nodes displayed when verbose=True. Defaults to 25.

Returns
-------
str
    LOUDS string (with a display-only leading '(' when start=0 and non-empty),
    or bounded indented diagram.)doc")
      .def_static(
          "from_bp",
          [](const std::string& text) {
            auto adj = parse_encoding_to_adjacency(text, InputEncoding::BP);
            return RuntimeTree::build(adj, "bp").first;
          },
          "text"_a,
          R"doc(Build a BP-encoded tree from balanced parentheses or binary 10.

Parameters
----------
text : str
    Balanced parentheses or binary 10 string (1=open, 0=close). Empty string
    creates an empty tree.

Returns
-------
Tree
    Native BP-encoded tree with preorder node IDs.)doc")
      .def_static(
          "from_dfuds",
          [](const std::string& text) {
            auto adj = parse_encoding_to_adjacency(text, InputEncoding::DFUDS);
            return RuntimeTree::build(adj, "dfuds").first;
          },
          "text"_a,
          R"doc(Build a DFUDS-encoded tree from native preorder unary records.

Parameters
----------
text : str
    DFUDS string (degree ones then zero, in preorder, without a leading
    sentinel) using parentheses or binary 10. Empty string creates an empty tree.

Returns
-------
Tree
    Native DFUDS-encoded tree with preorder node IDs.)doc")
      .def_static(
          "from_louds",
          [](const std::string& text) {
            auto adj = parse_encoding_to_adjacency(text, InputEncoding::LOUDS);
            return RuntimeTree::build(adj, "louds").first;
          },
          "text"_a,
          R"doc(Build a LOUDS-encoded tree from native BFS unary records.

Parameters
----------
text : str
    LOUDS string (degree ones then zero, in BFS order; optional leading
    display opening) using parentheses or binary 10. Empty string creates an
    empty tree.

Returns
-------
Tree
    Native LOUDS-encoded tree with BFS node IDs.)doc")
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
    Native-numbered tree and mapping back to this tree's exposed IDs.)doc")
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

  nb::class_<TreeBuilder>(
      m, "TreeBuilder",
      "Append-only mutable builder for constructing succinct trees with "
      "integer node IDs.")
      .def(
          "__init__",
          [](TreeBuilder* self, nb::object root) {
            new (self) TreeBuilder(optional_ordinal(root));
          },
          "root"_a.none() = nb::int_(0),
          R"doc(Create a builder with an optional initial root node ID.

Parameters
----------
root : int or None, optional
    Initial root node ID, or None to start with an empty builder. Defaults to 0.)doc")
      .def(
          "add_node",
          [](TreeBuilder& b, nb::object parent, nb::object node_id) {
            return b.add_node(optional_ordinal(parent),
                              optional_ordinal(node_id));
          },
          "parent"_a.none() = nb::none(), "node_id"_a.none() = nb::none(),
          R"doc(Append a node as the last child of parent (or as the root if parent is None).

Parameters
----------
parent : int or None, optional
    Existing parent node ID, or None when inserting the root into an empty builder.
node_id : int or None, optional
    Explicit non-negative node ID, or None to assign the next unused ID.

Returns
-------
int
    The inserted node's ID.)doc")
      .def("__len__", &TreeBuilder::size)
      .def_prop_ro("root", &TreeBuilder::root,
                   "Root ID, or None for an empty builder.")
      .def(
          "parent",
          [](const TreeBuilder& b, nb::int_ n) { return b.parent(ordinal(n)); },
          "node"_a, R"doc(Return the parent ID, or None for the root.

Parameters
----------
node : int
    Existing node ID.

Returns
-------
int or None
    Parent ID, or None for the root.)doc")
      .def(
          "degree",
          [](const TreeBuilder& b, nb::int_ n) { return b.degree(ordinal(n)); },
          "node"_a, R"doc(Return the number of children of node.

Parameters
----------
node : int
    Existing node ID.

Returns
-------
int
    Number of children.)doc")
      .def(
          "child",
          [](const TreeBuilder& b, nb::int_ n, nb::int_ i) {
            return b.child(ordinal(n), ordinal(i));
          },
          "node"_a, "index"_a,
          R"doc(Return the child ID at zero-based sibling index.

Parameters
----------
node : int
    Existing node ID.
index : int
    Zero-based child ordinal, less than the degree.

Returns
-------
int
    Child ID.)doc")
      .def(
          "children",
          [](const TreeBuilder& b, nb::int_ n) {
            return b.children(ordinal(n));
          },
          "node"_a, R"doc(Return child IDs in insertion order.

Parameters
----------
node : int
    Existing node ID.

Returns
-------
list[int]
    Children in insertion order.)doc")
      .def(
          "build",
          [](const TreeBuilder& b, const std::string& to) {
            return b.build(to);
          },
          "to"_a = "bp",
          R"doc(Encode the built tree and return (tree, destination-to-builder permutation).

Parameters
----------
to : {"bp", "dfuds", "louds", "fc"}, optional
    Destination encoding. Defaults to bp.

Returns
-------
tuple[Tree, Permutation]
    Native-numbered succinct tree and mapping back to builder node IDs.)doc");
}
