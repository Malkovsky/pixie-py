#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <pixie/io/staged_artifact.h>
#include <pixie/tree/louds.h>
#include <pixie/tree/traversal_context.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
#include "encoding_input.h"
#include "native_dispatch.h"
using Owner = std::shared_ptr<const NativeTree>;

// Handles are only produced by checked operations and retain their provenance.
struct Node {
  Owner owner;
  pixie::tree::TreeNode handle;
};

struct Tree {
  Owner owner;

  explicit Tree(Owner backing) : owner(std::move(backing)) {}

  const NativeTree& native() const { return *owner; }
};

struct LoudsTree : Tree {
  using Tree::Tree;
};
struct BPTree : Tree {
  explicit BPTree(Owner owner) : Tree(std::move(owner)) {}
};
struct DFUDSTree : Tree {
  explicit DFUDSTree(Owner owner) : Tree(std::move(owner)) {}
};
nb::object owning_tree(Owner owner) {
  if (owner->data.index() == 1)
    return nb::cast(BPTree(owner));
  if (owner->data.index() == 2)
    return nb::cast(DFUDSTree(owner));
  return nb::cast(LoudsTree(owner));
}
template <class T, class... Bases>
void bind_visualization(nb::class_<T, Bases...>& cls) {
  cls.def(
         "__repr__",
         [](nb::object self) {
           return nb::module_::import_("pixie.visualization")
               .attr("_text_repr")(self);
         },
         R"doc(Return encoding text or a short partial-tree description.

Returns
-------
str
    Plain-text representation, also used when rich display is unavailable.)doc")
      .def(
          "_repr_mimebundle_",
          [](nb::object self, nb::object include, nb::object exclude) {
            return nb::module_::import_("pixie.visualization")
                .attr("_repr_mimebundle")(self, include, exclude);
          },
          nb::arg("include") = nb::none(), nb::arg("exclude") = nb::none(),
          R"doc(Display up to 50 nodes as SVG when Graphviz is available.

Parameters
----------
include : collection of str or None, optional
    MIME types requested by the notebook; None requests all types.
exclude : collection of str or None, optional
    MIME types to omit; None excludes nothing.

Returns
-------
dict
    Plain text and optional SVG. Missing Graphviz or rendering failures fall
    back to text. Use visualize(max_nodes=...) to choose another limit.)doc")
      .def(
          "to_dot",
          [](nb::object self, size_t max_nodes) {
            return nb::module_::import_("pixie.visualization")
                .attr("to_dot")(self, nb::arg("max_nodes") = max_nodes);
          },
          nb::kw_only(), nb::arg("max_nodes") = 50,
          R"doc(Return Graphviz DOT text; no optional dependencies required.

Parameters
----------
max_nodes : int, optional
    Positive display limit, including the root. Default is 50; truncation is labeled.

Returns
-------
str
    Graphviz DOT text; incomplete nodes are dashed and truncation is labeled.)doc")
      .def(
          "visualize",
          [](nb::object self, size_t max_nodes) {
            return nb::module_::import_("pixie.visualization")
                .attr("visualize")(self, nb::arg("max_nodes") = max_nodes);
          },
          nb::kw_only(), nb::arg("max_nodes") = 50,
          R"doc(Return a graphviz.Source for notebook display; requires graphviz.

Parameters
----------
max_nodes : int, optional
    Positive display limit, including the root. Default is 50; truncation is labeled.

Returns
-------
graphviz.Source
    Displayable source; no viewer is opened and no file is written.
    Rendering requires the Graphviz system executable.

Raises
------
ImportError
    The optional graphviz Python package is not installed.)doc");
}
#include "pointer_bindings.h"

struct TreeView {
  // Declaration order ensures the borrowed tree dies before its backing owner.
  Owner owner;
  NativeTree::TreeView tree;

  explicit TreeView(Owner backing) : owner(std::move(backing)), tree(*owner) {}
  const NativeTree::TreeView& native() const { return tree; }
};

struct RootIndex {
  Owner owner;
  std::shared_ptr<const NativeIndex> index;
  RootIndex(Owner backing, std::shared_ptr<const NativeIndex> value)
      : owner(std::move(backing)), index(std::move(value)) {}
  RootIndex(const Tree& tree, size_t budget)
      : owner(tree.owner),
        index(std::make_shared<NativeIndex>(*owner, budget)) {}
  const auto& native() const { return *index; }
};

struct Decoded {
  Owner owner;
  std::shared_ptr<const NativeDecoded> result;
  const auto& native() const { return *result; }
};

struct Context {
  Owner owner;
  std::shared_ptr<const NativeIndex> index;
  NativeContext context;
  Context(const Tree& tree, size_t budget, const RootIndex* root_index)
      : owner(tree.owner),
        index(root_index ? root_index->index : nullptr),
        context(*owner, budget, index.get()) {}
};

struct NodeView {
  Owner owner;
  NativeTree::NodeView view;
  NodeView(Owner backing, pixie::tree::TreeNode node)
      : owner(std::move(backing)), view(owner->navigate(node)) {}
};

template <class T>
pixie::tree::TreeNode checked(const T& tree, const Node& node) {
  if (tree.owner != node.owner)
    throw std::invalid_argument("node belongs to another tree");
  return node.handle;
}

template <class T>
void bind_incomplete(nb::class_<T>& cls) {
  bind_visualization(cls);
  cls.def(
         "tree_base", [](const T& t) { return owning_tree(t.owner); },
         R"doc(Return the complete source tree, retaining its storage.

Returns
-------
LoudsTree, BPTree or DFUDSTree
    Complete tree sharing the original backing storage.)doc")
      .def(
          "contains",
          [](const T& t, const Node& n) {
            return t.native().contains(checked(t, n));
          },
          nb::arg("node"),
          R"doc(Whether this handle is represented; handles from another tree are rejected.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
bool
    True if the handle is represented; False if it belongs to the tree but is absent.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "children_complete",
          [](const T& t, const Node& n) {
            return t.native().children_complete(checked(t, n));
          },
          nb::arg("node"),
          R"doc(Whether all immediate children are represented; missing nodes raise IndexError.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
bool
    Whether all immediate children are represented, including zero children for a leaf.

Raises
------
ValueError
    The handle belongs to another tree.
IndexError
    The node is absent from this represented topology.)doc")
      .def(
          "represented_children",
          [](const T& t, const Node& n) {
            std::vector<Node> nodes;
            for (auto child : t.native().represented_children(checked(t, n)))
              nodes.push_back({t.owner, child});
            return nodes;
          },
          nb::arg("node"),
          R"doc(Return represented children in order, without decoding missing data.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
list of Node
    Represented children in tree order; missing children are not decoded.

Raises
------
ValueError
    The handle belongs to another tree.
IndexError
    The node is absent from this represented topology.)doc")
      .def(
          "represented_parent",
          [](const T& t, const Node& n) -> std::optional<Node> {
            auto parent = t.native().represented_parent(checked(t, n));
            return parent ? std::optional(Node{t.owner, *parent})
                          : std::nullopt;
          },
          nb::arg("node"),
          R"doc(Return the represented parent, or None if absent; the root is its own parent.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
Node or None
    Represented parent, or None if absent; the complete root is its own parent.

Raises
------
ValueError
    The handle belongs to another tree.
IndexError
    The node is absent from this represented topology.)doc");
}

template <class T>
void bind_navigation(nb::class_<T>& cls) {
  bind_incomplete(cls);
  cls.def(
      "__str__",
      [](const T& t) {
        return t.native().parentheses(0, std::numeric_limits<size_t>::max());
      },
      R"doc(Return the complete stored encoding as parentheses.

Returns
-------
str
    Native encoding with 1 as "(" and 0 as ")", equivalent to parentheses().)doc");
  cls.def(
         "parentheses",
         [](nb::object self, size_t start, size_t count, bool verbose,
            size_t max_nodes) -> nb::object {
           if (!verbose)
             return nb::cast(
                 nb::cast<const T&>(self).native().parentheses(start, count));
           return nb::module_::import_("pixie.visualization")
               .attr("_verbose_parentheses")(self, max_nodes);
         },
         nb::arg("start") = 0,
         nb::arg("count") = std::numeric_limits<size_t>::max(), nb::kw_only(),
         nb::arg("verbose") = false, nb::arg("max_nodes") = 25,
         R"doc(Return native encoding text or a labeled topology diagram.

Parameters
----------
start : int, optional
    Nonnegative stored-bit offset for non-verbose output. Default is 0.
count : int, optional
    Maximum stored bits to display; defaults to all remaining bits. The LOUDS
    display prefix is extra and does not count toward this limit.
verbose : bool, optional
    Return only the text diagram. Default is False. BP and DFUDS show subtree
    brackets with IDs under opening parentheses (BP) or node-record closing
    parentheses (DFUDS). LOUDS shows an indented tree. The diagram starts at
    the root, independently of the encoding slice.
max_nodes : int, optional
    Positive diagram node limit when verbose is True. Default is 25.
    BP/DFUDS annotate the first max_nodes preorder nodes and collapse omitted
    encoding regions to "...". LOUDS marks omitted children with "...".

Returns
-------
str
    Native BP, LOUDS or DFUDS bits with 1 as "(" and 0 as ")".
    Allocation padding is excluded. LOUDS and DFUDS contain 2*n-1 bits;
    BP contains 2*n bits. Nonempty LOUDS slices starting at bit zero add a
    display-only "(" prefix, so its full display is balanced. Stored positions
    exclude this prefix. DFUDS has no added prefix.
    Verbose output returns only the diagram, without a separate encoding line.

Notes
-----
Use to_bp().parentheses() for canonical BP topology text. String constructors
parse their own native encoding, so type(tree)(str(tree)) preserves topology.
Use from_bp() to construct any encoding from BP topology text.)doc")
      .def(
          "navigate",
          [](const T& t, const Node& n) {
            return NodeView(t.owner, checked(t, n));
          },
          nb::arg("node"),
          R"doc(Return a retained node view with lazy navigation properties.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
NodeView
    Retained view with lazily computed navigation information.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "__len__", [](const T& t) { return t.native().size(); },
          R"doc(Return the number of represented nodes.

Returns
-------
int
    Number of nodes represented by this object.)doc")
      .def_prop_ro(
          "root", [](const T& t) { return Node{t.owner, t.native().root()}; },
          R"doc(Return the root handle (node ID zero).

Returns
-------
Node
    Root handle retaining its backing tree.)doc")
      .def(
          "degree",
          [](const T& t, const Node& n) {
            return t.native().degree(checked(t, n));
          },
          nb::arg("node"), R"doc(Number of immediate children.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
int
    Number of immediate children.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "is_leaf",
          [](const T& t, const Node& n) {
            return t.native().is_leaf(checked(t, n));
          },
          nb::arg("node"), R"doc(Whether this node has no children.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
bool
    True if the node has no children.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "is_root",
          [](const T& t, const Node& n) {
            return t.native().is_root(checked(t, n));
          },
          nb::arg("node"), R"doc(Whether this node is the root.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
bool
    True if the node is the root.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "parent",
          [](const T& t, const Node& n) {
            return Node{t.owner, t.native().parent(checked(t, n))};
          },
          nb::arg("node"), R"doc(Parent handle; the root is its own parent.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
Node
    Parent handle; the root is its own parent.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "child",
          [](const T& t, const Node& n, std::int64_t i) {
            auto handle = checked(t, n);
            if (i < 0 ||
                static_cast<std::uint64_t>(i) >= t.native().degree(handle))
              throw nb::index_error("child index out of range");
            return Node{t.owner,
                        t.native().child(handle, static_cast<std::size_t>(i))};
          },
          nb::arg("node"), nb::arg("index"),
          R"doc(Return the child at a zero-based index; invalid indices raise IndexError.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.
index : int
    Zero-based position among the node's ordered children.

Returns
-------
Node
    Selected child, retaining its backing tree.

Raises
------
ValueError
    The handle belongs to another tree.
IndexError
    The child index is out of range.)doc")
      .def(
          "children",
          [](const T& t, const Node& n) {
            std::vector<Node> result;
            t.native().for_each_child(checked(t, n), [&](auto child) {
              result.push_back(Node{t.owner, child});
            });
            return result;
          },
          nb::arg("node"), R"doc(Return immediate children in their tree order.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
list of Node
    Ordered child handles; the list is a snapshot.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "next_sibling",
          [](const T& t, const Node& n) -> std::optional<Node> {
            auto handle = checked(t, n);
            if (t.native().is_root(handle) || t.native().is_last_child(handle))
              return std::nullopt;
            return Node{t.owner, t.native().next_sibling(handle)};
          },
          nb::arg("node"),
          R"doc(Return the next sibling, or None for the last sibling or root.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.

Returns
-------
Node or None
    Next sibling, or None for the root or last sibling.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "view", [](const T& t) { return TreeView(t.owner); },
          R"doc(Create a read-only view retaining this tree; rebuilds navigation metadata.

Returns
-------
TreeView
    Complete read-only view retaining the original tree.)doc")
      .def(
          "to_louds",
          [](const T& t) {
            return LoudsTree(std::make_shared<NativeTree>(
                t.owner->template convert<LOUDS>()));
          },
          R"doc(Copy topology into a LOUDS tree with BFS node IDs.

Returns
-------
LoudsTree
    Independent immutable copy with BFS node IDs.)doc")
      .def(
          "to_bp",
          [](const T& t) {
            return BPTree(
                std::make_shared<NativeTree>(t.owner->template convert<BP>()));
          },
          R"doc(Copy topology into a BP tree with preorder node IDs.

Returns
-------
BPTree
    Independent immutable copy with preorder node IDs.)doc")
      .def(
          "to_dfuds",
          [](const T& t) {
            return DFUDSTree(std::make_shared<NativeTree>(
                t.owner->template convert<DFUDS>()));
          },
          R"doc(Copy topology into a DFUDS tree with preorder node IDs.

Returns
-------
DFUDSTree
    Independent immutable copy with preorder node IDs.)doc");
}

#include "pointer_registration.h"

template <class Wrapper, class Native>
void bind_construction(nb::class_<Wrapper, Tree>& cls) {
  cls.def(
         "__init__",
         [](Wrapper* self, const std::string& source) {
           constexpr auto encoding =
               std::is_same_v<Native, BP>      ? InputEncoding::BP
               : std::is_same_v<Native, DFUDS> ? InputEncoding::DFUDS
                                               : InputEncoding::LOUDS;
           auto parsed = parse_native_encoding(source, encoding);
           new (self) Wrapper(std::make_shared<NativeTree>(
               Native(parsed.words, parsed.nodes)));
         },
         nb::arg("source"),
         R"doc(Build directly from the destination tree's native encoding.

Parameters
----------
source : str
    One nonempty tree, using () or binary 10 (1=open, 0=close).
    BP uses balanced parentheses. DFUDS uses degree ones then zero in preorder,
    without a sentinel. LOUDS uses those records in BFS order and accepts both
    raw bits and the extra leading opening from str(tree).
    Whitespace and mixed alphabets are rejected. Use from_bp() for BP topology.

Raises
------
ValueError
    Invalid native encoding; the message includes a format hint and example.)doc")
      .def(
          "__init__",
          [](Wrapper* self, const Tree& source) {
            new (self) Wrapper(std::make_shared<NativeTree>(
                source.owner->template convert<Native>()));
          },
          nb::arg("source"),
          R"doc(Copy a complete tree into independent storage; destination IDs may differ.

Parameters
----------
source : LoudsTree, BPTree or DFUDSTree
    Complete source tree to copy; node IDs follow the destination encoding.)doc")
      .def(
          "__init__",
          [](Wrapper* self, const TreeView& source) {
            new (self) Wrapper(std::make_shared<NativeTree>(
                source.owner->template convert<Native>()));
          },
          nb::arg("source"),
          R"doc(Copy a complete tree view into independent storage.

Parameters
----------
source : TreeView
    Complete source view to copy; the new tree owns independent storage.)doc")
      .def(
          "__init__",
          [](Wrapper* self, const PointerTree& source) {
            new (self)
                Wrapper(std::make_shared<NativeTree>(Native(*source.owner)));
          },
          nb::arg("source"),
          R"doc(Take an immutable snapshot of a mutable pointer tree.

Parameters
----------
source : PointerTree
    Mutable source to snapshot; later edits do not affect the copy.)doc");
}

void bind_rmq(nb::module_& m);
void bind_tree_artifacts(nb::module_& m);

NB_MODULE(PIXIE_MODULE, m) {
  bind_rmq(m);
  bind_tree_artifacts(m);
  m.attr("core_revision") = PIXIE_PY_CORE_REVISION;
  bind_pointer(m);
  nb::class_<Node>(
      m, "Node",
      "Opaque node handle that retains its tree; IDs are local to that tree.")
      .def_prop_ro(
          "id", [](const Node& n) { return n.handle.number; },
          R"doc(Node number within the source tree; conversion may renumber nodes.

Returns
-------
int
    Node ID within its source tree; IDs may change on conversion.)doc")
      .def(
          "__eq__",
          [](const Node& a, const Node& b) {
            return a.owner == b.owner && a.handle.number == b.handle.number;
          },
          nb::is_operator(), nb::arg("other"),
          R"doc(Compare both source-tree identity and node identity.

Parameters
----------
other : Node
    Handle to compare with this handle.

Returns
-------
bool
    Whether both handles identify the same node in the same tree.)doc");
  nb::class_<Tree> base(
      m, "_Tree", "Immutable owning succinct tree with checked navigation.");
  base.def(
      "save",
      [](const Tree& t, const std::filesystem::path& path) {
        t.native().visit([&](const auto& tree) {
          pixie::io::StagedArtifact(path, tree).commit();
        });
      },
      nb::arg("path"),
      R"doc(Write this tree with its native encoding and node numbers.

Parameters
----------
path : path-like
    Destination Pixie tree artifact.)doc");
  bind_navigation(base);
  nb::class_<LoudsTree, Tree> tree(
      m, "LoudsTree",
      R"doc(Immutable LOUDS tree with breadth-first node IDs.

Parameters
----------
source : str or complete tree/view
    Native LOUDS text or topology to copy. Text uses () or binary 10:
    degree ones then zero in BFS order, e.g. '11000' for a root with two leaves.
    The display prefix is optional ('111000' is equivalent). Use from_bp()
    for BP input; lists are not accepted.)doc");
  bind_construction<LoudsTree, LOUDS>(tree);
  tree.def_static(
      "from_bp",
      [](const std::string& text) {
        return PointerTree::from_bp(text).to_louds();
      },
      nb::arg("text"),
      R"doc(Parse exactly one balanced tree from parentheses or binary BP (1=open, 0=close).

Parameters
----------
text : str
    One nonempty balanced tree using parentheses or binary BP (1=open,
    0=close). Whitespace, mixed alphabets and forests are rejected.

Returns
-------
LoudsTree
    Independent tree containing the parsed topology.

Raises
------
ValueError
    The input is not one valid balanced tree.)doc");

  nb::class_<BPTree, Tree> bp(
      m, "BPTree",
      R"doc(Immutable balanced-parentheses tree with preorder node IDs.

Parameters
----------
source : str or complete tree/view
    BP text or topology to copy into independent storage.
    Text uses () or binary 10 (1=open); lists are not accepted.)doc");
  bind_construction<BPTree, BP>(bp);
  bp.def_static(
      "from_bp",
      [](const std::string& text) {
        auto source = PointerTree::from_bp(text);
        return BPTree(std::make_shared<NativeTree>(BP(*source.owner)));
      },
      nb::arg("text"),
      R"doc(Parse one tree from parentheses or binary BP (1=open, 0=close).

Parameters
----------
text : str
    One nonempty balanced tree using parentheses or binary BP (1=open,
    0=close). Whitespace, mixed alphabets and forests are rejected.

Returns
-------
BPTree
    Independent tree containing the parsed topology.

Raises
------
ValueError
    The input is not one valid balanced tree.)doc");
  nb::class_<DFUDSTree, Tree> dfuds(
      m, "DFUDSTree", R"doc(Immutable DFUDS tree with preorder node IDs.

Parameters
----------
source : str or complete tree/view
    Native DFUDS text or topology to copy. Text uses () or binary 10:
    degree ones then zero in preorder, without a leading sentinel.
    Example: '11000' for a root with two leaves. Use from_bp() for BP input.)doc");
  bind_construction<DFUDSTree, DFUDS>(dfuds);
  dfuds.def_static(
      "from_bp",
      [](const std::string& text) {
        auto source = PointerTree::from_bp(text);
        return DFUDSTree(std::make_shared<NativeTree>(DFUDS(*source.owner)));
      },
      nb::arg("text"),
      R"doc(Parse BP topology and store it as DFUDS; binary input is BP, not DFUDS.

Parameters
----------
text : str
    One nonempty balanced tree using parentheses or binary BP (1=open,
    0=close). Whitespace, mixed alphabets and forests are rejected.

Returns
-------
DFUDSTree
    Independent tree containing the parsed topology.

Raises
------
ValueError
    The input is not one valid balanced tree.)doc");
  nb::class_<TreeView> view(
      m, "TreeView",
      "Read-only complete-tree view that retains its source tree.");
  bind_navigation(view);
  nb::class_<RootIndex> index(
      m, "RootNavigationIndex",
      R"doc(Build an immutable index over the top of a succinct tree.

Parameters
----------
tree : LoudsTree, BPTree or DFUDSTree
    Complete source tree retained by the index.
budget_bytes : int, optional
    Nonnegative index storage budget; defaults to 32768 bytes.)doc");
  index
      .def(nb::init<const Tree&, size_t>(), nb::arg("tree"),
           nb::arg("budget_bytes") = 32768,
           R"doc(Build an immutable root index and retain its source tree.

Parameters
----------
tree : LoudsTree, BPTree or DFUDSTree
    Immutable source tree retained for this object's lifetime.
budget_bytes : int, optional
    Nonnegative index storage budget in bytes. Default is 32768;
    a small budget may represent only part of the tree.)doc")
      .def_prop_ro(
          "memory_usage_bytes",
          [](const RootIndex& i) { return i.native().memory_usage_bytes(); },
          R"doc(Accounted storage bytes, excluding the backing complete tree.

Returns
-------
int
    Accounted storage bytes, excluding the backing complete tree.)doc");
  index.def_prop_ro(
      "root",
      [](const RootIndex& i) -> std::optional<Node> {
        auto root = i.owner->root();
        return i.index->contains(root) ? std::optional(Node{i.owner, root})
                                       : std::nullopt;
      },
      R"doc(Root handle, or None when a partial result has no root.

Returns
-------
Node or None
    Root handle, or None if it is not represented.)doc");
  bind_incomplete(index);

  nb::class_<Decoded> decoded(
      m, "DecodedTree",
      "Retained partial topology produced by a bounded scan.");
  bind_incomplete(decoded);
  decoded
      .def(
          "__len__", [](const Decoded& d) { return d.native().size(); },
          R"doc(Return the number of represented nodes.

Returns
-------
int
    Number of nodes represented by this object.)doc")
      .def_prop_ro(
          "root",
          [](const Decoded& d) -> std::optional<Node> {
            auto root = d.native().root();
            return root ? std::optional(Node{d.owner, *root}) : std::nullopt;
          },
          R"doc(Root handle, or None when a partial result has no root.

Returns
-------
Node or None
    Root handle, or None if it is not represented.)doc")
      .def_prop_ro(
          "scanned_bits",
          [](const Decoded& d) { return d.native().scanned_bits(); },
          R"doc(Logical encoding bits examined across all scanned regions.

Returns
-------
int
    Logical encoding bits examined across all scanned regions.)doc")
      .def_prop_ro(
          "scanned_regions",
          [](const Decoded& d) { return d.native().scanned_regions(); },
          R"doc(Number of encoding regions visited by this scan.

Returns
-------
int
    Number of encoding regions visited by this scan.)doc")
      .def_prop_ro(
          "memory_usage_bytes",
          [](const Decoded& d) { return d.native().memory_usage_bytes(); },
          R"doc(Accounted storage bytes, excluding the backing complete tree.

Returns
-------
int
    Accounted storage bytes, excluding the backing complete tree.)doc")
      .def(
          "nodes",
          [](const Decoded& d) {
            std::vector<Node> result;
            d.native().for_each_node(
                [&](auto n) { result.push_back({d.owner, n}); });
            return result;
          },
          R"doc(Return represented handles in node-ID order.

Returns
-------
list of Node
    Represented handles in node-ID order.)doc")
      .def(
          "events",
          [](const Decoded& d) {
            std::vector<std::pair<Node, bool>> result;
            d.native().events([&](auto n, bool entering) {
              result.push_back({{d.owner, n}, entering});
            });
            return result;
          },
          R"doc(Return (node, entering) DFS events over the represented partial topology.

Returns
-------
list of (Node, bool)
    DFS enter/exit events over represented topology; True means entering.
    This need not be a prefix of the complete tree's DFS.)doc");

  nb::class_<Context>(
      m, "TreeTraversalContext",
      R"doc(Reuse bounded traversal scratch for one complete tree.

Parameters
----------
tree : LoudsTree, BPTree or DFUDSTree
    Immutable source retained by the context.
budget_bytes : int, optional
    Nonnegative scratch and retained-result budget; defaults to 524288 bytes.
    Excludes the source tree, external index and extra caller-held results.
root_index : RootNavigationIndex or None, optional
    Index for this exact tree, retained separately. Default is None.

Notes
-----
Operations on one context must not overlap. Returned results retain their tree.)doc")
      .def(
          nb::init<const Tree&, size_t, const RootIndex*>(), nb::arg("tree"),
          nb::arg("budget_bytes") = 524288,
          nb::arg("root_index").none() = nb::none(),
          R"doc(Retain a tree and optional matching index; allocate scratch on demand.

Parameters
----------
tree : LoudsTree, BPTree or DFUDSTree
    Immutable source tree retained for this object's lifetime.
budget_bytes : int, optional
    Nonnegative context budget in bytes. Default is 524288; covers
    scratch and the retained result, not the source tree, external index,
    or extra results kept by callers.
root_index : RootNavigationIndex or None, optional
    Index built for this exact tree, retained by the context. Default is None;
    its memory is budgeted separately.

Raises
------
ValueError
    The index belongs to another tree.)doc")
      .def(
          "tree_base", [](const Context& c) { return owning_tree(c.owner); },
          R"doc(Return the complete source tree, retaining its storage.

Returns
-------
LoudsTree, BPTree or DFUDSTree
    Complete tree sharing the original backing storage.)doc")
      .def(
          "scan",
          [](Context& c, const Node& n, size_t bits) {
            return Decoded{c.owner, c.context.scan(checked(c, n), bits)};
          },
          nb::arg("node"), nb::arg("max_bits") = 1024,
          R"doc(Decode within bit and memory bounds without retaining the result in this context.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.
max_bits : int, optional
    Nonnegative logical-bit scan limit across all regions. Default is 1024;
    repeated examinations count again. Memory limits may stop decoding earlier.

Returns
-------
DecodedTree
    Partial or empty result retaining its tree; not cached by this context.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "fetch",
          [](Context& c, const Node& n, size_t bits) {
            return Decoded{c.owner, c.context.fetch(checked(c, n), bits)};
          },
          nb::arg("node"), nb::arg("max_bits") = 1024,
          R"doc(Decode within bounds and retain the latest result; earlier returned results stay valid.

Parameters
----------
node : Node
    Handle from the same complete tree as this object.
max_bits : int, optional
    Nonnegative logical-bit scan limit across all regions. Default is 1024;
    repeated examinations count again. Memory limits may stop decoding earlier.

Returns
-------
DecodedTree
    Partial or empty result retained as the latest fetch. Earlier results stay valid.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def_prop_ro(
          "root_index",
          [](const Context& c) -> std::optional<RootIndex> {
            return c.index ? std::optional(RootIndex(c.owner, c.index))
                           : std::nullopt;
          },
          R"doc(The retained external root index, or None.

Returns
-------
RootNavigationIndex or None
    Retained external index, if supplied at construction.)doc")
      .def(
          "clear", [](Context& c) { c.context.clear(); },
          R"doc(Release the retained result; keep reusable scratch and caller-owned results.)doc")
      .def_prop_ro(
          "scratch_bytes",
          [](const Context& c) { return c.context.scan_scratch_bytes(); },
          R"doc(Bytes allocated for reusable scan scratch.

Returns
-------
int
    Bytes allocated for reusable scan scratch.)doc")
      .def_prop_ro(
          "retained_bytes",
          [](const Context& c) { return c.context.retained_bytes(); },
          R"doc(Bytes accounted for the latest fetched result.

Returns
-------
int
    Bytes accounted for the latest fetched result.)doc")
      .def_prop_ro(
          "memory_usage_bytes",
          [](const Context& c) { return c.context.memory_usage_bytes(); },
          R"doc(Accounted storage bytes, excluding the backing complete tree.

Returns
-------
int
    Accounted storage bytes, excluding the backing complete tree.)doc");

  nb::class_<NodeView>(
      m, "NodeView",
      "Retained node view that computes navigation information lazily.")
      .def_prop_ro(
          "node",
          [](const NodeView& v) { return Node{v.owner, v.view.node()}; },
          R"doc(The retained handle represented by this lazy view.

Returns
-------
Node
    Handle that retains the complete source tree.)doc")
      .def_prop_ro(
          "id", [](const NodeView& v) { return v.view.node().number; },
          R"doc(Node number within the source tree; conversion may renumber nodes.

Returns
-------
int
    Node ID within its source tree; IDs may change on conversion.)doc")
      .def_prop_ro(
          "degree", [](const NodeView& v) { return v.view.degree(); },
          R"doc(Number of immediate children.

Returns
-------
int
    Number of immediate children.)doc")
      .def_prop_ro(
          "parent",
          [](const NodeView& v) { return Node{v.owner, v.view.parent()}; },
          R"doc(Parent handle; the root is its own parent.

Returns
-------
Node
    Parent handle; the root is its own parent.)doc")
      .def_prop_ro(
          "children",
          [](const NodeView& v) {
            std::vector<Node> result;
            v.view.for_each_child(
                [&](auto n) { result.push_back({v.owner, n}); });
            return result;
          },
          R"doc(Return immediate children in their tree order.

Returns
-------
list of Node
    Ordered child handles; the list is a snapshot.)doc");
}
