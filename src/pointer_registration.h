#pragma once

inline void bind_pointer(nb::module_& m) {
  nb::class_<PointerNode>(
      m, "PointerNode",
      "Opaque pointer-tree handle that retains its source tree.")
      .def_prop_ro(
          "id",
          [](const PointerNode& n) { return n.owner->node_number(n.handle); },
          R"doc(Node number within the source tree; conversion may renumber nodes.

Returns
-------
int
    Node ID within its source tree; IDs may change on conversion.)doc")
      .def(
          "__eq__",
          [](const PointerNode& a, const PointerNode& b) {
            return a.owner == b.owner && a.handle == b.handle;
          },
          nb::is_operator(), nb::arg("other"),
          R"doc(Compare both source-tree identity and node identity.

Parameters
----------
other : PointerNode
    Handle to compare with this handle.

Returns
-------
bool
    Whether both handles identify the same node in the same tree.)doc");
  nb::class_<PointerTree> cls(
      m, "PointerTree",
      R"doc(Build a mutable ordered tree with stable handles.

Parameters
----------
source : str or complete tree/view, optional
    BP text or topology to copy independently with preorder IDs.
    Omit to create only root 0. Appends assign insertion-order IDs.)doc");
  bind_visualization(cls);
  cls.def(nb::init<>(),
          R"doc(Create a mutable tree containing only root 0.)doc")
      .def(
          "__init__",
          [](PointerTree* self, const std::string& source) {
            new (self) PointerTree(PointerTree::from_bp(source));
          },
          nb::arg("source"),
          R"doc(Build from BP parentheses or binary BP (1=open, 0=close).

Parameters
----------
source : str
    One nonempty balanced tree using parentheses or binary BP (1=open,
    0=close). Whitespace, mixed alphabets and forests are rejected.

Raises
------
ValueError
    The input is not one valid balanced tree.)doc")
      .def(
          "__init__",
          [](PointerTree* self, const PointerTree& source) {
            new (self) PointerTree(PointerTree::from_bp(source.parentheses()));
          },
          nb::arg("source"),
          R"doc(Copy a complete tree independently; assign preorder IDs.

Parameters
----------
source : PointerTree
    Mutable source to snapshot; later edits do not affect the copy.)doc")
      .def(
          "__init__",
          [](PointerTree* self, const Tree& source) {
            new (self)
                PointerTree(PointerTree::from_bp(source.native().bp_topology(
                    0, std::numeric_limits<size_t>::max())));
          },
          nb::arg("source"),
          R"doc(Copy a succinct tree independently; assign preorder IDs.

Parameters
----------
source : LoudsTree, BPTree or DFUDSTree
    Complete source tree to copy; node IDs follow the destination encoding.)doc")
      .def(
          "__init__",
          [](PointerTree* self, const TreeView& source) {
            new (self)
                PointerTree(PointerTree::from_bp(source.native().bp_topology(
                    0, std::numeric_limits<size_t>::max())));
          },
          nb::arg("source"),
          R"doc(Copy a complete tree view independently; assign preorder IDs.

Parameters
----------
source : TreeView
    Complete source view to copy; the new tree owns independent storage.)doc")
      .def(
          "add_node",
          [](PointerTree& t, int64_t parent_id) {
            return t.owner->add_node(parent_id);
          },
          nb::arg("parent_id"),
          R"doc(Append a last child and return its ID; invalid parent IDs raise IndexError.

Parameters
----------
parent_id : int
    Existing parent ID, in [0, len(tree)); the child is appended last.

Returns
-------
int
    New node ID. Existing handles stay valid and see the updated tree.

Raises
------
IndexError
    The parent ID does not exist.)doc")
      .def_static(
          "from_bp", &PointerTree::from_bp, nb::arg("text"),
          R"doc(Parse exactly one balanced tree from parentheses or binary BP (1=open, 0=close).

Parameters
----------
text : str
    One nonempty balanced tree using parentheses or binary BP (1=open,
    0=close). Whitespace, mixed alphabets and forests are rejected.

Returns
-------
PointerTree
    Independent tree containing the parsed topology.

Raises
------
ValueError
    The input is not one valid balanced tree.)doc")
      .def("to_louds", &PointerTree::to_louds,
           R"doc(Copy topology into an independent LOUDS tree with BFS node IDs.

Returns
-------
LoudsTree
    Independent immutable copy with BFS node IDs.)doc")
      .def(
          "to_bp",
          [](const PointerTree& t) {
            return BPTree(std::make_shared<NativeTree>(BP(*t.owner)));
          },
          R"doc(Copy topology into a BP tree with preorder node IDs.

Returns
-------
BPTree
    Independent immutable copy with preorder node IDs.)doc")
      .def(
          "to_dfuds",
          [](const PointerTree& t) {
            return DFUDSTree(std::make_shared<NativeTree>(DFUDS(*t.owner)));
          },
          R"doc(Copy topology into a DFUDS tree with preorder node IDs.

Returns
-------
DFUDSTree
    Independent immutable copy with preorder node IDs.)doc")
      .def(
          "parentheses",
          [](nb::object self, bool verbose, size_t max_nodes) -> nb::object {
            if (!verbose)
              return nb::cast(nb::cast<const PointerTree&>(self).parentheses());
            return nb::module_::import_("pixie.visualization")
                .attr("_verbose_parentheses")(self, max_nodes);
          },
          nb::kw_only(), nb::arg("verbose") = false, nb::arg("max_nodes") = 25,
          R"doc(Return BP topology text or an ASCII tree.

Parameters
----------
verbose : bool, optional
    Return only an ASCII tree with node IDs. Default is False.
max_nodes : int, optional
    Positive diagram node limit when verbose is True. Default is 25.
    Omitted children appear as one extra "..." child per parent.

Returns
-------
str
    Canonical BP text, or only the diagram when verbose is True.)doc")
      .def(
          "__len__", [](const PointerTree& t) { return t.owner->size(); },
          R"doc(Return the number of represented nodes.

Returns
-------
int
    Number of nodes represented by this object.)doc")
      .def_prop_ro(
          "root",
          [](const PointerTree& t) {
            return PointerNode{t.owner, t.owner->root()};
          },
          R"doc(Return the root handle (node ID zero).

Returns
-------
PointerNode
    Root handle retaining its backing tree.)doc")
      .def(
          "degree",
          [](const PointerTree& t, const PointerNode& n) {
            return t.owner->degree(t.checked(n));
          },
          nb::arg("node"), R"doc(Number of immediate children.

Parameters
----------
node : PointerNode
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
          [](const PointerTree& t, const PointerNode& n) {
            return t.owner->is_leaf(t.checked(n));
          },
          nb::arg("node"), R"doc(Whether this node has no children.

Parameters
----------
node : PointerNode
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
          [](const PointerTree& t, const PointerNode& n) {
            return t.owner->is_root(t.checked(n));
          },
          nb::arg("node"), R"doc(Whether this node is the root.

Parameters
----------
node : PointerNode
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
          [](const PointerTree& t, const PointerNode& n) {
            return PointerNode{t.owner, t.owner->parent(t.checked(n))};
          },
          nb::arg("node"), R"doc(Parent handle; the root is its own parent.

Parameters
----------
node : PointerNode
    Handle from the same complete tree as this object.

Returns
-------
PointerNode
    Parent handle; the root is its own parent.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "children",
          [](const PointerTree& t, const PointerNode& n) {
            std::vector<PointerNode> result;
            t.owner->for_each_child(t.checked(n), [&](auto child) {
              result.push_back({t.owner, child});
            });
            return result;
          },
          nb::arg("node"), R"doc(Return immediate children in their tree order.

Parameters
----------
node : PointerNode
    Handle from the same complete tree as this object.

Returns
-------
list of PointerNode
    Ordered child handles; the list is a snapshot.

Raises
------
ValueError
    The handle belongs to another tree.)doc")
      .def(
          "child",
          [](const PointerTree& t, const PointerNode& n, int64_t i) {
            auto node = t.checked(n);
            if (i < 0 || static_cast<uint64_t>(i) >= t.owner->degree(node))
              throw nb::index_error("child index out of range");
            return PointerNode{t.owner, t.owner->child(node, i)};
          },
          nb::arg("node"), nb::arg("index"),
          R"doc(Return the child at a zero-based index; invalid indices raise IndexError.

Parameters
----------
node : PointerNode
    Handle from the same complete tree as this object.
index : int
    Zero-based position among the node's ordered children.

Returns
-------
PointerNode
    Selected child, retaining its backing tree.

Raises
------
ValueError
    The handle belongs to another tree.
IndexError
    The child index is out of range.)doc")
      .def(
          "next_sibling",
          [](const PointerTree& t,
             const PointerNode& n) -> std::optional<PointerNode> {
            auto node = t.checked(n);
            if (t.owner->is_last_child(node))
              return std::nullopt;
            return PointerNode{t.owner, t.owner->next_sibling(node)};
          },
          nb::arg("node"),
          R"doc(Return the next sibling, or None for the last sibling or root.

Parameters
----------
node : PointerNode
    Handle from the same complete tree as this object.

Returns
-------
PointerNode or None
    Next sibling, or None for the root or last sibling.

Raises
------
ValueError
    The handle belongs to another tree.)doc");
}
