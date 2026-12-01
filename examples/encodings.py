"""Construct, convert, inspect and visualize the same topology in each encoding."""
from pixie import Tree, TreeBuilder

builder = TreeBuilder()
left = builder.add_node(0)
builder.add_node(left)
builder.add_node(0)

for encoding in ("louds", "bp", "dfuds", "fc"):
    tree, _ = builder.build(encoding)
    assert tree.to_bp() == "((())())"
    print(tree.encoding, tree.to_dot())
    part = tree.traversal_context().scan(tree.root)
    if part is not None:
        print(part.to_dot())

assert Tree.from_bp("110100").to_bp() == "(()())"
assert Tree.from_bp("(()())").to_dfuds() == "(()))"
assert Tree.from_bp("(()())").to_louds() == "((()))"
# In a notebook, display tree.visualize(). Rendering requires Graphviz.
