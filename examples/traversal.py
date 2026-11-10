"""Explore bounded LOUDS topology without losing earlier scan results."""
from pixie import LoudsTree, RootNavigationIndex, TreeTraversalContext, to_dot

tree = LoudsTree.from_bp("((()())(()))")
index = RootNavigationIndex(tree)
context = TreeTraversalContext(tree, root_index=index)
partial = context.fetch(tree.root, max_bits=8)
complete = context.fetch(tree.root, max_bits=100)

print(tree.parentheses())
for node in partial.nodes():
    print(node.id, "children complete:", partial.children_complete(node))
print(to_dot(partial))
assert len(complete) == len(tree)
context.clear()
del context, index, tree
assert len(complete.tree_base()) == len(complete)
