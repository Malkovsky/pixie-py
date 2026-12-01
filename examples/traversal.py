"""Explore bounded LOUDS topology with a shared root navigation index."""
from pixie import Tree, to_dot

tree = Tree.from_bp("((()())(()))")
louds, _ = tree.convert("louds")
index = louds.root_navigation_index(budget_bytes=32768)
context = louds.traversal_context(cache_bytes=64 * 1024, root_index=index)
part = context.scan(louds.root)

print(louds.to_louds())
assert part is not None
for node in part.nodes():
    print(node, "children complete:", part.children_complete(node))
print(to_dot(part))
assert context.fetch(louds.root)
del context, index, louds
assert len(part.source_tree) == len(tree)
