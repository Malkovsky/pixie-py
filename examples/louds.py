from pixie import LoudsTree

tree = LoudsTree.from_bp("((())())")
queue = [tree.root]
for node in queue:
    children = tree.children(node)
    print(f"{node.id}: {[child.id for child in children]}")
    queue.extend(children)
