from pixie import Tree

tree = Tree.from_bp("((())())")
louds, _ = tree.convert("louds")
queue = [louds.root]
for node in queue:
    children = louds.children(node)
    print(f"{node}: {children}")
    queue.extend(children)
