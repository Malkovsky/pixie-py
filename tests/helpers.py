"""Independent topology builders used by navigation tests."""
from pixie import LoudsTree, PointerTree


def from_degrees(degrees):
    tree = PointerTree()
    for parent, degree in enumerate(degrees):
        for _ in range(degree):
            tree.add_node(parent)
    return LoudsTree(tree)


def from_children(children):
    def bp(node):
        return '(' + ''.join(bp(child) for child in children[node]) + ')'
    return PointerTree(bp(0))


def topology(tree):
    """Canonical topology for comparisons across encodings."""
    return (tree if isinstance(tree, PointerTree) else tree.to_bp()).parentheses()


def native_parentheses(text, cls):
    """Encode BP topology independently using degree lists in DFS/BFS order."""
    from collections import deque
    from pixie import BPTree
    if cls is BPTree:
        return text
    children = []
    stack = []
    for ch in text:
        if ch == '(':
            node = len(children)
            children.append([])
            if stack:
                children[stack[-1]].append(node)
            stack.append(node)
        else:
            stack.pop()
    if cls is LoudsTree:
        order = []
        queue = deque([0])
        while queue:
            node = queue.popleft()
            order.append(node)
            queue.extend(children[node])
    else:
        order = range(len(children))
    return ''.join('(' * len(children[node]) + ')' for node in order)
