"""Optional visualization; DOT generation needs no third-party packages."""


def to_dot(tree, *, max_nodes=50):
    """Describe complete or partial tree topology as Graphviz DOT text.

    Parameters
    ----------
    tree : Tree, TreePart, succinct tree, PointerTree, TreeView, RootNavigationIndex or DecodedTree
        Topology to display. Partial trees show only represented nodes.
    max_nodes : int, optional
        Positive limit on tree nodes, including the root. Defaults to 50.
        Ellipsis placeholders do not count toward this limit.

    Returns
    -------
    str
        DOT text. Red dashed outlines mark incomplete child lists. Each parent with omitted children
        has one extra child labeled "...".
        No optional packages are required.

    Raises
    ------
    ValueError
        The display limit is less than one.
    """
    from . import Tree, TreePart
    if isinstance(tree, Tree):
        return tree.to_dot(max_nodes=max_nodes)
    if max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    part = isinstance(tree, TreePart)
    roots = tree.roots if part else ([] if tree.root is None else [tree.root])
    queue = roots[:max_nodes]
    lines = ['digraph tree {', '  graph [ordering=out];', '  node [shape=circle];']
    if len(roots) > max_nodes:
        lines.append('  omitted_roots [label="..."];')
    edges = []
    partial = part or hasattr(tree, 'represented_children')
    for node in queue:
        node_id = node if part else node.id
        style = ''
        if partial and not tree.children_complete(node):
            style = ', style=dashed, color="red", penwidth=2'
        lines.append(f'  n{node_id} [label="{node_id}"{style}];')
        if hasattr(tree, 'degree'):
            children = (tree.child(node, i) for i in range(tree.degree(node)))
        else:
            children = iter(tree.represented_children(node))
        for child in children:
            if len(queue) == max_nodes:
                placeholder = f"omitted_{node_id}"
                lines.append(f'  {placeholder} [label="..."];')
                edges.append(f'  n{node_id} -> {placeholder};')
                break
            queue.append(child)
            child_id = child if part else child.id
            edges.append(f'  n{node_id} -> n{child_id};')
    lines.extend(edges)
    return '\n'.join(lines + ['}'])


def visualize(tree, *, max_nodes=50):
    """Prepare a tree for notebook display or explicit Graphviz rendering.

    Parameters
    ----------
    tree : Tree, TreePart, succinct tree, PointerTree, TreeView, RootNavigationIndex or DecodedTree
        Complete or represented partial topology to display.
    max_nodes : int, optional
        Positive limit on tree nodes, including the root. Defaults to 50.
        Ellipsis placeholders do not count toward this limit.

    Returns
    -------
    graphviz.Source
        Displayable source; no viewer is opened and no file is written.
        Rendering requires the Graphviz system executable.

    Raises
    ------
    ImportError
        The optional graphviz Python package is not installed.
    ValueError
        The display limit is less than one.
    """
    from graphviz import Source
    return Source(to_dot(tree, max_nodes=max_nodes))


def _part_summary(part):
    """Summarize the snapshot using inclusive bounds in its exposed numbering."""
    nodes = part.nodes()
    bounds = (min(nodes), max(nodes)) if nodes else None
    return (f"TreePart(encoding={part.source_tree.encoding!r}, size={len(nodes)}, "
            f"roots={len(part.roots)}, id_bounds={bounds})")


def _tree_summary(tree):
    """Describe the encoding, node count, and root in the current numbering."""
    return f"Tree(encoding={tree.encoding!r}, size={len(tree)}, root={tree.root})"


def _tree_repr_pretty(tree, printer, cycle):
    """Display an artifact tree as multiline text in IPython."""
    printer.text(tree.to_text())


def _text_repr(tree):
    """Return encoding text or a short description of partial topology."""
    if hasattr(tree, "parentheses"):
        return tree.parentheses()
    root = tree.root
    root_id = None if root is None else root.id
    return f"{type(tree).__name__}(root={root_id})"


def _repr_mimebundle(tree, include=None, exclude=None):
    """Render an optional SVG alongside the plain-text representation."""
    def requested(mime):
        return (include is None or mime in include) and (
            exclude is None or mime not in exclude
        )

    bundle = {}
    if requested("text/plain"):
        bundle["text/plain"] = repr(tree)
    if requested("image/svg+xml"):
        try:
            import graphviz
        except ImportError:
            return bundle
        try:
            bundle["image/svg+xml"] = visualize(tree).pipe(
                format="svg", encoding="utf-8"
            )
        except (graphviz.ExecutableNotFound, graphviz.CalledProcessError, OSError):
            pass
    return bundle


def _verbose_parentheses(tree, max_nodes):
    """Return a bounded topology diagram."""
    if max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    from ._core import BPTree, DFUDSTree, TreeView
    base = tree.tree_base() if isinstance(tree, TreeView) else tree
    if isinstance(base, (BPTree, DFUDSTree)):
        return _bracket_parentheses(
            tree.parentheses(), max_nodes, isinstance(base, DFUDSTree)
        )
    root = tree.root
    if root is None:
        return ""
    queue = [root]
    children_by_id = {}
    for node in queue:
        degree = tree.degree(node)
        count = min(degree, max_nodes - len(queue))
        children = [tree.child(node, i) for i in range(count)]
        queue.extend(children)
        children_by_id[node.id] = [child.id for child in children]
        if count < degree:
            children_by_id[node.id].append(None)

    lines = [str(root.id)]
    stack = []

    def push_children(node_id, prefix):
        children = children_by_id[node_id]
        for i in range(len(children) - 1, -1, -1):
            stack.append((children[i], prefix, i == len(children) - 1))

    push_children(root.id, "")
    while stack:
        node_id, prefix, last = stack.pop()
        label = "..." if node_id is None else str(node_id)
        lines.append(prefix + ("`-- " if last else "|-- ") + label)
        if node_id is not None:
            push_children(node_id, prefix + ("    " if last else "|   "))
    return "\n".join(lines)


def _bracket_parentheses(encoding, max_nodes, dfuds):
    """Draw box-drawing brackets over native subtree spans and label at most max_nodes preorder IDs."""
    spans = []
    stack = []
    node_id = 0
    if dfuds:
        start = 0
        while start < len(encoding):
            close = encoding.index(")", start)
            degree = close - start
            if stack:
                stack[-1][0] -= 1
            # Remaining children, start, record terminator, depth, node ID.
            stack.append([degree, start, close, len(stack), node_id])
            node_id += 1
            while stack and stack[-1][0] == 0:
                _, begin, label, depth, number = stack.pop()
                if number < max_nodes:
                    spans.append((number, depth, begin, close, label))
            start = close + 1
    else:
        for position, char in enumerate(encoding):
            if char == "(":
                stack.append((node_id, len(stack), position))
                node_id += 1
            else:
                number, depth, begin = stack.pop()
                if number < max_nodes:
                    spans.append((number, depth, begin, position, begin))
    if not spans:
        return ""

    # Keep selected records and bracket endpoints. Collapse omitted regions.
    visible = set()
    for _, _, begin, end, label in spans:
        visible.update((begin, end, label))
        if dfuds:
            visible.update(range(begin, min(label, begin + max_nodes)))
    tokens = []
    token_at = {}
    previous = -1
    for position in sorted(visible):
        if position > previous + 1:
            tokens.append("...")
        token_at[position] = len(tokens)
        tokens.append(encoding[position])
        previous = position
    if previous + 1 < len(encoding):
        tokens.append("...")

    digits = len(str(max(number for number, *_ in spans)))
    anchors = []
    width = 0
    for token in tokens:
        field = max(digits, len(token))
        anchors.append(width + field - 1)
        width += field + 1
    lines = []
    for level in range(max(depth for _, depth, *_ in spans) + 1):
        row = [" "] * width
        for _, depth, begin, end, _ in spans:
            if depth < level:
                row[anchors[token_at[begin]]] = "│"
                row[anchors[token_at[end]]] = "│"
        for _, depth, begin, end, _ in spans:
            if depth == level:
                left, right = anchors[token_at[begin]], anchors[token_at[end]]
                row[left:right + 1] = (
                    ["│"] if left == right else list("┌" + "─" * (right - left - 1) + "┐")
                )
        lines.append("".join(row).rstrip())
    lines.append(" ".join(token.rjust(digits) for token in tokens))
    labels = [" "] * width
    for number, _, _, _, label in spans:
        end = anchors[token_at[label]] + 1
        value = str(number)
        labels[end - len(value):end] = value
    lines.append("".join(labels).rstrip())
    return "\n".join(lines)
