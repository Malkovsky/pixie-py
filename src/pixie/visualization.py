"""Optional visualization; DOT generation needs no third-party packages."""


def to_dot(tree, *, max_nodes=50):
    """Describe complete or partial tree topology as Graphviz DOT text.

    Parameters
    ----------
    tree : Tree, TreePart, or TreeBuilder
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
    lines = ["digraph tree {", "  graph [ordering=out];", "  node [shape=circle];"]
    if len(roots) > max_nodes:
        lines.append('  omitted_roots [label="..."];')
    edges = []
    for node_id in queue:
        style = ""
        if part and not tree.children_complete(node_id):
            style = ', style=dashed, color="red", penwidth=2'
        lines.append(f'  n{node_id} [label="{node_id}"{style}];')
        for i in range(tree.degree(node_id)):
            child_id = tree.child(node_id, i)
            if len(queue) == max_nodes:
                placeholder = f"omitted_{node_id}"
                lines.append(f'  {placeholder} [label="..."];')
                edges.append(f"  n{node_id} -> {placeholder};")
                break
            queue.append(child_id)
            edges.append(f"  n{node_id} -> n{child_id};")
    lines.extend(edges)
    return "\n".join(lines + ["}"])


def visualize(tree, *, max_nodes=50):
    """Prepare a tree for notebook display or explicit Graphviz rendering.

    Parameters
    ----------
    tree : Tree, TreePart, or TreeBuilder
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
    return (
        f"TreePart(encoding={part.source_tree.encoding!r}, size={len(nodes)}, "
        f"roots={len(part.roots)}, id_bounds={bounds})"
    )


def _tree_summary(tree):
    """Describe the encoding, node count, and root in the current numbering."""
    return f"Tree(encoding={tree.encoding!r}, size={len(tree)}, root={tree.root})"


def _builder_summary(builder):
    """Describe the node count and root of a TreeBuilder."""
    return f"TreeBuilder(size={len(builder)}, root={builder.root})"


def _tree_repr_pretty(tree, printer, cycle):
    """Display a tree as multiline text in IPython."""
    printer.text(tree.to_text())


def _louds_verbose(tree, max_nodes):
    """Return a bounded indented topology diagram using the tree's exposed IDs."""
    if max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    root = tree.root
    if root is None:
        return ""
    queue = [root]
    children_by_id = {}
    for node_id in queue:
        degree = tree.degree(node_id)
        count = min(degree, max_nodes - len(queue))
        children = [tree.child(node_id, i) for i in range(count)]
        queue.extend(children)
        children_by_id[node_id] = list(children)
        if count < degree:
            children_by_id[node_id].append(None)

    lines = [str(root)]
    stack = []

    def push_children(node_id, prefix):
        children = children_by_id[node_id]
        for i in range(len(children) - 1, -1, -1):
            stack.append((children[i], prefix, i == len(children) - 1))

    push_children(root, "")
    while stack:
        node_id, prefix, last = stack.pop()
        label = "..." if node_id is None else str(node_id)
        lines.append(prefix + ("`-- " if last else "|-- ") + label)
        if node_id is not None:
            push_children(node_id, prefix + ("    " if last else "|   "))
    return "\n".join(lines)


def _bracket_parentheses(encoding, max_nodes, dfuds, labels=None):
    """Draw box-drawing brackets over subtree spans and label at most max_nodes nodes."""
    spans = []
    stack = []
    preorder_idx = 0
    if dfuds:
        start = 0
        while start < len(encoding):
            close = encoding.index(")", start)
            degree = close - start
            if stack:
                stack[-1][0] -= 1
            node_label = preorder_idx if labels is None else labels[preorder_idx]
            # Remaining children, start, record terminator, depth, preorder_idx, display label.
            stack.append([degree, start, close, len(stack), preorder_idx, node_label])
            preorder_idx += 1
            while stack and stack[-1][0] == 0:
                _, begin, label_pos, depth, idx, node_label = stack.pop()
                if idx < max_nodes:
                    spans.append((node_label, depth, begin, close, label_pos))
            start = close + 1
    else:
        for position, char in enumerate(encoding):
            if char == "(":
                node_label = preorder_idx if labels is None else labels[preorder_idx]
                stack.append((preorder_idx, node_label, len(stack), position))
                preorder_idx += 1
            else:
                idx, node_label, depth, begin = stack.pop()
                if idx < max_nodes:
                    spans.append((node_label, depth, begin, position, begin))
    if not spans:
        return ""

    # Keep selected records and bracket endpoints. Collapse omitted regions.
    visible = set()
    for _, _, begin, end, label_pos in spans:
        visible.update((begin, end, label_pos))
        if dfuds:
            visible.update(range(begin, min(label_pos, begin + max_nodes)))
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
                row[left : right + 1] = (
                    ["│"]
                    if left == right
                    else list("┌" + "─" * (right - left - 1) + "┐")
                )
        lines.append("".join(row).rstrip())
    lines.append(" ".join(token.rjust(digits) for token in tokens))
    labels_row = [" "] * width
    for number, _, _, _, label_pos in spans:
        end = anchors[token_at[label_pos]] + 1
        value = str(number)
        labels_row[end - len(value) : end] = value
    lines.append("".join(labels_row).rstrip())
    return "\n".join(lines)
