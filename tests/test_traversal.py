from helpers import from_degrees
import gc

import pytest

from pixie import LoudsTree, RootNavigationIndex, TreeTraversalContext, to_dot


def test_partial_scans_and_retention():
    tree = from_degrees([2, 2, 1, 0, 0, 0])
    context = TreeTraversalContext(tree)
    full = context.fetch(tree.root, max_bits=100)
    assert len(full) == len(tree)
    assert full.scanned_regions > 1
    for budget in range(24):
        partial = context.scan(tree.root, max_bits=budget)
        assert partial.scanned_bits <= budget
        for node in partial.nodes():
            expected = [c for c in tree.children(node) if partial.contains(c)]
            assert partial.represented_children(node) == expected
            if partial.children_complete(node):
                assert expected == tree.children(node)
        assert len(full) == 6
    assert context.retained_bytes > 0
    context.clear()
    assert context.retained_bytes == 0
    assert len(full) == 6
    assert len(context.scan(tree.root, max_bits=0)) == 0
    assert context.scan(tree.root, max_bits=0).root is None


def test_external_index_and_boundaries():
    tree = from_degrees([2, 1, 0, 0])
    index = RootNavigationIndex(tree)
    context = TreeTraversalContext(tree, root_index=index)
    assert index.tree_base().root == tree.root
    assert index.contains(tree.root)
    assert index.children_complete(tree.root)
    assert index.represented_children(tree.root) == tree.children(tree.root)
    with pytest.raises(ValueError):
        TreeTraversalContext(from_degrees([0]), root_index=index)
    child = tree.child(tree.root, 0)
    decoded = context.fetch(child, max_bits=100)
    assert decoded.represented_parent(child) is None
    assert not decoded.contains(tree.root)
    with pytest.raises(IndexError):
        decoded.children_complete(tree.root)
    with pytest.raises(ValueError):
        context.scan(from_degrees([0]).root)
    del tree, index, context
    gc.collect()
    assert decoded.tree_base().degree(child) == 1
    assert len(decoded.represented_children(child)) == 1


def test_interleaved_results_and_lazy_node_views():
    tree = from_degrees([2, 1, 0, 0])
    view = tree.navigate(tree.child(tree.root, 0))
    context = TreeTraversalContext(tree)
    first = context.fetch(tree.root, max_bits=100)
    second = context.fetch(view.node, max_bits=100)
    a, b = iter(first.events()), iter(second.events())
    assert next(a) == (tree.root, True)
    assert next(b) == (view.node, True)
    context.clear()
    del tree, context, first, second
    gc.collect()
    assert len(list(a)) == 7
    assert len(list(b)) == 3
    assert view.id == 1
    assert view.parent.id == 0
    assert [c.id for c in view.children] == [3]


def test_text_and_visualization():
    tree = from_degrees([2, 1, 0, 0])
    text = '(()()))'
    assert tree.parentheses() == '(' + text
    for start in range(11):
        for count in range(11):
            selected = text[start:start + count]
            prefix = '(' if start == 0 and selected else ''
            assert tree.parentheses(start, count) == prefix + selected
    dot = to_dot(tree)
    assert 'n0 -> n1;' in dot
    assert 'n1 -> n3;' in dot
    assert 'label="..."' in to_dot(tree, max_nodes=2)
    partial = TreeTraversalContext(tree).scan(tree.root, max_bits=1)
    assert 'style=dashed' in to_dot(partial)
    with pytest.raises(ValueError):
        to_dot(tree, max_nodes=0)


def test_tiny_memory_budget():
    tree = from_degrees([0])
    context = TreeTraversalContext(tree, budget_bytes=0)
    assert len(context.scan(tree.root, max_bits=100)) == 0
    assert len(context.fetch(tree.root, max_bits=100)) == 0
    assert context.retained_bytes == 0


@pytest.mark.parametrize("budget", [0, 64, 4096, 8192, 32768])
def test_context_budget_includes_reserved_and_retained_memory(budget):
    tree = from_degrees([300] + [0] * 300)
    context = TreeTraversalContext(tree, budget_bytes=budget)
    context.fetch(tree.root, max_bits=10000)
    if context.retained_bytes:
        assert context.memory_usage_bytes <= budget
