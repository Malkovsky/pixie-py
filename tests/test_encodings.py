from helpers import from_children, topology
import gc
import random
import sys
import types

import pytest
import pixie
from pixie import BPTree, DFUDSTree, LoudsTree, PointerTree, RootNavigationIndex, TreeTraversalContext

ENCODINGS = [LoudsTree, BPTree, DFUDSTree]

@pytest.mark.parametrize('cls', ENCODINGS)
def test_navigation_conversion_and_context(cls):
    rng = random.Random(42)
    for size in [1, 2, 33, 129]:
        children = [[] for _ in range(size)]
        for node in range(1, size):
            children[rng.randrange(node)].append(node)
        pointer = from_children(children)
        expected = topology(pointer)
        tree = cls.from_bp(expected)
        assert type(tree) is cls
        assert topology(tree) == expected
        assert topology(cls.from_bp(expected.translate(str.maketrans('()', '10')))) == expected
        # Compare topology without assuming identical IDs between encodings.
        stack = [(tree.root, pointer.root)]
        while stack:
            node, reference = stack.pop()
            assert tree.degree(node) == pointer.degree(reference)
            assert tree.is_leaf(node) == pointer.is_leaf(reference)
            actual = tree.children(node)
            for i, child in enumerate(actual):
                assert tree.child(node, i) == child
                assert tree.parent(child) == node
                assert tree.next_sibling(child) == (actual[i+1] if i+1 < len(actual) else None)
            stack.extend(zip(actual, pointer.children(reference)))
        assert tree.parent(tree.root) == tree.root
        view = tree.view()
        assert type(view.tree_base()) is cls
        assert topology(view) == expected
        assert view.navigate(tree.root).degree == tree.degree(tree.root)
        for target, method in [(LoudsTree, 'to_louds'), (BPTree, 'to_bp'), (DFUDSTree, 'to_dfuds')]:
            for source in [pointer, tree, view]:
                result = getattr(source, method)()
                assert type(result) is target
                assert topology(result) == expected
        index = RootNavigationIndex(tree)
        context = TreeTraversalContext(tree, root_index=index)
        assert type(context.tree_base()) is cls
        assert type(index.tree_base()) is cls
        full = context.fetch(tree.root, max_bits=10 * size)
        assert len(full) == size
        assert type(full.tree_base()) is cls
        for limit in [0, 1, 2, 8, 64]:
            part = context.scan(tree.root, max_bits=limit)
            assert part.scanned_bits <= limit
            for node in part.nodes():
                expected_children = [c for c in tree.children(node) if part.contains(c)]
                assert part.represented_children(node) == expected_children
                if part.children_complete(node):
                    assert len(expected_children) == tree.degree(node)
        context.clear()
        del tree, context, index
        gc.collect()
        assert topology(view) == expected
        assert len(full.events()) == 2 * size

@pytest.mark.parametrize('cls', ENCODINGS)
def test_bfs_constructor_and_rejected_handles(cls):
    tree = cls.from_bp("((())())")
    assert topology(tree) == '((())())'
    for other_cls in ENCODINGS:
        other = other_cls.from_bp("((())())")
        with pytest.raises(ValueError):
            tree.degree(other.root)
        with pytest.raises(ValueError):
            TreeTraversalContext(tree, root_index=RootNavigationIndex(other))
    for text in ['', '()()', '(10)', '110', '0110']:
        with pytest.raises(ValueError):
            cls.from_bp(text)
    with pytest.raises(IndexError):
        tree.child(tree.root, -1)

@pytest.mark.parametrize('cls', [*ENCODINGS, PointerTree])
def test_visualization_methods(cls, monkeypatch):
    tree = cls.from_bp('(()())')
    targets = [tree]
    if cls is not PointerTree:
        targets += [tree.view(), RootNavigationIndex(tree), TreeTraversalContext(tree).fetch(tree.root)]
    # Verify integration without requiring a Graphviz executable or package.
    monkeypatch.setitem(sys.modules, 'graphviz', types.SimpleNamespace(Source=lambda source: ('graphviz', source)))
    for target in targets:
        assert target.to_dot() == pixie.to_dot(target)
        assert target.visualize() == ('graphviz', target.to_dot())
        assert 'label="..."' in target.to_dot(max_nodes=1)
        with pytest.raises(ValueError):
            target.to_dot(max_nodes=0)


def test_public_docstrings():
    for name in pixie.__all__:
        obj = getattr(pixie, name)
        if name == 'core_revision':
            continue
        assert obj.__doc__, name
        if isinstance(obj, type):
            for member in dir(obj):
                if member.startswith('_'):
                    continue
                value = getattr(obj, member)
                assert value.__doc__, (name, member)

@pytest.mark.parametrize('target', [*ENCODINGS, PointerTree])
def test_string_and_tree_constructors(target):
    expected = '((())())'
    for source_cls in [*ENCODINGS, PointerTree]:
        source = source_cls.from_bp(expected)
        sources = [source]
        if source_cls is not PointerTree:
            sources.append(source.view())
        for source in sources:
            result = target(source)
            assert type(result) is target
            assert topology(result) == expected
            assert result.root != source.root
    assert topology(target.from_bp('11100100')) == expected
    with pytest.raises(TypeError):
        target([2, 1, 0, 0])
    with pytest.raises(ValueError):
        target('()()')


def test_mutable_pointer_handles_and_snapshots():
    tree = PointerTree()
    root = tree.root
    assert root.id == 0 and topology(tree) == '()'
    first_id = tree.add_node(parent_id=0)
    first = tree.child(root, 0)
    assert first.id == first_id == 1
    copies = [cls(tree) for cls in [*ENCODINGS, PointerTree]]
    snapshots = [tree.to_louds(), tree.to_bp(), tree.to_dfuds()]
    for i in range(2, 1002):
        assert tree.add_node(0) == i
    leaf_id = tree.add_node(first_id)
    assert tree.child(first, 0).id == leaf_id
    assert tree.parent(tree.child(first, 0)) == first
    assert tree.degree(root) == 1001
    assert tree.next_sibling(first).id == 2
    for copy in copies + snapshots:
        assert topology(copy) == '(())'
    for invalid in [-1, len(tree), 100000]:
        before = topology(tree)
        with pytest.raises(IndexError):
            tree.add_node(invalid)
        assert topology(tree) == before
    for invalid in ['0', 1.5, root]:
        with pytest.raises(TypeError):
            tree.add_node(invalid)
    del tree
    gc.collect()
    assert root.id == 0 and first.id == 1

@pytest.mark.parametrize('cls', ENCODINGS)
@pytest.mark.parametrize('text', [
    '()', '(()())', '((())())', '(((()()))(()))',
    '(' * 32 + ')' * 32, '(' * 33 + ')' * 33,
    '(' + '()' * 255 + ')', '(' + '()' * 256 + ')',
])
def test_native_encoding_strings_and_slices(cls, text):
    from helpers import native_parentheses
    native = native_parentheses(text, cls)
    def displayed(start=0, count=None):
        result = native[start:] if count is None else native[start:start + count]
        return ('(' if cls is LoudsTree and start == 0 and result else '') + result
    expected = displayed()
    tree = cls.from_bp(text)
    view = tree.view()
    del tree
    gc.collect()
    for source in [cls.from_bp(text), view]:
        assert source.parentheses() == expected
        assert str(source) == expected
        for start in [0, 1, 31, 63, 64, 65, len(expected), len(expected) + 1, 2**63]:
            assert source.parentheses(start) == displayed(start)
            for count in [0, 1, 2, 63, 64, 65, 2**63]:
                assert source.parentheses(start, count) == displayed(start, count)
        assert source.to_bp().parentheses() == text
        assert PointerTree(source).parentheses() == text
        with pytest.raises(TypeError):
            source.parentheses(-1)
        with pytest.raises(TypeError):
            source.parentheses(0, -1)


def test_louds_balanced_display_preserves_bfs_topology():
    # Balanced LOUDS text is not canonical BP topology.
    tree = LoudsTree.from_bp('((())())')
    assert tree.parentheses() == '((()()))'
    assert tree.to_bp().parentheses() == '((())())'
    assert tree.parentheses(0, 0) == ''
    assert tree.parentheses(0, 1) == '(('
    assert tree.parentheses(1, 1) == '('
    for size in (1, 2, 33, 257):
        for text in ('(' * size + ')' * size, '(' + '()' * (size - 1) + ')'):
            shown = str(LoudsTree.from_bp(text))
            assert len(shown) == 2 * size
            excess = 0
            for ch in shown:
                excess += 1 if ch == '(' else -1
                assert excess >= 0
            assert excess == 0
