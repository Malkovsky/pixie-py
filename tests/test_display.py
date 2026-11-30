"""Notebook display, optional rendering, and bounded topology output."""
import sys
import types

import pytest
import pixie


@pytest.fixture(params=[pixie.LoudsTree, pixie.BPTree, pixie.DFUDSTree, pixie.PointerTree])
def targets(request):
    tree = request.param.from_bp('(()())')
    if request.param is pixie.PointerTree:
        return [tree]
    return [tree, tree.view(), pixie.RootNavigationIndex(tree),
            pixie.TreeTraversalContext(tree).fetch(tree.root)]


def test_missing_graphviz_falls_back_to_text(targets, monkeypatch):
    monkeypatch.setitem(sys.modules, 'graphviz', None)
    for tree in targets:
        assert tree._repr_mimebundle_() == {'text/plain': repr(tree)}
        if hasattr(tree, 'parentheses'):
            assert repr(tree) == tree.parentheses()
        assert tree._repr_mimebundle_(exclude=['text/plain']) == {}


@pytest.mark.parametrize('failure', [None, 'missing', 'failed'])
def test_svg_display_and_render_failures(targets, monkeypatch, failure):
    class Missing(RuntimeError):
        pass

    class Failed(RuntimeError):
        pass

    calls = []

    class Source:
        def __init__(self, source):
            self.source = source

        def pipe(self, *, format, encoding):
            calls.append(self.source)
            assert (format, encoding) == ('svg', 'utf-8')
            if failure:
                raise Missing() if failure == 'missing' else Failed()
            return '<svg/>'

    monkeypatch.setitem(sys.modules, 'graphviz', types.SimpleNamespace(
        Source=Source, ExecutableNotFound=Missing, CalledProcessError=Failed))
    for tree in targets:
        expected = {'text/plain': repr(tree)}
        if failure is None:
            expected['image/svg+xml'] = '<svg/>'
        assert tree._repr_mimebundle_() == expected
        count = len(calls)
        assert tree._repr_mimebundle_(include=['text/plain']) == {'text/plain': repr(tree)}
        assert tree._repr_mimebundle_(exclude=['image/svg+xml']) == {'text/plain': repr(tree)}
        assert len(calls) == count


def test_default_and_explicit_graph_limits(monkeypatch):
    tree = pixie.PointerTree()
    for _ in range(100):
        tree.add_node(0)
    for target in [tree, tree.to_louds(), tree.to_bp(), tree.to_dfuds()]:
        dot = target.to_dot()
        assert sum(line.strip().startswith('n') and '[label=' in line for line in dot.splitlines()) == 50
        assert dot.count('label="..."') == 1
        assert 'n0 -> omitted_0;' in dot
        assert 'label="..."' not in target.to_dot(max_nodes=101)
        monkeypatch.setitem(sys.modules, 'graphviz', types.SimpleNamespace(Source=lambda text: text))
        assert target.visualize() == dot
        assert target.visualize(max_nodes=101) == target.to_dot(max_nodes=101)


def test_complete_tree_does_not_materialize_wide_child_list():
    class WideTree:
        root = types.SimpleNamespace(id=0)
        calls = 0

        def degree(self, node):
            return 1_000_000 if node.id == 0 else 0

        def child(self, node, index):
            self.calls += 1
            return types.SimpleNamespace(id=index + 1)

        def children(self, node):
            raise AssertionError('must not materialize children')

    tree = WideTree()
    assert 'label="..."' in pixie.to_dot(tree)
    assert tree.calls <= 50


@pytest.mark.parametrize('cls', [pixie.LoudsTree, pixie.PointerTree])
def test_verbose_parentheses(cls):
    tree = cls.from_bp('((())())')
    targets = [tree] if cls is pixie.PointerTree else [tree, tree.view()]
    for target in targets:
        root = target.root
        left, right = target.children(root)
        grandchild = target.child(left, 0)
        expected = (
            f'{root.id}\n'
            f'|-- {left.id}\n|   `-- {grandchild.id}\n`-- {right.id}'
        )
        assert target.parentheses(verbose=True) == expected
        assert target.parentheses(verbose=True, max_nodes=1) == (
            f'{root.id}\n`-- ...'
        )
        assert target.parentheses(verbose=True, max_nodes=3) == (
            f'{root.id}\n'
            f'|-- {left.id}\n|   `-- ...\n`-- {right.id}'
        )
        assert target.parentheses(verbose=False) == target.parentheses()
        with pytest.raises(ValueError):
            target.parentheses(verbose=True, max_nodes=0)
        if cls is not pixie.PointerTree:
            assert target.parentheses(1, 2, verbose=True) == expected
    leaf = cls.from_bp('()')
    assert leaf.parentheses(verbose=True) == '0'


@pytest.mark.parametrize('cls, diagram', [
    (pixie.BPTree, "┌─────────────┐\n│ ┌─────┐ ┌─┐ │\n│ │ ┌─┐ │ │ │ │\n( ( ( ) ) ( ) )\n0 1 2     3"),
    (pixie.DFUDSTree, "┌───────────┐\n│     ┌───┐ │\n│     │   │ │\n( ( ) ( ) ) )\n    0   1 2 3"),
])
def test_bracket_parentheses(cls, diagram):
    tree = cls.from_bp('((())())')
    for source in [tree, tree.view()]:
        assert source.parentheses(verbose=True) == diagram
        assert source.parentheses(1, 2, verbose=True) == diagram
        assert source.parentheses(verbose=False) == str(source)
        with pytest.raises(ValueError):
            source.parentheses(verbose=True, max_nodes=0)
    leaf = cls.from_bp('()')
    expected = '┌─┐\n( )\n0' if cls is pixie.BPTree else '│\n)\n0'
    assert leaf.parentheses(verbose=True) == expected


@pytest.mark.parametrize('cls', [pixie.BPTree, pixie.DFUDSTree])
def test_bracket_labels_with_two_digit_ids(cls):
    children = [[1, 7, 13, 17], [2, 3, 5], [], [4], [], [6], [],
                [8, 9, 11], [], [10], [], [12], [], [14, 15], [],
                [16], [], [18, 19], [], []]
    def bp(node):
        return '(' + ''.join(bp(child) for child in children[node]) + ')'
    tree = cls.from_bp(bp(0))
    lines = tree.parentheses(verbose=True).splitlines()
    encoding, labels = lines[-2:]
    assert encoding.replace(' ', '') == tree.parentheses()
    assert [int(label) for label in labels.split()] == list(range(20))
    # Each three-column field has a two-character right-aligned label.
    positions = [i for i, c in enumerate(tree.parentheses())
                 if c == (')' if cls is pixie.DFUDSTree else '(')]
    for node, position in enumerate(positions):
        assert labels[3 * position:3 * position + 2] == str(node).rjust(2)
        assert encoding[3 * position + 1] == (')' if cls is pixie.DFUDSTree else '(')
    partial = tree.parentheses(verbose=True, max_nodes=5).splitlines()
    assert partial[0].lstrip().startswith('┌')
    assert [int(label) for label in partial[-1].split()] == list(range(5))
    assert '...' in partial[-2]
    assert tree.view().parentheses(verbose=True) == tree.parentheses(verbose=True)


@pytest.mark.parametrize('cls', [pixie.BPTree, pixie.DFUDSTree])
def test_bracket_wide_and_deep_truncation(cls):
    for text in ['(' + '()' * 200 + ')', '(' * 200 + ')' * 200]:
        tree = cls.from_bp(text)
        lines = tree.parentheses(verbose=True, max_nodes=5).splitlines()
        assert '...' in lines[-2]
        assert lines[-1].split() == ['0', '1', '2', '3', '4']
        assert len(lines[-2]) < 100


def test_artifact_tree_notebook_text(tmp_path):
    tree, permutation = pixie.Tree.from_json({"parents": [2, 2]})
    tree.save(tmp_path / "tree.px")
    loaded = pixie.Tree.load(tmp_path / "tree.px", permutation=permutation)
    output = []
    loaded._repr_pretty_(types.SimpleNamespace(text=output.append), False)
    assert output == [" 2\n┌┴─┐\n0  1"]


def test_artifact_tree_visualize(monkeypatch):
    monkeypatch.setitem(sys.modules, 'graphviz', types.SimpleNamespace(Source=lambda text: text))
    tree, mapping = pixie.Tree.from_json({'parents': [2, 2]})
    tree = tree.with_permutation(mapping)
    assert tree.visualize() == tree.to_dot()
    assert tree.visualize(max_nodes=1) == tree.to_dot(max_nodes=1)


def test_scan_visualizes_incomplete_nodes_and_forest_roots(monkeypatch):
    # Root 2 has one leaf and one branch whose children span two forest units.
    rows = [[], [*range(3, 303)], [0, 1]] + [[] for _ in range(300)]
    tree, ids = pixie.Tree.from_json({"children": rows}, to="fc")
    ctx = tree.with_permutation(ids).traversal_context()
    part = ctx.scan(2)
    dot = part.to_dot()
    assert 'n1 [label="1", style=dashed, color="red"' in dot
    assert 'n0 [label="0"];' in dot
    assert 'n2 -> n1;' in dot
    assert '...' not in dot
    assert 'label="..."' in part.to_dot(max_nodes=1)

    forest = ctx.scan(3)
    assert len(forest.roots) > 2
    bounded = forest.to_dot(max_nodes=2)
    for root in forest.roots[:2]:
        assert f'n{root} [label="{root}"];' in bounded
    assert 'omitted_roots' in bounded and ' -> ' not in bounded
    monkeypatch.setitem(sys.modules, 'graphviz', None)
    output = []
    part._repr_pretty_(types.SimpleNamespace(text=output.append), False)
    assert output == [part.to_text()]
    assert str(part) == "TreePart(encoding='fc', size=3, roots=1, id_bounds=(0, 2))"
    assert not hasattr(part, "_repr_mimebundle_")


def test_part_text_marks_boundaries_and_omissions():
    rows = [[], list(range(3, 303)), [0, 1]] + [[] for _ in range(300)]
    tree, ids = pixie.Tree.from_json({"children": rows}, to="fc")
    reader = tree.with_permutation(ids).traversal_context()
    part = reader.scan(2)
    assert part.to_text().splitlines()[-1] == "0  1*"
    assert part.to_text(root=1) == "1*"
    assert part.to_text(root=0) == "0"
    assert part.to_text(max_nodes=1).splitlines()[-1] == "..."
    with pytest.raises(IndexError):
        part.to_text(root=3)
    with pytest.raises(ValueError):
        part.to_text(max_nodes=0)

    forest = reader.scan(3)
    a, b = forest.roots[:2]
    assert forest.to_text(max_nodes=2) == f"{a}  {b}  ..."
    assert forest.to_text(root=b) == str(b)


@pytest.mark.parametrize("encoding", ["bp", "dfuds", "louds", "fc"])
def test_complete_part_text_matches_tree(encoding):
    native, perm = pixie.Tree.from_json({"parents": [3, 3, 0]}, to=encoding)
    tree = native.with_permutation(perm)
    part = tree.traversal_context().scan(tree.root)
    for root in (None, 0, 2):
        for limit in (1, 3, 50):
            assert part.to_text(root=root, max_nodes=limit) == tree.to_text(
                root=root, max_nodes=limit)
