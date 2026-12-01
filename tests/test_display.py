"""DOT, text, and Graphviz visualization for Tree, TreePart, and TreeBuilder."""
import types

import pytest
import pixie


def test_default_and_explicit_graph_limits(monkeypatch):
    builder = pixie.TreeBuilder()
    for _ in range(100):
        builder.add_node(0)
    targets = [builder] + [builder.build(enc)[0] for enc in ("bp", "dfuds", "louds", "fc")]
    for target in targets:
        dot = target.to_dot()
        assert sum(line.strip().startswith("n") and "[label=" in line for line in dot.splitlines()) == 50
        assert dot.count('label="..."') == 1
        assert "n0 -> omitted_0;" in dot
        assert 'label="..."' not in target.to_dot(max_nodes=101)
        monkeypatch.setitem(
            pixie.__dict__["__builtins__"] if False else __import__("sys").modules,
            "graphviz",
            types.SimpleNamespace(Source=lambda text: text),
        )
        assert target.visualize() == dot
        assert target.visualize(max_nodes=101) == target.to_dot(max_nodes=101)


def test_tree_part_dot_and_text():
    tree = pixie.Tree.from_bp("((()())(()))")
    louds, _ = tree.convert("louds")
    part = louds.traversal_context().scan(louds.root)
    assert part is not None
    dot = part.to_dot()
    assert "digraph tree {" in dot
    assert part.to_text()


def test_complete_tree_does_not_materialize_wide_child_list():
    class WideTree:
        root = 0
        calls = 0

        def degree(self, node):
            return 1_000_000 if node == 0 else 0

        def child(self, node, index):
            self.calls += 1
            return index + 1

        def children(self, node):
            raise AssertionError("must not materialize children")

    tree = WideTree()
    assert 'label="..."' in pixie.to_dot(tree)
    assert tree.calls <= 50
