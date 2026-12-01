"""Append-only TreeBuilder construction, navigation, and succinct build."""
import pytest
from pixie import Tree, TreeBuilder


ENCODINGS = ["bp", "dfuds", "louds", "fc"]


def test_default_root_zero_and_navigation():
    b = TreeBuilder()
    assert len(b) == 1
    assert b.root == 0
    assert b.parent(0) is None
    assert b.degree(0) == 0
    assert b.children(0) == []

    c1 = b.add_node(0)
    c2 = b.add_node(0)
    g1 = b.add_node(c1)
    assert (c1, c2, g1) == (1, 2, 3)
    assert len(b) == 4
    assert b.degree(0) == 2
    assert b.child(0, 0) == 1
    assert b.child(0, 1) == 2
    assert b.children(0) == [1, 2]
    assert b.parent(g1) == c1

    for encoding in ENCODINGS:
        tree, perm = b.build(encoding)
        exposed = tree.with_permutation(perm)
        assert exposed.encoding == encoding
        assert len(exposed) == 4
        assert exposed.root == 0
        assert exposed.children(0) == [1, 2]
        assert exposed.children(1) == [3]
        assert exposed.path(3, 2) == [3, 1, 0, 2]


def test_empty_builder_and_explicit_root():
    empty = TreeBuilder(root=None)
    assert len(empty) == 0
    assert empty.root is None
    tree, perm = empty.build("bp")
    assert len(tree) == 0
    assert tree.root is None
    assert len(perm) == 0

    root_id = empty.add_node(None, 2)
    assert root_id == 2
    assert empty.root == 2
    assert empty.add_node(2) == 0
    assert empty.add_node(2) == 1
    tree, perm = empty.build("fc")
    exposed = tree.with_permutation(perm)
    assert exposed.root == 2
    assert exposed.children(2) == [0, 1]


def test_custom_root_constructor_parameter():
    b = TreeBuilder(root=3)
    assert b.root == 3
    assert b.add_node(3, 0) == 0
    assert b.add_node(3, 1) == 1
    assert b.add_node(0, 2) == 2
    tree, perm = b.build("bp")
    exposed = tree.with_permutation(perm)
    assert exposed.root == 3
    assert exposed.path(2, 1) == [2, 0, 3, 1]


def test_builder_validation_errors():
    b = TreeBuilder(root=5)
    with pytest.raises(ValueError):
        b.build("bp")  # ID 5 is not dense in [0, 1)
    with pytest.raises(ValueError):
        b.add_node(None)  # already has a root
    with pytest.raises(ValueError):
        b.add_node(5, 5)  # duplicate ID
    with pytest.raises(IndexError):
        b.add_node(99)  # missing parent
    with pytest.raises(IndexError):
        b.child(5, 0)  # out of range
    with pytest.raises(TypeError):
        TreeBuilder(root=True)
    with pytest.raises(TypeError):
        b.add_node(True)
