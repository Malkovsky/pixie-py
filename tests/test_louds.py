from helpers import from_degrees
import gc
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from pixie import LoudsTree, Node, TreeView


def check_tree(tree, degrees):
    nodes = [tree.root]
    parents = [0]
    offset = 1
    for node_id, degree in enumerate(degrees):
        node = nodes[node_id]
        assert node.id == node_id
        assert tree.degree(node) == degree
        assert tree.is_leaf(node) == (degree == 0)
        assert tree.is_root(node) == (node_id == 0)
        children = tree.children(node)
        assert [child.id for child in children] == list(range(offset, offset + degree))
        for i, child in enumerate(children):
            assert tree.child(node, i) == child
            expected = children[i + 1] if i + 1 < degree else None
            assert tree.next_sibling(child) == expected
        nodes.extend(children)
        parents.extend([node_id] * degree)
        offset += degree
    assert len(tree) == len(nodes) == len(degrees)
    assert tree.next_sibling(tree.root) is None
    for node, parent in zip(nodes, parents):
        assert tree.parent(node) == nodes[parent]


@pytest.mark.parametrize("degrees", [[0], [2, 1, 0, 0], [1] * 150 + [0], [150] + [0] * 150])
def test_shapes(degrees):
    tree = from_degrees(degrees)
    check_tree(tree, degrees)
    check_tree(tree.view(), degrees)


def test_random_topologies():
    rng = random.Random(41)
    for size in [2, 31, 32, 33, 64, 65, 300, 1000]:
        children = [[] for _ in range(size)]
        for node in range(1, size):
            children[rng.randrange(node)].append(node)
        bfs = [0]
        for node in bfs:
            bfs.extend(children[node])
        degrees = [len(children[node]) for node in bfs]
        check_tree(from_degrees(degrees), degrees)


@pytest.mark.parametrize("degrees", [[], [-1], [1], [0, 0], [2, 0], [1, 0, 0], [2**63 - 1]])
def test_invalid_topologies(degrees):
    with pytest.raises(TypeError):
        LoudsTree(degrees)


def test_retained_view_and_handles():
    degrees = [2, 1, 0, 0]
    tree = from_degrees(degrees)
    node = tree.child(tree.root, 0)
    view = tree.view()
    derived = view.view()
    del tree, view
    gc.collect()
    assert derived.degree(node) == 1
    check_tree(derived, degrees)
    del derived
    gc.collect()
    assert node.id == 1


def test_input_is_copied():
    degrees = [2, 0, 0]
    tree = from_degrees(degrees)
    degrees[:] = [0]
    check_tree(tree, [2, 0, 0])


def test_checked_boundaries():
    tree = from_degrees([1, 0])
    for target in [tree, tree.view()]:
        with pytest.raises(ValueError, match="another tree"):
            target.degree(from_degrees([0]).root)
        for index in [-1, 1]:
            with pytest.raises(IndexError):
                target.child(target.root, index)
        with pytest.raises(IndexError):
            target.child(target.child(target.root, 0), 0)
    with pytest.raises(TypeError):
        Node()
    with pytest.raises(TypeError):
        TreeView()
    with pytest.raises(AttributeError):
        tree.root.id = 10


def test_shared_reads_from_python_threads():
    view = from_degrees([100] + [0] * 100).view()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: sum(n.id for n in view.children(view.root)), range(100)))
    assert results == [5050] * 100
