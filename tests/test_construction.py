from helpers import from_children, topology
import gc
import random

import pytest

from pixie import LoudsTree, PointerTree, to_dot


@pytest.mark.parametrize('cls', [PointerTree, LoudsTree])
@pytest.mark.parametrize('text,expected', [
    ('(()())', '(()())'), ('110100', '(()())'), ('()', '()'), ('10', '()'),
    ('((())())', '((())())'), ('111000', '((()))'),
])
def test_bp(cls, text, expected):
    tree = cls.from_bp(text)
    assert topology(tree) == expected
    assert len(tree) == len(expected) // 2


@pytest.mark.parametrize('cls', [PointerTree, LoudsTree])
@pytest.mark.parametrize('text', ['', '(', ')(', '())', '()()', '1010', '110',
                                  '0110', '11x00', '(10)', ' ()', '()\n'])
def test_bad_bp(cls, text):
    with pytest.raises(ValueError):
        cls.from_bp(text)


@pytest.mark.parametrize('children', [[], [[1]], [[-1]], [[0]], [[1, 1], []],
                                      [[], []], [[], [2], [1]], [[1], [2], [1]]])
def test_bad_children(children):
    with pytest.raises(TypeError):
        PointerTree(children)


def test_pointer_navigation_and_ownership():
    children = [[2, 1], [3], [], []]
    tree = from_children(children)
    children[0].clear()
    root = tree.root
    left, right = tree.children(root)
    assert [left.id, right.id] == [1, 2]
    assert tree.parent(root) == root
    assert tree.parent(left) == root
    assert tree.next_sibling(left) == right
    assert tree.next_sibling(right) is None
    assert tree.next_sibling(root) is None
    assert tree.is_root(root) and tree.is_leaf(left)
    assert tree.child(root, 1) == right
    assert tree.degree(right) == 1
    for i in [-1, 2]:
        with pytest.raises(IndexError):
            tree.child(root, i)
    other = PointerTree()
    for operation in [tree.degree, tree.is_leaf, tree.is_root, tree.parent,
                      tree.children, tree.next_sibling]:
        with pytest.raises(ValueError):
            operation(other.root)
    with pytest.raises(ValueError):
        tree.child(other.root, 0)
    assert root != other.root
    assert 'n0 -> n1' in to_dot(tree)
    succinct = tree.to_louds()
    del tree
    gc.collect()
    assert left.id == 1
    assert topology(succinct) == '(()(()))'
    assert [n.id for n in succinct.children(succinct.root)] == [1, 2]
    with pytest.raises(TypeError):
        succinct.degree(root)


def test_random_conversion():
    rng = random.Random(17)
    for n in [1, 2, 31, 65, 300]:
        children = [[] for _ in range(n)]
        for child in range(1, n):
            children[rng.randrange(child)].append(child)
        def bp(node):
            return '(' + ''.join(bp(c) for c in children[node]) + ')'
        expected = bp(0)
        pointer = from_children(children)
        assert topology(pointer) == expected
        assert topology(pointer.to_louds()) == expected
        assert topology(LoudsTree.from_bp(expected)) == expected
        assert PointerTree.from_bp(expected).parentheses() == expected


def test_deep_bp_without_recursion():
    text = '(' * 3000 + ')' * 3000
    assert PointerTree.from_bp(text).parentheses() == text
    assert topology(LoudsTree.from_bp(text)) == text


@pytest.mark.parametrize('cls_name', ['BPTree', 'DFUDSTree', 'LoudsTree'])
def test_native_constructor_roundtrip_and_order(cls_name):
    import pixie
    from helpers import native_parentheses
    cls = getattr(pixie, cls_name)
    rng = random.Random(627)
    texts = ['()', '(()())', '((())())', '(((()))(()))',
             '(' * 1200 + ')' * 1200]
    for n in (32, 33, 64, 65, 257):
        pointer = PointerTree()
        for child in range(1, n):
            pointer.add_node(rng.randrange(child))
        texts.append(pointer.parentheses())
    for text in texts:
        native = native_parentheses(text, cls)
        for encoded in (native, native.translate(str.maketrans('()', '10'))):
            tree = cls(encoded)
            assert topology(tree) == text
            assert topology(cls(str(tree))) == text
            assert topology(cls(str(tree).translate(str.maketrans('()', '10')))) == text
            assert tree.view().parentheses() == tree.parentheses()
            assert topology(cls.from_bp(text)) == text


def test_native_is_not_guessed_as_bp():
    from pixie import BPTree, DFUDSTree
    # LOUDS display for a root with two leaves is BP for a three-node chain.
    assert topology(LoudsTree('111000')) == '(()())'
    assert topology(LoudsTree.from_bp('111000')) == '((()))'
    assert topology(BPTree('111000')) == '((()))'
    assert topology(DFUDSTree('11000')) == '(()())'
    with pytest.raises(ValueError, match='DFUDS'):
        DFUDSTree('111000')


@pytest.mark.parametrize('cls_name', ['BPTree', 'DFUDSTree', 'LoudsTree'])
@pytest.mark.parametrize('text', ['', '(', ')(', '()()', '001', '111',
                                  '11x00', '(10)', ' 0', '0\n'])
def test_native_rejection_has_hint_and_valid_example(cls_name, text):
    import pixie
    cls = getattr(pixie, cls_name)
    with pytest.raises(ValueError) as error:
        cls(text)
    message = str(error.value)
    encoding = {'BPTree': 'BP', 'DFUDSTree': 'DFUDS', 'LoudsTree': 'LOUDS'}[cls_name]
    assert encoding in message
    assert 'Example:' in message
    example = '110100' if cls_name == 'BPTree' else '11000'
    assert example in message
    assert topology(cls(example)) == '(()())'
    if cls_name != 'BPTree':
        assert 'from_bp' in message


@pytest.mark.parametrize('cls_name', ['PointerTree', 'BPTree', 'DFUDSTree', 'LoudsTree'])
def test_explicit_bp_rejection_has_hint_and_example(cls_name):
    import pixie
    cls = getattr(pixie, cls_name)
    with pytest.raises(ValueError, match='Expected BP:.*Example:'):
        cls.from_bp('1010')
    assert topology(cls.from_bp('110100')) == '(()())'
