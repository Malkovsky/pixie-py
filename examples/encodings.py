"""Construct, convert, inspect and visualize the same topology in each encoding."""
from pixie import BPTree, DFUDSTree, LoudsTree, PointerTree, TreeTraversalContext

pointer = PointerTree("((())())")
for tree in (pointer.to_louds(), pointer.to_bp(), pointer.to_dfuds()):
    assert tree.to_bp().parentheses() == '((())())'
    print(type(tree).__name__, tree.to_dot())
    result = TreeTraversalContext(tree).fetch(tree.root, max_bits=64)
    assert len(result) == 4
    print(result.to_dot())

assert BPTree.from_bp('110100').parentheses() == '(()())'
assert DFUDSTree.from_bp('(()())').parentheses() == '(()))'
assert LoudsTree.from_bp('(()())').parentheses() == '())(('
# In a notebook, display tree.visualize(). Rendering requires Graphviz.
