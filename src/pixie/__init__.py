"""Owning succinct trees and bounded traversal for interactive exploration."""
from ._core import (
    Tree, NavigationContext, NavigationIndex, TreePart, Permutation, _Tree, RMQ, LoudsTree, BPTree, DFUDSTree, Node, TreeView, NodeView, RootNavigationIndex,
    TreeTraversalContext, DecodedTree, PointerTree, PointerNode, core_revision,
)
from .visualization import _part_summary, _tree_repr_pretty, _tree_summary, to_dot, visualize

Tree.__str__ = _tree_summary
Tree._repr_pretty_ = _tree_repr_pretty
Tree.visualize = visualize
TreePart.to_dot = to_dot
TreePart.visualize = visualize
TreePart.__repr__ = _part_summary
TreePart.__str__ = _part_summary
TreePart._repr_pretty_ = _tree_repr_pretty

__all__ = [
    "Tree", "NavigationContext", "NavigationIndex", "TreePart", "Permutation", "RMQ", "LoudsTree", "BPTree", "DFUDSTree", "Node", "PointerTree", "PointerNode", "TreeView", "NodeView", "RootNavigationIndex",
    "TreeTraversalContext", "DecodedTree", "core_revision", "to_dot", "visualize",
]

# Nanobind formats signatures and argument errors from each type's module.
# Keep the extension an implementation detail, including the shared stub base.
_Tree.__module__ = __name__
for _name in __all__:
    _value = globals()[_name]
    if isinstance(_value, type):
        _value.__module__ = __name__
del _name, _value
