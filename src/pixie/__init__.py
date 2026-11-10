"""Owning succinct trees and bounded traversal for interactive exploration."""
from ._core import (
    _Tree, RMQ, LoudsTree, BPTree, DFUDSTree, Node, TreeView, NodeView, RootNavigationIndex,
    TreeTraversalContext, DecodedTree, PointerTree, PointerNode, core_revision,
)
from .visualization import to_dot, visualize

__all__ = [
    "RMQ", "LoudsTree", "BPTree", "DFUDSTree", "Node", "PointerTree", "PointerNode", "TreeView", "NodeView", "RootNavigationIndex",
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
