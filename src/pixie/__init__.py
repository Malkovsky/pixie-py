"""Succinct trees, decision forests and static RMQ bindings for Pixie."""
from . import _core
from ._core import (
    NavigationContext,
    NavigationIndex,
    Permutation,
    RMQ,
    Tree,
    TreeBuilder,
    TreePart,
    core_revision,
)
from .visualization import (
    _builder_summary,
    _part_summary,
    _tree_repr_pretty,
    _tree_summary,
    to_dot,
    visualize,
)

Tree.__str__ = _tree_summary
Tree._repr_pretty_ = _tree_repr_pretty
Tree.visualize = visualize
TreePart.to_dot = to_dot
TreePart.visualize = visualize
TreePart.__repr__ = _part_summary
TreePart.__str__ = _part_summary
TreePart._repr_pretty_ = _tree_repr_pretty
TreeBuilder.to_dot = to_dot
TreeBuilder.visualize = visualize
TreeBuilder.__repr__ = _builder_summary
TreeBuilder.__str__ = _builder_summary

__all__ = [
    "NavigationContext",
    "NavigationIndex",
    "Permutation",
    "RMQ",
    "Tree",
    "TreeBuilder",
    "TreePart",
    "core_revision",
    "to_dot",
    "visualize",
]

if hasattr(_core, "DecisionForest"):
    from ._core import DecisionForest
    from . import _forest

    DecisionForest.load = staticmethod(_forest.load)
    DecisionForest.from_model = staticmethod(_forest.from_model)
    DecisionForest.validate_input = _forest.validate_input
    DecisionForest.predict_per_tree = _forest.predict_per_tree
    DecisionForest._predict = _forest._predict
    __all__.append("DecisionForest")

# Nanobind formats signatures and argument errors from each type's module.
# Keep the compiled extension an implementation detail.
for _name in __all__:
    _value = globals()[_name]
    if isinstance(_value, type):
        _value.__module__ = __name__
del _name, _value
