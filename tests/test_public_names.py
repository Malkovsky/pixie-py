"""Public type names must agree across imports, help, and argument errors."""
import pytest
import pixie
from pixie import _core


def test_public_classes_keep_native_identity_and_public_names():
    for name in pixie.__all__:
        cls = getattr(pixie, name)
        if not isinstance(cls, type):
            continue
        assert cls is getattr(_core, name)
        assert cls.__module__ == 'pixie'
        assert repr(cls) == f"<class 'pixie.{name}'>"
        for member in dir(cls):
            doc = getattr(getattr(cls, member), '__doc__', None)
            if doc:
                assert 'pixie._core' not in doc, (name, member)
    assert pixie._Tree is _core._Tree
    assert pixie._Tree.__module__ == 'pixie'


def test_node_signatures_and_type_errors_use_public_names():
    tree = pixie.LoudsTree('0')
    assert type(tree.root) is pixie.Node
    assert repr(tree.root).startswith('<pixie.Node ')
    signature = tree.child.__doc__.splitlines()[0]
    assert 'node: pixie.Node' in signature
    assert '-> pixie.Node' in signature
    with pytest.raises(TypeError) as error:
        tree.child(123, 0)
    assert 'pixie.Node' in str(error.value)
    assert 'pixie._core' not in str(error.value)
