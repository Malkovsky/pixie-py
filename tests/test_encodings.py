"""String encoding constructors (from_bp/from_dfuds/from_louds) and renderers (to_bp/to_dfuds/to_louds)."""
import pytest
from pixie import Permutation, Tree


ENCODINGS = ["bp", "dfuds", "louds", "fc"]


def test_from_encoding_round_trip_and_alphabets():
    bp = Tree.from_bp("((())())")
    assert bp.encoding == "bp"
    assert len(bp) == 4
    assert bp.to_bp() == "((())())"
    assert Tree.from_bp("11100100").to_bp() == "((())())"

    dfuds = Tree.from_dfuds("(()()))")
    assert dfuds.encoding == "dfuds"
    assert len(dfuds) == 4
    assert dfuds.to_bp() == "((())())"
    assert dfuds.to_dfuds() == "(()()))"
    assert Tree.from_dfuds("1101000").to_dfuds() == "(()()))"

    louds_raw = Tree.from_louds("(()()))")
    louds_prefixed = Tree.from_louds("((()()))")
    assert louds_raw.encoding == "louds"
    assert len(louds_raw) == 4
    assert louds_raw.to_bp() == "((())())"
    assert louds_prefixed.to_bp() == "((())())"
    assert louds_raw.to_louds() == "((()()))"
    assert Tree.from_louds("1101000").to_louds() == "((()()))"
    assert Tree.from_louds("11101000").to_louds() == "((()()))"


def test_empty_encoding_strings():
    for fn, enc in [
        (Tree.from_bp, "bp"),
        (Tree.from_dfuds, "dfuds"),
        (Tree.from_louds, "louds"),
    ]:
        t = fn("")
        assert t.encoding == enc
        assert len(t) == 0
        assert t.root is None
        assert t.to_bp() == ""
        assert t.to_dfuds() == ""
        assert t.to_louds() == ""
        assert t.to_bp(verbose=True) == ""
        assert t.to_dfuds(verbose=True) == ""
        assert t.to_louds(verbose=True) == ""


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_on_demand_conversion_and_slicing(encoding):
    tree, _ = Tree.from_json({"parents": [3, 3, 0]}, to=encoding)
    assert tree.to_bp() == "((())())"
    assert tree.to_bp(1, 4) == "(())"
    assert tree.to_bp(100) == ""

    assert tree.to_dfuds() == "(()()))"
    assert tree.to_dfuds(2, 3) == ")()"
    assert tree.to_dfuds(100) == ""

    assert tree.to_louds() == "((()()))"
    assert tree.to_louds(0, 3) == "((()"
    assert tree.to_louds(1, 3) == "()("
    assert tree.to_louds(0, 0) == ""
    assert tree.to_louds(100) == ""


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_verbose_uses_attached_permutation(encoding):
    tree, perm = Tree.from_json({"parents": [3, 3, 0]}, to=encoding)
    exposed = tree.with_permutation(perm)

    bp_diag = exposed.to_bp(verbose=True)
    assert bp_diag.splitlines()[-1].split() == ["3", "0", "2", "1"]

    dfuds_diag = exposed.to_dfuds(verbose=True)
    assert dfuds_diag.splitlines()[-1].split() == ["3", "0", "2", "1"]

    louds_diag = exposed.to_louds(verbose=True)
    assert louds_diag == "\n".join(["3", "|-- 0", "|   `-- 2", "`-- 1"])

    assert "..." in exposed.to_bp(verbose=True, max_nodes=2)
    assert exposed.to_dfuds(verbose=True, max_nodes=2).splitlines()[-1].split() == ["3", "0"]
    assert "..." in exposed.to_dfuds(verbose=True, max_nodes=1)
    assert "..." in exposed.to_louds(verbose=True, max_nodes=2)

    with pytest.raises(ValueError):
        exposed.to_bp(verbose=True, max_nodes=0)
    with pytest.raises(ValueError):
        exposed.to_dfuds(verbose=True, max_nodes=0)
    with pytest.raises(ValueError):
        exposed.to_louds(verbose=True, max_nodes=0)


@pytest.mark.parametrize("bad", ["(", "(()", "()()", "(1)", "abc", ")"])
def test_invalid_bp_rejected(bad):
    with pytest.raises(ValueError):
        Tree.from_bp(bad)


@pytest.mark.parametrize("bad", ["(", "(()", "()", "))", "(1)", "abc"])
def test_invalid_dfuds_rejected(bad):
    with pytest.raises(ValueError):
        Tree.from_dfuds(bad)


@pytest.mark.parametrize("bad", ["(", "(()", "))", ")(()", "(1)", "abc"])
def test_invalid_louds_rejected(bad):
    with pytest.raises(ValueError):
        Tree.from_louds(bad)
