"""Small hand-authored exports with direct leaf and raw-margin oracles."""
import json
from pathlib import Path

import numpy as np
import pytest

import pixie

if not hasattr(pixie, "DecisionForest"):
    pytest.skip("core pin predates DecisionForest", allow_module_level=True)
Forest = pixie.DecisionForest

LIGHTGBM = """tree
version=v4
num_class=2
num_tree_per_iteration=2
max_feature_idx=1
feature_names=x y
objective=multiclass num_class:2

Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=1
decision_type=10
left_child=-1
right_child=-2
leaf_value=3 7
shrinkage=0.1

Tree=1
num_leaves=2
num_cat=1
split_feature=1
threshold=0
decision_type=1
left_child=-1
right_child=-2
leaf_value=2 -1
cat_boundaries=0 1
cat_threshold=10

end of trees
pandas_categorical:[["a", "b"]]
"""


def _xgb(weights=None):
    count = len(weights) if weights else 1
    trees = [dict(id=i, tree_param=dict(num_nodes="3", size_leaf_vector="1"),
                  left_children=[1, -1, -1], right_children=[2, -1, -1],
                  split_indices=[0, 0, 0], split_conditions=[0, 1, 2],
                  default_left=[True, False, False]) for i in range(count)]
    model = dict(trees=trees, tree_info=[0] * count,
                 iteration_indptr=list(range(count + 1)),
                 gbtree_model_param=dict(num_trees=str(count), num_parallel_tree="1"))
    booster = dict(name="gbtree", model=model)
    if weights:
        booster = dict(name="dart", gbtree=booster, weight_drop=weights)
    return dict(version=[3, 1, 0], learner=dict(
        gradient_booster=booster, objective=dict(name="reg:squarederror"),
        learner_model_param=dict(num_feature="1", num_class="0", base_score="[0.5]")))


def _cat():
    return dict(features_info=dict(float_features=[
        dict(feature_index=0, flat_feature_index=1, feature_id="y", nan_value_treatment="AsTrue"),
        dict(feature_index=1, flat_feature_index=0, feature_id="x")]),
        scale_and_bias=[2, [-1, 3]], oblivious_trees=[dict(
            splits=[dict(split_type="FloatFeature", float_feature_index=i, border=0)
                    for i in range(2)], leaf_values=[1, 2, 3, 4, 5, 6, 7, 8])])


def _load(tmp_path, source, obj, **kwargs):
    path = tmp_path / "model"
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    model = Forest.load(path, source=source, **kwargs)
    path.unlink()
    return model


def test_lightgbm_source_order_and_names(tmp_path):
    f = _load(tmp_path, "lightgbm", LIGHTGBM)
    assert f.precision == "float64" and f.tree_count == f.output_count == 2
    assert f.feature_names == ["x", "y"] and f.source == "lightgbm"
    assert json.loads(f.extra)["pandas_categorical"] == [["a", "b"]]
    assert f.tree_outputs == [0, 1] and f.tree_output_offsets == [0, 1, 2]
    f.feature_names.clear()
    x = np.array([[1, 1], [np.nextafter(1., 2.), 2], [np.nan, 3], [-0., np.nan]])
    x.flags.writeable = False
    f.validate_input(x, feature_names=["x", "y"])
    with pytest.raises(ValueError, match="order"):
        f.validate_input(x, feature_names=["y", "x"])
    expected = [[3, 2], [7, -1], [3, 2], [3, -1]]
    np.testing.assert_array_equal(f.predict(x), expected)
    out = np.empty_like(x)
    assert f.predict(x, out=out) is out
    np.testing.assert_array_equal(out, expected)
    with pytest.raises(ValueError):
        f.predict(x, out=out.ravel())
    np.testing.assert_array_equal(f.predict_per_tree(x), expected)
    np.testing.assert_array_equal(f.predict(x, tree_limit=1), [[3, 0], [7, 0], [3, 0], [3, 0]])
    np.testing.assert_array_equal(f.predict(x, tree_limit=0), np.zeros_like(x))
    assert f.predict_per_tree(x, tree_limit=0).shape == (4, 0)
    assert f.predict(x[:0]).shape == f.predict_per_tree(x[:0]).shape == (0, 2)


@pytest.mark.parametrize("fused", [False, True])
def test_dart_prefix_and_fusion(tmp_path, fused):
    weights = [0, .25, 1] * 11
    f = _load(tmp_path, "xgboost", _xgb(weights), fuse_weights=fused)
    assert f.fuse_weights is fused and f.precision == "float32"
    assert f.weights == ([1] * len(weights) if fused else weights)
    x = np.array([[-1], [0], [np.nan], [-0.]], dtype="f")
    leaf = np.array([1., 2., 1., 2.])
    for k in (0, 1, 15, 16, 17, 31, 32, 33):
        expected = leaf * sum(weights[:k]) + .5
        out = np.empty(4)
        for mode in ("fast", "accurate"):
            assert f.predict(x, tree_limit=k, out=out, accumulation=mode) is out
            np.testing.assert_array_equal(out, expected)
        pieces = np.empty((4, k))
        assert f.predict_per_tree(x, tree_limit=k, out=pieces) is pieces
        np.testing.assert_array_equal(pieces, np.outer(leaf, weights[:k] if fused else np.ones(k)))
    with pytest.raises(ValueError, match="tree_limit"):
        f.predict(x, tree_limit=34)


def test_catboost_vector_and_asymmetric(tmp_path):
    doc = _cat()
    f = _load(tmp_path, "catboost", doc)
    x = [[0, 0], [0, 1], [1, 0], [1, 1], [0, np.nan]]
    leaf = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [3, 4]])
    assert f.is_oblivious and f.tree_output_offsets == [0, 2]
    assert f.feature_names == ["x", "y"]
    np.testing.assert_array_equal(f.predict_per_tree(x), leaf)
    np.testing.assert_array_equal(f.predict(x), leaf * 2 + [-1, 3])
    np.testing.assert_array_equal(f.predict(x, tree_limit=0), [[-1, 3]] * len(x))
    split = doc.pop("oblivious_trees")[0]["splits"][0]
    doc["trees"] = [dict(split=split, left=dict(value=[1, 2]), right=dict(value=[3, 4]))]
    general = _load(tmp_path, "catboost", doc, optimization="scalar")
    np.testing.assert_array_equal(general.predict_per_tree(x), leaf[[0, 1, 0, 1, 1]])


@pytest.mark.parametrize("format", ["logical", "balanced", "throughput"])
@pytest.mark.parametrize("optimization", ["balanced", "throughput"])
@pytest.mark.parametrize("source", ["lightgbm", "xgboost", "catboost"])
def test_archive(tmp_path, format, optimization, source):
    obj = {"lightgbm": LIGHTGBM, "xgboost": _xgb([0, .25]), "catboost": _cat()}[source]
    f = _load(tmp_path, source, obj, fuse_weights=False)
    x = np.zeros((3, f.feature_count))
    archive = tmp_path / "forest.px"
    for include in (True, False):
        f.save(archive, format=format, include_metadata=include)
        g = Forest.load(archive, optimization=optimization)
        assert not g.fuse_weights
        assert g.source == (source if include else "")
        assert g.feature_names == (f.feature_names if include else [])
        assert g.extra == (f.extra if include else "")
        if not include:
            with pytest.raises(ValueError, match="unavailable"):
                g.validate_input(x, feature_names=["x"])
        np.testing.assert_array_equal(g.predict_per_tree(x), f.predict_per_tree(x))
        np.testing.assert_array_equal(g.predict(x), f.predict(x))
    fused = Forest.load(archive, fuse_weights=True)
    assert fused.fuse_weights
    np.testing.assert_array_equal(fused.predict(x), f.predict(x))
    fused.save(archive)
    with pytest.raises(ValueError):
        Forest.load(archive, fuse_weights=False)
    data = archive.read_bytes()
    for bad in (data[:-1], data + b"!", b"PXcorrupt"):
        archive.write_bytes(bad)
        with pytest.raises(ValueError):
            Forest.load(archive)


def test_inputs(tmp_path):
    f = _load(tmp_path, "xgboost", _xgb())
    x = np.array([[-1., 0.], [1., 0.]])
    np.testing.assert_array_equal(f.predict(x[:, :1]), [1.5, 2.5])
    np.testing.assert_array_equal(f.predict(x.astype(">i4")[:, :1]), [1.5, 2.5])
    assert f.predict(x[:0, :1]).shape == (0,)
    for invalid in (x, x[0], x[:, None, :]):
        with pytest.raises(ValueError):
            f.predict(invalid)
    for invalid in ([["1"]], [[1j]], [[None]], np.ma.array([[1]], mask=True)):
        with pytest.raises(TypeError):
            f.predict(invalid)
    readonly = np.empty(2)
    readonly.flags.writeable = False
    misaligned = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    for out in (x[:, :1], x[:, 0], np.zeros(2, dtype="f"), readonly, x[0], misaligned):
        with pytest.raises((TypeError, ValueError)):
            f.predict(x[:, :1], out=out)
    with pytest.raises(TypeError):
        f.predict([[1]], tree_limit=True)
    with pytest.raises(ValueError):
        f.predict([[1]], accumulation="slow")


def test_ready_buffers(tmp_path):
    f = _load(tmp_path, "xgboost", _xgb())
    storage = np.zeros(6, dtype=np.float64)
    x = storage.view(np.float32)[2:6, None]
    x.flags.writeable = False
    for out in (storage[:4], storage[2:]):
        with pytest.raises(ValueError, match="overlap"):
            f.predict(x, out=out)
    out = np.empty(len(x))
    assert f.predict(x, out=out) is out
    np.testing.assert_array_equal(out, f.predict(x))
    with pytest.raises(ValueError):
        f.predict(x, out=out[:, None])
    out.flags.writeable = False
    with pytest.raises(ValueError):
        f.predict(x, out=out)


def test_dense_prediction_fallback(tmp_path):
    f = _load(tmp_path, "xgboost", _xgb())
    x = np.array([[-1], [1]], dtype=np.float32)
    unaligned = np.ndarray(x.shape, x.dtype, buffer=bytearray(9), offset=1)
    unaligned[:] = x
    for features in (x, unaligned, x.astype(x.dtype.newbyteorder())):
        np.testing.assert_array_equal(f.predict(features), [1.5, 2.5])
    with pytest.raises(TypeError):
        f.predict(np.ma.array(x, mask=True))
    with pytest.raises(TypeError):
        f.predict(x, out=np.ma.empty(2))
    with pytest.raises(TypeError):
        f.predict(x, out=np.empty(2, dtype=np.dtype('d').newbyteorder()))
    with pytest.raises(ValueError, match="sparse_missing"):
        f.predict(x, sparse_missing="zero")
    with pytest.raises(TypeError):
        f.predict(x, np.int64(0))
    np.testing.assert_array_equal(f.predict(x, tree_limit=np.int64(0)), [.5, .5])


def test_sparse(tmp_path):
    sp = pytest.importorskip("scipy.sparse")
    f = _load(tmp_path, "xgboost", _xgb())
    x = sp.csr_matrix(([0., np.nan, -0.], ([1, 2, 1024], [0, 0, 0])), shape=(1025, 1))
    expected = np.full(1025, 1.5)
    expected[[1, 1024]] = 2.5
    np.testing.assert_array_equal(f.predict(x), expected)
    archive = tmp_path / "m.px"
    f.save(archive, include_metadata=False)
    g = Forest.load(archive)
    with pytest.raises(ValueError, match="sparse_missing"):
        g.predict(x)
    np.testing.assert_array_equal(g.predict(x, sparse_missing="nan"), expected)
    np.testing.assert_array_equal(g.predict(x, sparse_missing="zero"), f.predict(x.toarray()))


def test_unsupported_exports(tmp_path):
    with pytest.raises(ValueError, match="source"):
        _load(tmp_path, None, LIGHTGBM)
    with pytest.raises(ValueError, match="is_linear"):
        _load(tmp_path, "lightgbm", LIGHTGBM.replace("Tree=1", "Tree=1\nis_linear=1"))
    with pytest.raises(ValueError, match="learner"):
        _load(tmp_path, "xgboost", [{"nodeid": 0}])
    with pytest.raises(ValueError, match="duplicate field"):
        _load(tmp_path, "xgboost", '{"learner": {}, "learner": {}}')
    cat = _cat()
    cat["oblivious_trees"][0]["splits"][0] = {"split_type": "OnlineCtr"}
    with pytest.raises(ValueError, match="tree 0: unsupported split_type"):
        _load(tmp_path, "catboost", cat)
    cat = _cat()
    cat["features_info"]["ctrs"] = [{}]
    with pytest.raises(ValueError, match="ctrs"):
        _load(tmp_path, "catboost", cat)


def test_export_adapter():
    class Booster:
        def save_model(self, path, *, num_iteration):
            assert num_iteration == -1
            Path(path).write_text(LIGHTGBM)

    f = Forest.from_model(Booster(), source="lightgbm")
    np.testing.assert_array_equal(f.predict([[1, 1]]), [[3, 2]])


def test_xgboost_category_direction(tmp_path):
    doc = _xgb()
    model = doc["learner"]["gradient_booster"]["model"]
    model["trees"][0].update(split_type=[1, 0, 0], categories=[3, 7],
                             categories_nodes=[0], categories_segments=[0], categories_sizes=[2])
    f = _load(tmp_path, "xgboost", doc)
    np.testing.assert_array_equal(f.predict([[3], [4], [7], [np.nan]]), [2.5, 1.5, 2.5, 1.5])
    model["cats"] = {"enc": [{}]}
    with pytest.raises(ValueError, match="recoding"):
        _load(tmp_path, "xgboost", doc)
