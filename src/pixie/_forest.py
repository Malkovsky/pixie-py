"""Python input adapters for the native DecisionForest."""
import operator
from pathlib import Path
from tempfile import TemporaryDirectory

from ._core import DecisionForest
from ._forest_import import _import


def load(path, *, source=None, optimization="balanced", fuse_weights=None):
    """Load one native archive or a complete external model export.

    Parameters
    ----------
    path : str or path-like
        Native Pixie archive, LightGBM text, XGBoost saved-model JSON (not
        a dump), or CatBoost JSON. No training libraries are needed.
    source : {'lightgbm', 'xgboost', 'catboost', 'pixie'}, optional
        Required for external files. Native framing is recognized by default.
    optimization : {'balanced', 'throughput', 'scalar'}, optional
        Execution policy, independent of archive format. Defaults to balanced.
        Use scalar for general trees with vector leaves.
    fuse_weights : bool or None, optional
        Fold separate tree weights into leaves. None preserves archive state
        and defaults to True on import. Embedded shrinkage is never undone.

    Returns
    -------
    DecisionForest
        An owning model that does not retain the file.

    Raises
    ------
    ValueError
        If the format or variant is unsupported, the model is malformed,
        or a fused archive is requested unfused.
    """
    if fuse_weights is not None and not isinstance(fuse_weights, bool):
        raise TypeError("fuse_weights must be bool or None")
    data = Path(path).read_bytes()
    if source is None and not data.startswith(b"PX"):
        raise ValueError("source is required for external model files")
    if source in (None, "pixie"):
        return DecisionForest._restore(data, optimization, fuse_weights)
    return _import(data, source, fuse_weights is not False, optimization)


def from_model(model, *, source, optimization="balanced", fuse_weights=True):
    """Export a fitted model and import every tree through the file parser.

    Parameters
    ----------
    model : object
        LightGBM or XGBoost Booster, fitted sklearn wrapper around one, or
        a fitted CatBoost model. Only the framework's export API is used.
    source : {'lightgbm', 'xgboost', 'catboost'}
        Export API to call.
    optimization : {'balanced', 'throughput', 'scalar'}, optional
        Execution policy, balanced by default.
    fuse_weights : bool, optional
        Fold separate weights into leaves by default.

    Returns
    -------
    DecisionForest
        An independent forest. No framework is used during prediction.

    Raises
    ------
    ValueError
        If the source or exported model is unsupported.
    """
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("model.txt" if source == "lightgbm" else "model.json")
        if source == "lightgbm":
            getattr(model, "booster_", model).save_model(str(path), num_iteration=-1)
        elif source == "xgboost":
            if hasattr(model, "get_booster"):
                model = model.get_booster()
            model.save_model(str(path))
        elif source == "catboost":
            model.save_model(str(path), format="json")
        else:
            raise ValueError("source must be lightgbm, xgboost or catboost")
        return load(path, source=source, optimization=optimization, fuse_weights=fuse_weights)


def _input(model, x, sparse_missing):
    import numpy as np

    sparse = hasattr(x, "tocsr")
    if sparse:
        from scipy.sparse import issparse

        if not issparse(x):
            raise TypeError("expected a SciPy sparse array or matrix")
        if sparse_missing is None:
            sparse_missing = {"xgboost": "nan", "lightgbm": "zero"}.get(model.source)
        if sparse_missing not in ("nan", "zero"):
            raise ValueError("set sparse_missing to 'zero' or 'nan' for this model")
    else:
        if sparse_missing is not None:
            raise ValueError("sparse_missing applies only to sparse input")
        if np.ma.isMaskedArray(x):
            raise TypeError("replace masked features with explicit NaN values")
        x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != model.feature_count:
        raise ValueError(f"expected a 2-D matrix with {model.feature_count} columns")
    if x.dtype.kind not in "iuf":
        raise TypeError("expected real numeric features, not strings, objects or complex values")
    if sparse:
        x = x.tocsr()
        if not x.has_canonical_format:
            raise ValueError("sparse input must have sorted unique columns per row")
    return x, sparse_missing


def validate_input(self, x, *, feature_names=None, sparse_missing=None):
    """Check dimensions, numeric dtype, and supplied column names in order.

    Parameters
    ----------
    x : array-like or SciPy sparse matrix
        Two-dimensional feature matrix. Dataframe column names are checked
        automatically. No columns are reordered or encoded.
    feature_names : sequence of str, optional
        Positional names to verify instead of inferring them from ``x.columns``.
    sparse_missing : {'nan', 'zero'}, optional
        Fill for absent sparse entries. Defaults to NaN for XGBoost and zero
        for LightGBM. Required otherwise for sparse inputs.

    Returns
    -------
    None
        Validation succeeds without changing the input.

    Raises
    ------
    ValueError
        If shape, sparse semantics or names are invalid, or requested names
        are absent from model metadata.
    TypeError
        If the input is not real numeric data.
    """
    _input(self, x, sparse_missing)
    if feature_names is None:
        feature_names = getattr(x, "columns", None)
    if feature_names is not None:
        if not self.feature_names:
            raise ValueError("feature names unavailable in model metadata")
        if list(feature_names) != self.feature_names:
            raise ValueError("feature names do not match training order")


def _predict(model, x, tree_limit, out, sparse_missing, per_tree, accumulation):
    import numpy as np

    if accumulation not in ("fast", "accurate"):
        raise ValueError("accumulation must be fast or accurate")
    k = model.tree_count
    if tree_limit is not None:
        if isinstance(tree_limit, (bool, np.bool_)):
            raise TypeError("tree_limit must be an integer")
        k = operator.index(tree_limit)
        if not 0 <= k <= model.tree_count:
            raise ValueError("tree_limit outside [0, tree_count]")
    # Only plain ndarrays can skip normalization. Subclasses may carry masks.
    ready = (type(x) is np.ndarray and sparse_missing is None and x.ndim == 2
             and x.shape[1] == model.feature_count and x.flags.c_contiguous
             and x.flags.aligned and x.dtype == model.precision)
    if not ready:
        x, missing = _input(model, x, sparse_missing)
    else:
        missing = None
    n, width = x.shape
    columns = model._prefix_width(k) if per_tree else model.output_count
    shape = (n, columns) if per_tree or columns != 1 else (n,)
    if out is None:
        out = np.empty(shape, dtype=np.float64)
    else:
        if (type(out) is not np.ndarray and
                (not isinstance(out, np.ndarray) or np.ma.isMaskedArray(out))):
            raise TypeError("out must be a float64 NumPy array")
        if out.dtype != np.float64:
            raise TypeError("out must be a float64 NumPy array")
        if not out.flags.carray or out.shape != shape:
            raise ValueError(f"out must be writable, aligned, C-contiguous with shape {shape}")
        # The native scorer checks contiguous ranges. Check the original
        # storage here only when conversion could hide an overlap.
        if not ready:
            arrays = (x.data, x.indices, x.indptr) if missing else (x,)
            if any(np.may_share_memory(out, a) for a in arrays):
                raise ValueError("out must not overlap the input")
    result = out if type(out) is np.ndarray else np.asarray(out)
    accurate = accumulation == "accurate"
    if missing is None:
        if not ready:
            x = np.require(x, dtype=model.precision, requirements=["C", "A"])
        model._score(x, result, k, per_tree, accurate)
    else:
        # Assign stored entries directly: toarray() loses the distinction
        # between absent entries and explicitly stored zeros.
        buffer = np.empty((min(n, 1024), width), dtype=model.precision)
        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            batch = buffer[:stop - start]
            batch.fill(np.nan if missing == "nan" else 0)
            block = x[start:stop].tocoo()
            batch[block.row, block.col] = block.data
            model._score(batch, result[start:stop], k, per_tree, accurate)
    return out


def predict_per_tree(self, x, *, tree_limit=None, out=None, sparse_missing=None):
    """Concatenate leaf values in source order without padding, scale or bias.

    Parameters
    ----------
    x : array-like or SciPy sparse matrix
        Numeric matrix of shape (N, feature_count), positional as in predict.
    tree_limit : int, optional
        Use the first k physical trees, from 0 to tree_count (default all).
    out : numpy.ndarray, optional
        Writable, aligned, C-contiguous float64 result, separate from x.
    sparse_missing : {'nan', 'zero'}, optional
        Absent-entry fill, with the same source defaults as predict.

    Returns
    -------
    numpy.ndarray
        Float64 matrix (N, tree_output_offsets[k]), or out itself. Tree i's
        columns begin at tree_output_offsets[i] and map to channels starting
        at tree_outputs[i]. Separate weights are not applied.

    Raises
    ------
    ValueError
        For an invalid shape, layout, prefix or sparse option.
    TypeError
        For an incompatible dtype or noninteger prefix.
    """
    return _predict(self, x, tree_limit, out, sparse_missing, True, "fast")


DecisionForest.load = staticmethod(load)
DecisionForest.from_model = staticmethod(from_model)
DecisionForest.validate_input = validate_input
DecisionForest._predict = _predict
DecisionForest.predict_per_tree = predict_per_tree
