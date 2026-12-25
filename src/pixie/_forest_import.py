"""Decode export structure; Pixie's source importers interpret tree semantics."""
import json
from contextlib import contextmanager

from ._core import DecisionForest


@contextmanager
def _context(location):
    try:
        yield
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}: {exc}") from exc


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key}")
        result[key] = value
    return result


def _integer(value):
    if type(value) not in (str, int):
        raise ValueError(f"expected an integer, got {value!r}")
    return int(value)


def _lightgbm(data):
    lines = iter(data.decode().splitlines())
    if next(lines, None) != "tree":
        raise ValueError("expected native text starting with tree")
    header = fields = {}
    trees = []
    for line in lines:
        if line == "end of trees":
            break
        if not line:
            continue
        key, sep, value = line.partition("=")
        if key == "Tree":
            if int(value) != len(trees):
                raise ValueError(f"tree {len(trees)}: unexpected Tree index")
            fields = {}
            trees.append(fields)
        elif key in fields or (not sep and key != "average_output"):
            raise ValueError(f"invalid or duplicate field {key}")
        else:
            fields[key] = value
    else:
        raise ValueError("missing end of trees")
    if header.get("version") not in ("v3", "v4"):
        raise ValueError("unsupported version")
    if "tree_sizes" in header and len(header["tree_sizes"].split()) != len(trees):
        raise ValueError("tree_sizes count mismatch")
    for i, tree in enumerate(trees):
        with _context(f"tree {i}"):
            for name in ("split_feature", "decision_type", "left_child", "right_child",
                         "cat_boundaries", "cat_threshold", "threshold", "leaf_value"):
                with _context(name):
                    cast = float if name in ("threshold", "leaf_value") else int
                    tree[name] = list(map(cast, tree.get(name, "").split()))
            if (len(tree["leaf_value"]) != int(tree["num_leaves"]) or
                    len(tree["split_feature"]) + 1 != len(tree["leaf_value"])):
                raise ValueError("num_leaves mismatch")
            count = int(tree["num_cat"])
            if count < 0 or len(tree["cat_boundaries"]) != (count + 1 if count else 0):
                raise ValueError("num_cat mismatch")
            tree["is_linear"] = bool(int(tree.get("is_linear", 0)))
    extra = {}
    for line in lines:
        if line.startswith("pandas_categorical:"):
            extra["pandas_categorical"] = json.loads(line.partition(":")[2])
    return dict(num_feature=int(header["max_feature_idx"]) + 1,
                num_class=int(header["num_class"]),
                num_tree_per_iteration=int(header["num_tree_per_iteration"]),
                average_output="average_output" in header,
                feature_names=header.get("feature_names", "").split(),
                objective=header.get("objective", ""), trees=trees,
                extra=json.dumps(extra) if extra else "")


def _xgboost(doc):
    if not isinstance(doc, dict) or "learner" not in doc:
        raise ValueError("expected saved-model JSON with learner, not a tree dump")
    learner = doc["learner"]
    params = learner["learner_model_param"]
    booster = learner["gradient_booster"]
    if booster["name"] == "dart":
        base_booster = booster["gbtree"]
        if base_booster["name"] != "gbtree":
            raise ValueError("unsupported DART base booster")
    elif booster["name"] == "gbtree":
        base_booster = booster
    else:
        raise ValueError(f"unsupported booster {booster['name']}")
    model = base_booster["model"]
    tree_params = model["gbtree_model_param"]
    trees = model["trees"]
    if len(trees) != _integer(tree_params["num_trees"]):
        raise ValueError("num_trees mismatch")
    for i, tree in enumerate(trees):
        with _context(f"tree {i}"):
            if tree.get("id", i) != i:
                raise ValueError("id mismatch")
            p = tree.get("tree_param", {})
            if _integer(p.get("num_deleted", 0)):
                raise ValueError("nonzero num_deleted")
            if "num_nodes" in p and _integer(p["num_nodes"]) != len(tree["left_children"]):
                raise ValueError("num_nodes mismatch")
            tree["size_leaf_vector"] = _integer(p.get("size_leaf_vector", 1))
            tree.setdefault("base_weights", [])
            for field in ("categories", "categories_nodes", "categories_segments",
                          "categories_sizes", "split_type"):
                tree.setdefault(field, [])
            tree["default_left"] = [int(x) if isinstance(x, bool) else x
                                    for x in tree["default_left"]]
    base = params["base_score"]
    if isinstance(base, str) and base.strip().startswith("["):
        base = json.loads(base)
    if not isinstance(base, list):
        base = [float(base)]
    extra = {k: learner[k] for k in ("feature_types", "attributes") if k in learner}
    cats = model.get("cats", {})
    return dict(version=doc["version"], num_feature=_integer(params["num_feature"]),
                num_class=_integer(params["num_class"]),
                num_target=_integer(params.get("num_target", 1)),
                num_parallel_tree=_integer(tree_params.get("num_parallel_tree", 1)),
                tree_info=model["tree_info"], iteration_indptr=model.get("iteration_indptr", []),
                booster=booster["name"], base_score=base,
                recoded=any(v for k, v in cats.items() if k != "feature_segments")
                or any(cats.get("feature_segments", [])),
                weight_drop=booster.get("weight_drop", model.get("weight_drop", [])),
                feature_names=learner.get("feature_names", []),
                objective=learner["objective"]["name"], trees=trees,
                extra=json.dumps(extra) if extra else "")


def _check_split(split):
    if split["split_type"] != "FloatFeature":
        raise ValueError(f"unsupported split_type {split['split_type']}")


def _asymmetric(root):
    nodes = []
    queue = [root]
    for item in queue:
        if "value" in item:
            if any(key in item for key in ("left", "right", "split")):
                raise ValueError("leaf with children or split")
            value = item["value"]
            nodes.append({"value": value if isinstance(value, list) else [value]})
        else:
            _check_split(item["split"])
            nodes.append(dict(split=item["split"], left=len(queue), right=len(queue)+1))
            queue.extend((item["left"], item["right"]))
    return {"nodes": nodes}


def _catboost(doc):
    info = doc["features_info"]
    for name in ("categorical_features", "ctrs", "text_features", "embedding_features",
                 "estimated_features"):
        if info.get(name):
            raise ValueError(f"unsupported {name}")
    features = info["float_features"]
    names = {}
    for feature in features:
        feature.setdefault("nan_value_treatment", "AsIs")
        col = _integer(feature["flat_feature_index"])
        if not 0 <= col < len(features) or col in names:
            raise ValueError("invalid flat_feature_index")
        names[col] = feature.get("feature_id", "")
    width = len(features)
    scale, bias = doc.get("scale_and_bias", [1, [0]])
    if ("oblivious_trees" in doc) == ("trees" in doc):
        raise ValueError("expected exactly one of oblivious_trees or trees")
    trees = []
    for i, tree in enumerate(doc.get("oblivious_trees", doc.get("trees"))):
        with _context(f"tree {i}"):
            if "trees" in doc:
                trees.append(_asymmetric(tree))
            else:
                if tree["splits"] is None:
                    tree["splits"] = []
                if not isinstance(tree["splits"], list):
                    raise ValueError("expected splits array")
                for split in tree["splits"]:
                    _check_split(split)
                trees.append(tree)
    meta = doc.get("model_info", {})
    params = meta.get("params", {})
    if isinstance(params, str):
        params = json.loads(params)
    extra = {k: meta[k] for k in ("class_params", "multiclass_params") if k in meta}
    return dict(num_feature=width, float_features=features, scale=scale, bias=bias,
                feature_names=[names[i] for i in range(width)]
                if any(names.values()) else [],
                objective=params.get("loss_function", {}).get("type", ""), trees=trees,
                extra=json.dumps(extra) if extra else "")


def _import(data, source, fuse_weights, optimization):
    with _context(source):
        if source == "lightgbm":
            descriptor = _lightgbm(data)
        elif source in ("xgboost", "catboost"):
            doc = json.loads(data, object_pairs_hook=_unique)
            descriptor = _xgboost(doc) if source == "xgboost" else _catboost(doc)
        else:
            raise ValueError("source must be lightgbm, xgboost or catboost")
        return DecisionForest._import(source, descriptor, fuse_weights, optimization)
