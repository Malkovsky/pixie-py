"""Import a numerical LightGBM stump, score rows and reload its archive.

Build against a local core with decision_tree/model.h and the forest extra:
PIXIE_SOURCE_DIR=/absolute/path/to/pixie uv pip install '.[forest]'
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pixie import DecisionForest


with TemporaryDirectory() as directory:
    export = Path(directory) / "stump.txt"
    export.write_text("""tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=0
feature_names=temperature
objective=regression

Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=10
decision_type=8
left_child=-1
right_child=-2
leaf_value=-1 3

end of trees
""")
    forest = DecisionForest.load(export, source="lightgbm")
    rows = np.array([[10.0], [11.0], [np.nan]])
    forest.validate_input(rows, feature_names=["temperature"])
    print(forest.predict(rows).tolist())  # [-1.0, 3.0, 3.0]
    print(forest.predict_per_tree(rows).tolist())  # [[-1.0], [3.0], [3.0]]
    archive = export.with_suffix(".px")
    forest.save(archive)
    restored = DecisionForest.load(archive, optimization="throughput")
    np.testing.assert_array_equal(restored.predict(rows), forest.predict(rows))
