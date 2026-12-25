# pixie-py

`pixie-py` provides Python bindings for [Pixie](https://github.com/Malkovsky/pixie), a C++20 succinct data structures library. Use it to navigate compact ordered trees, run static range-minimum queries (`RMQ`), and score trained decision forests. Its binary archives are compatible with [`pixie-cli`](https://github.com/Malkovsky/pixie-cli).

## Install

Requires Python 3.10 or later:

```sh
python -m pip install pixie-py
```

Linux x86-64 wheels dispatch once on import to AVX-512, x86-64-v3, AVX2, or SSE2 according to the CPU features available to the process. For Graphviz rendering in notebooks or scripts, install the optional extra and system Graphviz:

```sh
python -m pip install "pixie-py[visualization]"
```

## Quickstart

Build a succinct tree from a JSON-compatible dictionary (`children`, `parents`, or `edges`), save it in the CLI-compatible binary format, reload it with its source-ID permutation, and query a path:

```python
from pixie import Permutation, Tree

tree, mapping = Tree.from_json({"parents": [3, 3, 0]}, to="fc")
tree.save("nodes.px")
mapping.save("nodes.perm.px")

loaded = Tree.load("nodes.px", permutation=Permutation.load("nodes.perm.px"))
print(loaded.to_text())
print(loaded.path(2, 1))
```

Output:

```text
 3
┌┴─┐
0  1
│
2
[2, 0, 3, 1]
```

Binary `.px` and `.perm.px` files are interchangeable with `pixie tree` in `pixie-cli`. Both `Tree.load` and `Permutation.load` accept `load_mode="mmap"` (default) or `"ram"`.

For repeated navigation over large trees, create a traversal context (`loaded.traversal_context(cache_bytes=64 * 1024)`) and optionally share a prebuilt `loaded.root_navigation_index(budget_bytes=32768)` across contexts.

## Decision forest inference

Install NumPy support with `python -m pip install "pixie-py[forest]>=1.3.0"` or run `python -m pip install ".[forest]"` from this checkout. You can score supported LightGBM text exports and XGBoost or CatBoost JSON models without installing the training framework.

For example, load a LightGBM model and a matrix with one sample per row in training column order:

```python
import numpy as np
from pixie import DecisionForest

forest = DecisionForest.load("model.txt", source="lightgbm")
rows = np.load("samples.npy")
scores = forest.predict(rows)
forest.save("model.px")
```

`predict()` returns raw scores before any probability or class conversion. Use `predict_per_tree()` for individual tree contributions. Reload the archive with `DecisionForest.load("model.px")` or use `pixie decision-forest predict` in the CLI.

## Guides and examples

- [Working with trees](manuals/trees.ipynb): Jupyter manual covering construction, navigation, encoding conversion, visualization, traversal contexts, and compact binary archives.
- [Decision forests](examples/forest.py): run a self-contained example with missing values, feature validation and an archive round trip.
- [Traversal contexts](examples/traversal.py): cached traversal and shared root navigation indexes.
- [RMQ](examples/rmq.py): static range-minimum queries and CLI-compatible `.px` persistence.
- [Encodings](examples/encodings.py) and [LOUDS navigation](examples/louds.py): incremental construction with `TreeBuilder`, string encodings (`from_bp`, `from_dfuds`, `from_louds`, `to_bp`, `to_dfuds`, `to_louds`), and BFS navigation.

Public classes and methods ship with NumPy-style docstrings. Use `help(Tree)`, `help(TreeBuilder)`, `help(Permutation)`, or `help(RMQ)` for full signatures, parameters, and ownership notes.

## Development

Building from source requires Python development headers, a C++20 compiler, and Git. By default, the build fetches the Pixie core tag matching the package version.

To develop against a local Pixie checkout, set `PIXIE_SOURCE_DIR` in your shell and install with test dependencies:

```sh
export PIXIE_SOURCE_DIR=/path/to/pixie
python -m pip install ".[test]"
python -m pytest
```

After editing C++ bindings or headers, rebuild and run tests:

```sh
python -m pip install --force-reinstall --no-deps ".[test]"
python -m pytest
python examples/louds.py
```

Run `unset PIXIE_SOURCE_DIR` and rebuild to return to the pinned GitHub release.

## License

[Apache-2.0](LICENSE), matching Pixie core.
