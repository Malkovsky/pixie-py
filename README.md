# pixie-py

Pixie’s Python bindings store ordered trees in compact bit encodings and
provide navigation by node ID. For efficient traversal, a context can reuse
decoded tree parts across queries, and multiple contexts can share an index
for repeated descents from the root. The bindings also support range-minimum
queries. [Pixie core](https://github.com/Malkovsky/pixie)

## Install

Install with `python -m pip install pixie-py` on Python 3.10 or later.
Linux x86-64 wheels select AVX-512, x86-64-v3, AVX2, or SSE2 once on import,
according to the CPU features available to the process.

Building from source requires Python development headers, a C++20 compiler, and Git.
The build downloads the Pixie core tag matching the package version.

Install from this repository into your chosen Python environment:

```sh
python -m pip install .
```

You can also use this directory as a local dependency with your package manager.

## Tree manual

[Working with trees](manuals/trees.ipynb) uses a 24-node tree to explore navigation, traversal, encoding conversion, and visualization in Jupyter. Its archive example saves a complete binary
tree with 1,048,575 nodes in a 309,688-byte BP file (2.36 bits per node,
including navigation indexes and file metadata). Using native node IDs lets
you traverse that file directly. Preserving the example’s original IDs adds a
separate 2,621,472-byte permutation file.

## Example

```python
from pixie import BPTree

tree = BPTree("(()())")
print(tree)
print([node.id for node in tree.children(tree.root)])

louds = tree.to_louds()
```

Output:

```text
(()())
[1, 2]
```

`BPTree`, `DFUDSTree`, and `LoudsTree` accept their native encoding or another
tree. Use `from_bp(text)` to read balanced parentheses into any tree type.
`PointerTree` supports construction with `add_node(parent_id)` before conversion
to a succinct tree. Node IDs and child indices start at zero.

For visualization, install the `visualization` extra and Graphviz, then call
`tree.visualize()`. For a text diagram, use
`print(tree.parentheses(verbose=True))`.

See the examples for [encodings](examples/encodings.py),
[navigation](examples/louds.py), [traversal contexts](examples/traversal.py),
and [RMQ](examples/rmq.py). RMQ supports the CLI's artifact format; source values
must be kept separately. Use `help(BPTree)` or `help(RMQ)` for API details.

## Development

To develop against a local Pixie checkout, set a shell override. No repository
configuration needs to change:

```sh
export PIXIE_SOURCE_DIR=/path/to/pixie
```

Install the test dependencies with `python -m pip install ".[test]"`.
After changing bindings or C++ headers, rebuild and test:

```sh
python -m pip install --force-reinstall --no-deps ".[test]"
python -m pytest
python examples/louds.py
```

To return to the GitHub pin, run `unset PIXIE_SOURCE_DIR` and rebuild.

## License

[Apache-2.0](LICENSE), matching Pixie core.

## Trees with integer node IDs

```python
from pixie import Tree, Permutation

tree, mapping = Tree.from_json({"parents": [3, 3, 0]}, to="fc")
tree.save("nodes.px")
mapping.save("nodes.perm.px")
loaded = Tree.load("nodes.px", permutation=Permutation.load("nodes.perm.px"))
assert loaded.path(2, 1) == [2, 0, 3, 1]
```

Pass a decoded JSON object containing exactly one of `children` (ordered child
rows), `parents` (parent of node i, with the last node as root), or `edges`
(ordered parent-child pairs). The empty children list represents an empty
tree. Empty parents or edges lists represent a singleton.

`Tree.convert("bp" | "dfuds" | "louds" | "fc")` returns a native-numbered
tree and its destination-to-source permutation. Use `mapping[d]` to reorder
source data or `mapping.inverse(s)` to locate a source ID. Both tree and
permutation loaders accept `load_mode="mmap"` (default) or `"ram"`. Mapped
tree views retain the mapping. ForestCover and permutations restore owned
storage. These binary artifacts are interchangeable with `pixie tree` in the CLI.

In Jupyter, a cell ending in `loaded` displays one tree level per line.
Use `loaded.visualize(max_nodes=50)` to render it with Graphviz.
`str(loaded)` and `print(loaded)` show the encoding, node count, and root.
Use `print(loaded.to_text())` for the diagram in a terminal,
`loaded.to_text(root=0, max_nodes=20)` for a subtree diagram or
`loaded.to_dot(max_nodes=20)` for Graphviz DOT. Both default to 50 nodes
and use the IDs exposed by the loaded tree.

For repeated navigation, create a context from the loaded tree:

```python
ctx = loaded.traversal_context(cache_bytes=64 * 1024)
children = ctx.children(ctx.root)
part = ctx.scan(ctx.root)
```

A context retains the tree and its ID mapping. Each context owns its cache.
`scan(node)` inspects a bounded part independently of the cache. For BP and
DFUDS it returns `None` if the subtree exceeds the decoder window. ForestCover
returns the enclosing forest unit, and LOUDS returns a bounded subtree prefix.
`fetch(node)` returns whether the context retained the part. Navigation always
answers from the complete tree, including across part boundaries. With
`cache_bytes=0` the context navigates without retaining decoded parts.

Use `index = loaded.root_navigation_index(budget_bytes=32768)` to build a
root prefix once, then pass `root_index=index` to each context that should
share it. The index and context cache have separate budgets.
