# pixie-py

Python bindings for [Pixie](https://github.com/Malkovsky/pixie), for experimenting
with succinct trees and range-minimum queries.

## Install

Requires Python 3.10+ with development headers, a C++20 compiler, and Git.
The build downloads the pinned Pixie revision from GitHub.

Install from this repository into your chosen Python environment:

```sh
python -m pip install .
```

You can also use this directory as a local dependency with your package manager.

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
