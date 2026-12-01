# pixie-py

- Keep Python bindings and ownership adapters here; consume only public Pixie headers.
- Keep the Pixie dependency pinned in CMakeLists.txt.
- Do not expose raw rank/select or RmM components with borrowed source lifetimes.
- Python succinct trees (`Tree`) are immutable; `TreeBuilder` is an append-only mutable builder with integer node IDs. Views, traversal contexts, and `TreePart` snapshots retain their backing owner.
- Validate inputs and handle provenance before entering unchecked C++ operations.
- Keep the GIL unless a change explicitly establishes lifetime and concurrency safety.
- Test navigation against an independent topology oracle, invalid inputs and owner deletion.
- Use the published core pin by default. For local development, set the shell variable `PIXIE_SOURCE_DIR` to an absolute checkout path and reinstall. Keep local paths out of repository configuration.
- Run `pytest` and `python examples/louds.py` after building.
- RMQ persistence must use the CLI's native format and implementation names.
  Artifacts omit source values; Python must retain an owned copy of supplied values.
  Default to full validation, reject trailing bytes, and test CLI-to-Python and
  Python-to-CLI loading with `PIXIE_CLI=/path/to/pixie pytest`.

## Python docstrings

- Use NumPy-style docstrings for every public Python class, constructor, method,
  function and property, including APIs defined through nanobind.
- Start with a short sentence explaining what the operation does. A generated
  signature is not a description.
- Include a `Parameters` section for every public argument except `self`/`cls`.
  State its type, purpose, units, defaults, indexing and valid range where relevant.
  Document each constructor overload and summarize construction in the class docstring.
- Use `Returns` to explain returned values, especially ownership, snapshots and
  possible `None` results. Use `Raises` for meaningful validation failures and
  `Notes` only for constraints such as lifetime or concurrency.
- Present bound classes under their public `pixie` module. Generated signatures,
  type representations and argument errors must not expose `pixie._core`.
  Short names such as `Tree` or `Permutation` in docstrings refer to the public `pixie` types.
- Keep descriptions concise; omit empty sections. Properties need a short value
  description and type, not a parameter section. Keep type stubs consistent.
- Put native API docstrings in the nanobind registrations so `help()` and notebook
  tooltips display them. Check the installed runtime docstrings after rebuilding;
  merely checking that `__doc__` exists does not establish useful documentation.
- Reference convention: https://numpydoc.readthedocs.io/en/latest/format.html

## Documentation routing

- Keep root `README.md` as a short, human-oriented getting-started page centered
  on the CLI-compatible `Tree`, `Permutation`, and `RMQ` APIs. Never append
  sections after `## License`.
- Put detailed API parameters, ownership rules, traversal caching, and
  serialization behavior in NumPy docstrings (`help()`), `manuals/trees.ipynb`,
  and `examples/` rather than expanding root `README.md`.
