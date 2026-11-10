# Python tree experimentation API

This document records the agreed design, not a claim that the APIs below are
already implemented. The current baseline exposes owning LOUDS, BP, DFUDS and
pointer trees, retained complete-tree views and node handles. Core C++ changes are allowed where needed
for a clean public API; Python bindings should consume those public contracts.

The purpose is interactive exploration and experimentation. Individual Python
calls to navigation primitives need not approach native-call performance.
Higher-level operations can execute primarily in C++. Preserve native traversal
performance where possible; a measured 10–15% overhead can be acceptable when
it buys a better interface, rather than being a target overhead to spend.

## Complete trees and ownership

`LoudsTree`, `DfudsTree` and `BPTree` are immutable top-level objects sharing a
navigation interface corresponding to C++ `TreeBase`. Encoding, rank/select
and RmM dependencies remain encapsulated by these owning objects. Do not expose
standalone borrowed rank/select or RmM components in Python.

Python node handles, tree views, decoded results and other borrowers retain the
owners they require. C++ borrowers may continue using const references or
pointers with explicit lifetime requirements. Python validates handle provenance
before calling unchecked core operations. A handle includes representation-
specific information; numeric IDs are not assumed to survive tree conversion.

`TreeView` denotes a complete-tree storage view, distinct from a node view or
an incomplete decoded tree. The view retains its backing owner in Python.

### Text and visualization

`PointerTree()` is a mutable builder initially containing root zero.
`add_node(parent_id)` appends a last child and returns its insertion-order ID.
Stable pointer allocations keep existing handles valid; handles retain the
mutable backing owner. Mutation is serialized by the GIL. This binding-side
adapter implements the native ordered-tree source contract; the immutable C++
reference implementation is unchanged.

Succinct string constructors validate and pack their own native encoding
without converting through a pointer tree. BP uses balanced parentheses;
DFUDS uses unary degrees in preorder without a sentinel; LOUDS uses unary
degrees in BFS order and accepts its optional display prefix. PointerTree text
remains BP. All constructors also accept complete trees/views. Copies are
independent; pointer copies start with preorder IDs, and succinct conversions
assign IDs for their encoding. Conversions snapshot mutable topology. Public
list constructors are removed. `from_bp` remains an explicit parsing helper
accepting `()` or binary `10` (one means open), rejecting malformed or multiple
trees. Rejected strings include the reason, a format hint and a valid example.
Construction and conversion are iterative.

All complete trees now provide `to_louds()`, `to_bp()` and `to_dfuds()`.
The succinct encodings share Python navigation, index and context classes;
dispatch selects the native encoding without converting it for traversal.
Tree-like objects expose `to_dot()` and `visualize()` methods, in addition to
the module-level functions. Public Python classes, methods and properties carry
short human-readable docstrings.

`parentheses()` and `str(tree)` render the stored encoding with `1` as `(`
and `0` as `)`. `start` and `count` select logical bits directly, excluding
allocation padding. BP contains `2*n` bits; LOUDS and DFUDS contain `2*n - 1`,
with no stored sentinel. Both unary formats use one `1` per child followed by
`0`, in BFS order for LOUDS and preorder for DFUDS. Nonempty LOUDS output
starting at stored bit zero adds a display-only `(`. Its full display is balanced;
`start` and `count` exclude this prefix. DFUDS adds no prefix. Rendering takes
time proportional to output length and does not traverse or convert the tree.
Use `to_bp().parentheses()` for canonical BP topology. Pointer trees have no
stored bit encoding and return BP topology. Full string output round-trips
through the same class constructor; `from_bp` always parses BP.
`parentheses(verbose=True, max_nodes=25)` returns only a text topology diagram
with source node IDs. BP uses matching-parenthesis brackets and IDs at opening
parentheses; DFUDS brackets subtree spans and labels node-record closing
parentheses. Columns widen with ID length. The first max_nodes preorder nodes
are annotated; omitted encoding regions become `...`. Boundary detection scans
the complete encoding. LOUDS and pointer trees retain an indented diagram with
`...` children for truncated branches. Encoding slices do not restrict the
diagram, which starts at the root.

`repr(tree)` returns encoding text for complete trees and a short description
for partial trees. Notebook MIME display renders an SVG through optional Graphviz
and falls back to text when the package or executable is missing or rendering
fails. Automatic display, `to_dot()` and `visualize()` default to 50 nodes;
explicit `max_nodes` arguments control truncation in the latter two methods.

## Incomplete-tree interface

Introduce a common interface for represented portions of a complete tree.
Every incomplete tree is bound to an original complete tree through a const
reference/pointer and exposes `tree_base()`. Python retains that original owner.

The common inspection operations are:

- `contains(node)`: a node record is represented in this object.
- `children_complete(node)`: for a represented node, all immediate children are
  represented and its child list is complete. This is true for a represented
  leaf. It does not imply that descendants have complete child lists.
- `tree_base()`: access the original complete tree explicitly.

Use valid node handles initially. An arbitrary numeric-ID-to-handle API is a
separate future extension, not the same operation as decoded-cache lookup.

Inspection and navigation through the incomplete-tree interface describe only
represented data. They must not silently fetch additional data or fall back to
the complete tree. An incomplete child list must not masquerade as a complete
empty list. Boundary navigation distinguishes information outside the result
from a relation that does not exist. For example, a decoded subtree root can
have a parent in `tree_base()` that is absent from the decoded result. Exact
sentinel/result types will be selected with the concrete implementation.

Full trees can satisfy the same inspection contract trivially. Initial partial
representations include the root navigation index and decoded microtrees.
DFS events remain in scope as scan results; a public navigation adapter for
arbitrary event blocks is deferred because an event slice is not necessarily a
navigable partial tree. Do not force every event result into a topology interface
that it cannot meaningfully satisfy.

## Root navigation index

`RootNavigationIndex` is a separate immutable object associated with one tree.
Different indexes may use different budgets for the same tree. It is not owned
by the traversal context. C++ contexts hold an optional const pointer/reference;
Python contexts retain the index and tree owners. Validate that a supplied index
belongs to the supplied tree. Without one, traversal uses the tree directly.

Expose its represented topology through the incomplete-tree contract. Keep this
separate from its existing cursor behavior, which can fall back to the original
tree and therefore return complete answers beyond the cached region.

The current index follows contiguous child-entry ranges from a root cursor; it
has no arbitrary node-to-entry directory. Implementing `contains` and
`children_complete` requires inspection support, but does not by itself commit
to a general decoded-cache directory or public context `lookup` implementation.
Choose and document the inspection cost rather than assuming node IDs equal
entry offsets.

The index has its own budget and serialization. Context accounting covers its
own retained state and scratch; aggregate reports must identify shared index
memory separately to avoid double counting. Replace the context constructor
that takes ownership of a restored index with borrowing an externally owned one.

## Traversal context and scanning

Retain the existing decoding algorithms and configuration machinery where
possible. Extend `TreeTraversalContext` to own useful reusable mutable decoding
state and larger traversal buffers instead of leaving all of them in temporary
walkers. It borrows the complete tree and optional immutable root index.

Implement these operations now; `scan` replaces the earlier name `look_ahead`:

```python
context.scan(node, max_bits=...)
context.fetch(node, max_bits=...)
```

Both use the encoding-specific algorithm and the same scan-limit semantics.
`scan` returns extracted information without retaining the result in the
context. It may use and modify reusable scratch, so it is logically read-only
with respect to retained results, not necessarily a C++ const operation.
`fetch` returns extracted information and retains it in the context for reuse.
Neither method implicitly advances a traversal cursor. Retention does not yet
promise automatic cache hits or deduplication by node.

`max_bits` bounds the total logical encoding bits examined across the regions
scanned by the operation. Multiple regions are allowed; the algorithm may
navigate to another region instead of scanning an irrelevant gap. Word/SIMD
loads can touch surrounding valid storage without extending the logical scan.
This parameter is not a node count, memory budget or strict CPU-work limit.
Document separate navigation/backend work and logical scan accounting when
implementing the algorithms; physical reads are not all charged as scan bits.

Extract whatever useful information the bounded scan supports. It need not
produce a complete subtree. Budget exhaustion returns a useful partial result
(or an explicit empty/miss result when nothing useful fits), not an error.
Invalid handles and invalid parameter values remain errors.

The concrete return types will follow the decoder capabilities: decoded
microtrees, node runs, DFS events or other useful encoding-specific results.
Their kind and completeness must be explicit. Separate entry points or typed
results are acceptable if they avoid unnecessary conversion or materialization.
Do not impose a universal decoded representation at a substantial performance
cost merely to make all encodings look identical.

### LOUDS

LOUDS currently decodes word-sized delimiter batches with per-level cursors,
plus child boundaries and traversal frames. It does not currently retain a
subtree block equivalent to the BP/DFUDS microtree decoder.

A LOUDS result can contain consecutive nodes in a level and their children,
potentially spanning several short levels. Child encodings may occupy a separate
region from their parents; multiple-region scanning is explicitly allowed under
the same total bit limit. Knowing a parent's degree alone does not establish
`children_complete(parent)`: the child records must also be represented.
Boundary nodes can be present with incomplete children.

### Results, views and iterators

Returned Python results remain valid after subsequent context operations and
retain their original tree. Do not expose a silently overwritten scratch buffer
as a persistent result. Retained decoded blocks may be immutable while context
scratch and publication state remain mutable. The exact ownership mechanism is
an implementation choice; avoid unnecessary copies.

Allow multiple live views/iterators associated with a context and sequentially
interleaved use. One operation must not invalidate data still used by another
view or iterator. A node view supports arbitrary navigation from a node; a DFS
iterator tracks event order and traversal progress. These are distinct roles.

Keep small cursor state, node handles, event positions and navigation
memoization local to the view/iterator where useful. Larger decoded objects and
reusable buffers belong in the context. A cache-line-sized local cursor is a
performance goal, not a strict size contract: current microtrees themselves are
larger. Overflow traversal state may be context-allocated, but must remain
separate for each active iterator.

Ordinary `NodeView` computes parent and children lazily on access. This differs
from inspecting only represented data through an incomplete-tree object.
`TreeNavigationView` is a C++ concept describing the node-view interface, not an
additional runtime object or a synonym for traversal context. Defer Python
exposure of `TreePathView`.

### Concurrency

For this iteration, allow only one active operation per context, without locks.
Sequential handoff between threads is allowed; no permanent thread affinity is
required. Separate contexts may operate on a shared immutable tree/index when
the execution layer permits it. Multiple live views are allowed, but operations
using the same mutable context must not overlap.

Shared mutable session caching and internally parallel search operations are
deferred until beam search or another concrete workload needs them. Do not add
locking overhead now. If synchronization is introduced later, compare unguarded,
mutex and read/write-lock paths on cached reads, small decodes and sustained
traversal. Scratch-mutating scans cannot use a shared lock merely because they
are logically read-only.

The Python baseline retains the GIL. Native thread-safety contracts alone do not
promise Python-thread parallelism; GIL release requires an explicit review of
the operations and result lifetimes.

## Persistence

Serializable public objects expose `save` and `load`, with a load mode selecting
RAM or mmap backing, using Pixie's native formats. Do not introduce a
Python-specific wrapper format. Mmap mode does not promise that all metadata is
zero-copy; some backends restore owned metadata. Python objects retain mapped
resources for as long as any dependent view/result needs them.

Loading an index requires the associated complete tree. Use full validation by
default at the Python boundary, with explicit validation options where supported.
Structural validation and tree-size agreement do not establish artifact identity.

Do not promise serialization of mutable scratch, active iterators or in-progress
traversal sessions. Durable context configuration and externally owned indexes
can be restored separately. Resumable search checkpoints and identity binding
are future application-level work. Persistence is part of the overall design;
it can be delivered separately from the current traversal-interface changes.

## Implementation scope and verification

The current iteration establishes the incomplete-tree contracts, externalizes
the root index, implements bounded multi-region `scan`/`fetch`, adds the relevant
Python objects with lazy node views, and provides parenthesis output and Python
visualization. Adapt the C++ core where needed and keep the bindings on public
interfaces. The common tree interface targets LOUDS, BP and DFUDS; adding all
Python encodings and persistence need not be bundled into the first traversal
change.

Deferred items include public context `lookup(node, ...)`, a general decoded-cache
lookup/deduplication policy, arbitrary ID-to-handle resolution, event-block
navigation, `TreePathView` bindings, concurrent context sharing and beam-search
parallelization. Document future lookup semantics as checking retained data
without decoding, but do not add nonfunctional callable stubs.

Choose concrete result types and buffer layouts after inspecting and measuring
the decoding paths. A hard context memory limit must have explicit behavior when
live results prevent reclamation; do not evict live data or silently exceed the
limit. Caller-retained result memory and reusable context capacity must have
clear, separate accounting.

Verify topology and completeness against independent tree oracles, boundary
navigation, scan-limit accounting, multiple-region LOUDS scans, retained result
lifetimes, and interleaved views/iterators. Benchmark native decoding and repeated
result consumption against existing paths; Python scalar-call overhead is a
separate measurement. Record any meaningful performance tradeoff rather than
assuming the interface fits the accepted 10–15% tolerance.
