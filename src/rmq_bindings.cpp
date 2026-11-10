#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <pixie/io/file_output_sink.h>
#include <pixie/io/mapped_file.h>
#include <pixie/rmq/cartesian_hybrid_btree.h>
#include <pixie/rmq/cartesian_rmm.h>
#include <pixie/rmq/hybrid_btree.h>
#include <pixie/rmq/segment_tree.h>
#include <pixie/rmq/sparse_table.h>

#include <fstream>
#include <memory>
#include <variant>

namespace nb = nanobind;
namespace {
using Value = std::int64_t;
using Serializable = pixie::rmq::CartesianHybridBTree<Value>;
using Index = std::variant<std::unique_ptr<Serializable>,
                           std::unique_ptr<pixie::rmq::SparseTable<Value>>,
                           std::unique_ptr<pixie::rmq::SegmentTree<Value>>,
                           std::unique_ptr<pixie::rmq::HybridBTree<Value>>,
                           std::unique_ptr<pixie::rmq::CartesianRmM<Value>>,
                           std::unique_ptr<pixie::rmq::CartesianBTree<Value>>>;
struct Rmq {
  // Heap-owned state keeps source addresses stable across wrapper moves.
  struct State {
    const std::vector<Value> values;
    std::string implementation;
    Index index;  // Destroy the borrowing index before its source values.
    explicit State(std::vector<Value> v) : values(std::move(v)) {}
  };
  std::shared_ptr<State> state;
  explicit Rmq(std::shared_ptr<State> value) : state(std::move(value)) {}
  Rmq(std::vector<Value> values, const std::string& implementation)
      : state(std::make_shared<State>(std::move(values))) {
    state->implementation = implementation;
    auto source = std::span<const Value>(state->values);
    if (implementation == "cartesian-hybrid-btree")
      state->index = std::make_unique<Serializable>(source);
    else if (implementation == "sparse-table")
      state->index = std::make_unique<pixie::rmq::SparseTable<Value>>(source);
    else if (implementation == "segment-tree")
      state->index = std::make_unique<pixie::rmq::SegmentTree<Value>>(source);
    else if (implementation == "hybrid-btree")
      state->index = std::make_unique<pixie::rmq::HybridBTree<Value>>(source);
    else if (implementation == "cartesian-rmm")
      state->index = std::make_unique<pixie::rmq::CartesianRmM<Value>>(source);
    else if (implementation == "cartesian-btree")
      state->index =
          std::make_unique<pixie::rmq::CartesianBTree<Value>>(source);
    else
      throw std::invalid_argument("unknown RMQ implementation: " +
                                  implementation);
  }
  size_t arg_min(int64_t left, int64_t right) const {
    if (left < 0 || right <= left ||
        static_cast<uint64_t>(right) > state->values.size())
      throw nb::index_error("range must satisfy 0 <= left < right <= len(rmq)");
    return std::visit(
        [&](const auto& index) { return index->arg_min(left, right); },
        state->index);
  }
  void save(const std::filesystem::path& path) const {
    auto* index = std::get_if<std::unique_ptr<Serializable>>(&state->index);
    if (!index)
      throw std::invalid_argument(
          "only cartesian-hybrid-btree supports serialization, as in the CLI");
    pixie::io::FileOutputSink sink(path);
    pixie::BinaryWriter writer(sink);
    (*index)->serialize(writer);
    writer.finish();
  }
  static Rmq load(const std::filesystem::path& path,
                  std::vector<Value> values,
                  const std::string& mode,
                  const std::string& validation) {
    if (mode != "ram" && mode != "mmap")
      throw std::invalid_argument("load_mode must be 'ram' or 'mmap'");
    if (validation != "full" && validation != "quick")
      throw std::invalid_argument("validation must be 'full' or 'quick'");
    auto state = std::make_shared<State>(std::move(values));
    state->implementation = "cartesian-hybrid-btree";
    auto decode = [&](std::span<const std::byte> bytes) {
      pixie::BinaryReader reader(bytes);
      auto restored = Serializable::deserialize(
          reader, std::span<const Value>(state->values),
          validation == "full" ? pixie::DeserializationValidation::kFull
                               : pixie::DeserializationValidation::kQuick);
      if (!reader.empty())
        throw std::invalid_argument("trailing bytes after RMQ artifact");
      state->index = std::make_unique<Serializable>(std::move(restored));
    };
    if (mode == "mmap") {
      pixie::io::MappedFile mapping(path);
      decode(mapping.as_bytes());
    } else {
      std::ifstream file(path, std::ios::binary | std::ios::ate);
      if (!file)
        throw std::runtime_error("cannot open RMQ artifact: " + path.string());
      const auto length = file.tellg();
      if (length < 0)
        throw std::runtime_error("cannot determine RMQ artifact size");
      std::vector<std::byte> bytes(static_cast<size_t>(length));
      file.seekg(0);
      if (!file.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("cannot read RMQ artifact");
      decode(bytes);
    }
    return Rmq(std::move(state));
  }
};
}  // namespace

void bind_rmq(nb::module_& m) {
  nb::class_<Rmq>(
      m, "RMQ",
      R"doc(Build an immutable range-minimum index over owned signed 64-bit values.

Parameters
----------
values : sequence of int
    Values to copy and index. Empty input is allowed; it has no valid queries.
implementation : str, optional
    CLI implementation name: cartesian-hybrid-btree (default), sparse-table,
    segment-tree, hybrid-btree, cartesian-rmm or cartesian-btree.
    Only cartesian-hybrid-btree supports save/load.

Notes
-----
Ranges are zero-based and half-open. Ties select the first minimum position.
The default matches CLI artifact construction, not its direct-query default.)doc")
      .def(nb::init<std::vector<Value>, const std::string&>(),
           nb::arg("values"), nb::kw_only(),
           nb::arg("implementation") = "cartesian-hybrid-btree",
           R"doc(Copy values and construct the selected native index.

Parameters
----------
values : sequence of int
    Signed 64-bit values; later changes to the input do not affect this index.
implementation : str, optional
    CLI implementation name; defaults to serializable cartesian-hybrid-btree.

Raises
------
ValueError
    The implementation name is unknown.)doc")
      .def(
          "__len__", [](const Rmq& r) { return r.state->values.size(); },
          "Return the number of indexed values.")
      .def_prop_ro(
          "implementation",
          [](const Rmq& r) { return r.state->implementation; },
          "str: CLI name of the native index implementation.")
      .def_prop_ro(
          "values", [](const Rmq& r) { return r.state->values; },
          "list of int: Independent copy of the source values, in original "
          "order.")
      .def_prop_ro(
          "memory_usage_bytes",
          [](const Rmq& r) {
            return std::visit(
                [](const auto& index) { return index->memory_usage_bytes(); },
                r.state->index);
          },
          "int: Native auxiliary index bytes, excluding the owned source "
          "values.")
      .def("arg_min", &Rmq::arg_min, nb::arg("left"), nb::arg("right"),
           R"doc(Return the first minimum position in a half-open range.

Parameters
----------
left : int
    Inclusive zero-based start; must satisfy 0 <= left < right.
right : int
    Exclusive end; must not exceed len(rmq).

Returns
-------
int
    Absolute position of the first minimum, not an offset from left.

Raises
------
IndexError
    The range is empty, reversed or outside the source.)doc")
      .def(
          "range_min",
          [](const Rmq& r, int64_t left, int64_t right) {
            return r.state->values[r.arg_min(left, right)];
          },
          nb::arg("left"), nb::arg("right"),
          R"doc(Return the minimum value in a half-open range.

Parameters
----------
left : int
    Inclusive zero-based start; must satisfy 0 <= left < right.
right : int
    Exclusive end; must not exceed len(rmq).

Returns
-------
int
    Minimum source value in [left, right).

Raises
------
IndexError
    The range is empty, reversed or outside the source.)doc")
      .def("save", &Rmq::save, nb::arg("path"),
           R"doc(Write native RMQ metadata compatible with the Pixie CLI.

Parameters
----------
path : str or os.PathLike
    Output file to create or replace. Source values are not included; preserve
    them separately for load() or the CLI's --data option.

Raises
------
ValueError
    This implementation does not support serialization.
RuntimeError
    The output cannot be written.)doc")
      .def_static(
          "load", &Rmq::load, nb::arg("path"), nb::arg("values"), nb::kw_only(),
          nb::arg("load_mode") = "mmap", nb::arg("validation") = "full",
          R"doc(Load a native CLI-compatible index against a copy of its source values.

Parameters
----------
path : str or os.PathLike
    Native cartesian-hybrid-btree artifact containing exactly one index.
values : sequence of int
    Original signed 64-bit values, in the original order. Not stored in the file.
load_mode : {'ram', 'mmap'}, optional
    How to read the artifact; defaults to mmap. Both modes restore owned metadata
    into RAM and release the input buffer or mapping before returning.
validation : {'full', 'quick'}, optional
    Defaults to full: validate source-derived metadata as well as structure.
    Quick checks structure only and requires a trusted, matching source/artifact.
    Neither mode establishes source identity with a hash.

Returns
-------
RMQ
    Independent owning index; values and the artifact may be discarded afterward.

Raises
------
ValueError
    Invalid mode, malformed artifact, incompatible source or trailing bytes.
RuntimeError
    The artifact cannot be read.)doc");
}
