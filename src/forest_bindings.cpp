#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <pixie/decision_tree/import/catboost.h>
#include <pixie/decision_tree/import/lightgbm.h>
#include <pixie/decision_tree/import/xgboost.h>
#include <pixie/decision_tree/model.h>
#include <pixie/io/file_output_sink.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
namespace {
using namespace pixie::decision_tree;
using namespace nb::literals;

Optimization policy(const std::string& name) {
  if (name == "balanced")
    return Optimization::Balanced;
  if (name == "throughput")
    return Optimization::Throughput;
  if (name == "scalar")
    return Optimization::Scalar;
  throw std::invalid_argument(
      "optimization must be balanced, throughput or scalar");
}

// Copy parser-owned fields before calling the source-specific importer. Keep
// conversion errors local to the offending field, including integer overflow.
template <class T>
void field(const nb::dict& obj, const char* key, T& dest) {
  if (!obj.contains(key) || !nb::try_cast(obj[key], dest))
    throw std::invalid_argument(std::string("invalid or missing ") + key);
}

void read_tree(const nb::dict& d, LightGBMTree& t) {
  field(d, "is_linear", t.is_linear);
  field(d, "split_feature", t.split_feature);
  field(d, "decision_type", t.decision_type);
  field(d, "left_child", t.left_child);
  field(d, "right_child", t.right_child);
  field(d, "threshold", t.threshold);
  field(d, "leaf_value", t.leaf_value);
  field(d, "cat_boundaries", t.cat_boundaries);
  field(d, "cat_threshold", t.cat_threshold);
}

void read_tree(const nb::dict& d, XGBoostTree& t) {
  field(d, "left_children", t.left_children);
  field(d, "right_children", t.right_children);
  field(d, "split_indices", t.split_indices);
  field(d, "default_left", t.default_left);
  field(d, "split_type", t.split_type);
  field(d, "categories", t.categories);
  field(d, "categories_nodes", t.categories_nodes);
  field(d, "categories_segments", t.categories_segments);
  field(d, "categories_sizes", t.categories_sizes);
  field(d, "split_conditions", t.split_conditions);
  field(d, "base_weights", t.base_weights);
  field(d, "size_leaf_vector", t.size_leaf_vector);
}

void read_split(const nb::dict& d, CatBoostSplit& s) {
  field(d, "split_type", s.split_type);
  field(d, "float_feature_index", s.float_feature_index);
  field(d, "border", s.border);
}

void read_tree(const nb::dict& d, CatBoostTree& t) {
  if (d.contains("nodes")) {
    for (auto item : nb::cast<nb::list>(d["nodes"])) {
      auto node = nb::cast<nb::dict>(item);
      auto& n = t.nodes.emplace_back();
      if (node.contains("value")) {
        field(node, "value", n.value);
      } else {
        read_split(nb::cast<nb::dict>(node["split"]), n.split);
        field(node, "left", n.left);
        field(node, "right", n.right);
      }
    }
  } else {
    field(d, "leaf_values", t.leaf_values);
    for (auto item : nb::cast<nb::list>(d["splits"]))
      read_split(nb::cast<nb::dict>(item), t.splits.emplace_back());
  }
}

template <class T>
void common(const nb::dict& d, T& m) {
  field(d, "num_feature", m.num_feature);
  field(d, "feature_names", m.feature_names);
  field(d, "objective", m.objective);
  field(d, "extra", m.extra);
  for (auto item : nb::cast<nb::list>(d["trees"])) {
    try {
      read_tree(nb::cast<nb::dict>(item), m.trees.emplace_back());
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("tree " + std::to_string(m.trees.size() - 1) +
                                  ": " + e.what());
    }
  }
}

Model import_model(const std::string& source,
                   const nb::dict& d,
                   bool fuse,
                   const std::string& opt) {
  if (source == "lightgbm") {
    LightGBMModel m;
    common(d, m);
    field(d, "num_class", m.num_class);
    field(d, "num_tree_per_iteration", m.num_tree_per_iteration);
    field(d, "average_output", m.average_output);
    return ImportLightGBM(m, fuse, policy(opt));
  }
  if (source == "xgboost") {
    XGBoostModel m;
    common(d, m);
    field(d, "version", m.version);
    field(d, "tree_info", m.tree_info);
    field(d, "iteration_indptr", m.iteration_indptr);
    field(d, "booster", m.booster);
    field(d, "num_class", m.num_class);
    field(d, "num_target", m.num_target);
    field(d, "num_parallel_tree", m.num_parallel_tree);
    field(d, "base_score", m.base_score);
    field(d, "weight_drop", m.weight_drop);
    field(d, "recoded", m.recoded);
    return ImportXGBoost(m, fuse, policy(opt));
  }
  if (source == "catboost") {
    CatBoostModel m;
    common(d, m);
    field(d, "scale", m.scale);
    field(d, "bias", m.bias);
    for (auto item : nb::cast<nb::list>(d["float_features"])) {
      auto f = nb::cast<nb::dict>(item);
      auto& feature = m.float_features.emplace_back();
      field(f, "feature_index", feature.feature_index);
      field(f, "flat_feature_index", feature.flat_feature_index);
      field(f, "nan_value_treatment", feature.nan_value_treatment);
    }
    return ImportCatBoost(m, fuse, policy(opt));
  }
  throw std::invalid_argument("unknown model source");
}

Model restore(nb::bytes data,
              const std::string& opt,
              std::optional<bool> fuse) {
  pixie::BinaryReader reader(
      std::as_bytes(std::span(data.c_str(), data.size())));
  auto model = Model::deserialize(reader, policy(opt), fuse);
  if (!reader.empty())
    throw std::invalid_argument("trailing bytes after forest archive");
  return model;
}

void save(const Model& model,
          const std::filesystem::path& path,
          const std::string& format,
          bool include_metadata) {
  ArchiveFormat kind;
  if (format == "logical")
    kind = ArchiveFormat::Logical;
  else if (format == "throughput")
    kind = ArchiveFormat::Throughput;
  else if (format == "balanced")
    kind = ArchiveFormat::Balanced;
  else
    throw std::invalid_argument(
        "format must be logical, throughput or balanced");
  pixie::io::FileOutputSink sink(path);
  pixie::BinaryWriter writer(sink);
  model.serialize(writer, kind, include_metadata);
  writer.finish();
}

template <class T>
using Matrix =
    nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

size_t prefix_width(const Model& model, size_t limit) {
  if (limit > model.tree_count())
    throw std::invalid_argument("tree_limit exceeds tree_count");
  return model.tree_output_offsets()[limit];
}

template <class T>
void score_rows(const Model& model,
                std::span<const T> rows,
                size_t n,
                size_t width,
                std::span<double> out,
                size_t limit,
                bool per_tree,
                bool accurate) {
  const auto a = reinterpret_cast<uintptr_t>(rows.data());
  const auto b = reinterpret_cast<uintptr_t>(out.data());
  if (!rows.empty() && !out.empty() &&
      (a <= b ? b - a < rows.size_bytes() : a - b < out.size_bytes()))
    throw std::invalid_argument("out must not overlap the input");
  if (per_tree)
    model.predict_per_tree(rows, n, width, out, limit);
  else
    model.predict(rows, n, width, out,
                  accurate ? Accumulation::Accurate : Accumulation::Fast,
                  limit);
}

template <class T>
void score(const Model& model,
           Matrix<const T> x,
           nb::ndarray<nb::numpy, double, nb::c_contig, nb::device::cpu> y,
           size_t limit,
           bool per_tree,
           bool accurate) {
  if (reinterpret_cast<uintptr_t>(x.data()) % alignof(T) ||
      reinterpret_cast<uintptr_t>(y.data()) % alignof(double))
    throw std::invalid_argument("unaligned array");
  const auto columns =
      per_tree ? prefix_width(model, limit) : model.output_count();
  const bool scalar = !per_tree && columns == 1;
  if (y.ndim() != (scalar ? 1u : 2u) || x.shape(0) != y.shape(0) ||
      (!scalar && y.shape(1) != columns))
    throw std::invalid_argument("incorrect output shape");
  score_rows<T>(model, {x.data(), x.size()}, x.shape(0), x.shape(1),
                {y.data(), y.size()}, limit, per_tree, accurate);
}

// Borrow only exact NumPy arrays. The buffer protocol needs no NumPy headers
// and the single-character formats exclude byte-swapped and structured data.
struct Buffer {
  Py_buffer view{};
  ~Buffer() { PyBuffer_Release(&view); }

  template <class T>
  bool ready(nb::handle array) {
    if (PyObject_GetBuffer(array.ptr(), &view, PyBUF_STRIDES | PyBUF_FORMAT)) {
      if (!PyErr_ExceptionMatches(PyExc_ValueError) &&
          !PyErr_ExceptionMatches(PyExc_BufferError))
        throw nb::python_error();
      PyErr_Clear();
      return false;
    }
    return view.format[0] == (std::is_same_v<T, float> ? 'f' : 'd') &&
           !view.format[1] && view.itemsize == sizeof(T) &&
           reinterpret_cast<uintptr_t>(view.buf) % alignof(T) == 0 &&
           PyBuffer_IsContiguous(&view, 'C');
  }
};

template <class T>
nb::object predict_dense(const Model& model,
                         nb::handle x,
                         nb::handle out,
                         nb::handle empty) {
  Buffer input, output;
  if (!input.ready<T>(x) || input.view.ndim != 2 ||
      size_t(input.view.shape[1]) != model.feature_count())
    return {};
  const size_t n = input.view.shape[0];
  const auto columns = model.output_count();
  nb::object result =
      out.is_none()
          ? (columns == 1 ? empty(n) : empty(nb::make_tuple(n, columns)))
          : nb::borrow(out);
  const auto& y = output.view;
  if (!output.ready<double>(result) || y.readonly ||
      y.ndim != (columns == 1 ? 1 : 2) || size_t(y.shape[0]) != n ||
      (columns != 1 && size_t(y.shape[1]) != columns))
    return {};
  score_rows<T>(model,
                {static_cast<const T*>(input.view.buf),
                 size_t(input.view.len) / sizeof(T)},
                n, model.feature_count(),
                {static_cast<double*>(y.buf), size_t(y.len) / sizeof(double)},
                model.tree_count(), false, false);
  return result;
}

// Cache NumPy references on the bound method, under the GIL, only after
// prediction is requested. Loading archives does not require NumPy.
struct Predict {
  mutable nb::object array, empty;

  nb::object operator()(const Model& model,
                        nb::handle x,
                        nb::handle limit,
                        nb::handle accumulation,
                        nb::handle out,
                        nb::handle missing) const {
    if (!array.is_valid()) {
      auto np = nb::module_::import_("numpy");
      empty = np.attr("empty");
      array = np.attr("ndarray");
    }
    if (x.type().is(array) && (out.is_none() || out.type().is(array)) &&
        limit.is_none() && missing.is_none() &&
        PyUnicode_CheckExact(accumulation.ptr()) &&
        PyUnicode_CompareWithASCIIString(accumulation.ptr(), "fast") == 0) {
      auto result = model.is_float32()
                        ? predict_dense<float>(model, x, out, empty)
                        : predict_dense<double>(model, x, out, empty);
      if (result.is_valid())
        return result;
    }
    return nb::find(&model).attr("_predict")(x, limit, out, missing, false,
                                             accumulation);
  }
};

template <class T>
auto copy_values(std::span<const T> values) {
  return std::vector<T>(values.begin(), values.end());
}
}  // namespace

void bind_forest(nb::module_& m) {
  nb::class_<Model>(
      m, "DecisionForest",
      R"doc(Score raw margins with an immutable, single-threaded forest.

Use ``load`` for a native archive or external export, or ``from_model``
to export a fitted object. The forest owns its data. Prediction requires
NumPy (the forest extra) and does not apply an objective transform.)doc")
      .def_static("_restore", &restore)
      .def_static("_import", &import_model)
      .def("_prefix_width", &prefix_width)
      .def(
          "predict", Predict{}, "x"_a.none(), nb::kw_only(),
          "tree_limit"_a = nb::none(), "accumulation"_a.none() = "fast",
          "out"_a = nb::none(), "sparse_missing"_a = nb::none(),
          R"doc(Compute raw margins as bias plus scale times weighted tree sums.

Parameters
----------
x : array-like or SciPy sparse matrix
    Real numeric matrix of shape (N, feature_count) in training order.
    With default options, aligned C-contiguous plain NumPy arrays of model
    precision go directly to the native scorer. Other inputs are normalized
    as needed. Use NaNs rather than masks and numeric category IDs rather
    than labels (XGBoost: integers in [0, 2**24)). Names are ignored.
    Use ``validate_input`` separately to check them.
tree_limit : int, optional
    Use the first k physical trees, from 0 to tree_count (default all).
    Zero returns the bias. Prefixes are not renormalized.
accumulation : {'fast', 'accurate'}, optional
    Double summation mode, fast by default.
out : numpy.ndarray, optional
    Writable, aligned, C-contiguous float64 result, separate from x.
sparse_missing : {'nan', 'zero'}, optional
    Fill absent sparse entries in batches of 1024 rows. Defaults to NaN
    for XGBoost and zero for LightGBM. Required otherwise for sparse data.

Returns
-------
numpy.ndarray
    Float64 scores of shape (N,) for one output or (N, output_count)
    otherwise. Returns out itself when supplied.

Raises
------
ValueError
    For an invalid shape, layout, prefix or option.
TypeError
    For an incompatible dtype or noninteger prefix.)doc")
      .def("_score", &score<float>, "x"_a.noconvert(), "out"_a.noconvert(),
           "limit"_a, "per_tree"_a, "accurate"_a)
      .def("_score", &score<double>, "x"_a.noconvert(), "out"_a.noconvert(),
           "limit"_a, "per_tree"_a, "accurate"_a)
      .def("save", &save, "path"_a, nb::kw_only(), "format"_a = "logical",
           "include_metadata"_a = true,
           R"doc(Write a native Pixie forest archive.

Parameters
----------
path : str or path-like
    Destination file, replaced if it exists.
format : {'logical', 'throughput', 'balanced'}, optional
    Logical by default. Optimized archives are independent of load policy.
include_metadata : bool, optional
    Keep source, names and objective by default. Dense scores do not depend on them.

Raises
------
ValueError
    If the archive format is unknown.)doc")
      .def_prop_ro("feature_count", &Model::feature_count,
                   "int : Number of positional input columns.")
      .def_prop_ro("tree_count", &Model::tree_count,
                   "int : Number of physical trees.")
      .def_prop_ro("output_count", &Model::output_count,
                   "int : Number of raw scores per row.")
      .def_prop_ro("scale", &Model::scale,
                   "float : Multiplier applied before adding bias.")
      .def_prop_ro("fuse_weights", &Model::fuse_weights,
                   "bool : Whether leaf values already include tree weights.")
      .def_prop_ro("is_oblivious", &Model::is_oblivious,
                   "bool : Whether the engine uses symmetric levels.")
      .def_prop_ro(
          "precision",
          [](const Model& f) { return f.is_float32() ? "float32" : "float64"; },
          "str : Input and split precision.")
      .def_prop_ro(
          "tree_output_offsets",
          [](const Model& f) { return copy_values(f.tree_output_offsets()); },
          "list of int : Copy of per-tree column offsets, including the final "
          "end.")
      .def_prop_ro(
          "tree_outputs",
          [](const Model& f) { return copy_values(f.tree_outputs()); },
          "list of int : Copy of each tree's first zero-based output channel.")
      .def_prop_ro(
          "weights", [](const Model& f) { return copy_values(f.weights()); },
          "list of float : Copy of aggregation weights, all ones when fused.")
      .def_prop_ro(
          "bias", [](const Model& f) { return copy_values(f.bias()); },
          "list of float : Copy of additive margins by channel.")
      .def_prop_ro(
          "source", [](const Model& f) { return f.metadata().source; },
          "str : Source framework or an empty string if unavailable.")
      .def_prop_ro(
          "feature_names",
          [](const Model& f) { return f.metadata().feature_names; },
          "list of str : Copy of positional names, empty if unavailable.")
      .def_prop_ro(
          "objective", [](const Model& f) { return f.metadata().objective; },
          "str : Source objective or an empty string if unavailable.")
      .def_prop_ro(
          "extra", [](const Model& f) { return f.metadata().extra; },
          "str : Optional source metadata, empty if unavailable.");
}
