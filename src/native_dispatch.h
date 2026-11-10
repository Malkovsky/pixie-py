#pragma once

#include <pixie/tree/bp.h>
#include <pixie/tree/dfuds.h>
#include <algorithm>
#include <string>
#include <type_traits>
#include <variant>

using LOUDS = pixie::LoudsTree<>;
using BP = pixie::BPTree<pixie::RmMBTree<>>;
using DFUDS = pixie::DFUDSTree<pixie::RmMBTree<>>;

template <class... T>
using Alternatives = std::variant<std::shared_ptr<const T>...>;
template <class V>
struct Navigation {
  V data;
  template <class F>
  decltype(auto) visit(F&& f) const {
    return std::visit([&](const auto& t) -> decltype(auto) { return f(*t); },
                      data);
  }
  size_t size() const {
    return visit([](const auto& t) { return t.size(); });
  }
  auto root() const {
    return visit([](const auto& t) { return t.root(); });
  }
#define NAV_METHOD(name)                                    \
  auto name(pixie::TreeNode n) const {                      \
    return visit([&](const auto& t) { return t.name(n); }); \
  }
  NAV_METHOD(degree)
  NAV_METHOD(is_leaf)
  NAV_METHOD(is_root)
  NAV_METHOD(is_last_child)
  NAV_METHOD(parent)
  NAV_METHOD(next_sibling)
  NAV_METHOD(contains)
  NAV_METHOD(children_complete)
  NAV_METHOD(represented_children)
  NAV_METHOD(represented_parent)
#undef NAV_METHOD
  auto child(pixie::TreeNode n, size_t i) const {
    return visit([&](const auto& t) { return t.child(n, i); });
  }
  template <class F>
  void for_each_child(pixie::TreeNode n, F&& f) const {
    visit([&](const auto& t) { t.for_each_child(n, f); });
  }
  std::string bp_topology(size_t start, size_t count) const {
    return visit([&](const auto& t) { return t.parentheses(start, count); });
  }
  // Render logical bits; LOUDS adds a display-only opening at source offset zero.
  std::string parentheses(size_t start, size_t count) const {
    return visit([&](const auto& t) {
      using T = std::decay_t<decltype(t)>;
      constexpr bool is_bp =
          std::is_same_v<T, BP> || std::is_same_v<T, BP::TreeView>;
      const size_t bits = t.size() ? 2 * t.size() - (is_bp ? 0 : 1) : 0;
      if (start >= bits)
        return std::string{};
      count = std::min(count, bits - start);
      const auto words = t.encoding_words();
      std::string result(count, ')');
      for (size_t i = 0; i < count; ++i) {
        const size_t bit = start + i;
        if ((words[bit / 64] >> (bit % 64)) & 1)
          result[i] = '(';
      }
      constexpr bool is_louds =
          std::is_same_v<T, LOUDS> || std::is_same_v<T, LOUDS::TreeView>;
      if constexpr (is_louds) {
        if (start == 0 && count != 0)
          result.insert(result.begin(), '(');
      }
      return result;
    });
  }
};
struct NativeView;
struct NativeNodeView;
struct NativeTree : Navigation<Alternatives<LOUDS, BP, DFUDS>> {
  using TreeView = NativeView;
  using NodeView = NativeNodeView;
  NativeTree(std::span<const uint64_t> words, size_t n) {
    data = std::make_shared<LOUDS>(words, n);
  }
  template <class T>
  explicit NativeTree(T tree) {
    data = std::make_shared<T>(std::move(tree));
  }
  template <class T>
  T convert() const {
    return visit([](const auto& tree) { return T(tree); });
  }
  NativeNodeView navigate(pixie::TreeNode node) const;
};
struct NativeView
    : Navigation<Alternatives<LOUDS::TreeView, BP::TreeView, DFUDS::TreeView>> {
  explicit NativeView(const NativeTree& tree) {
    tree.visit([&](const auto& t) {
      using View = typename std::decay_t<decltype(t)>::TreeView;
      data = std::make_shared<View>(t.encoding_words(), t.size());
    });
  }
};
struct NativeNodeView {
  std::variant<LOUDS::NodeView, BP::NodeView, DFUDS::NodeView> data;
  template <class T>
  explicit NativeNodeView(T view) : data(std::move(view)) {}
#define VIEW_METHOD(name)                                            \
  auto name() const {                                                \
    return std::visit([](const auto& v) { return v.name(); }, data); \
  }
  VIEW_METHOD(node)
  VIEW_METHOD(degree)
  VIEW_METHOD(parent)
#undef VIEW_METHOD
  template <class F>
  void for_each_child(F&& f) const {
    std::visit([&](const auto& v) { v.for_each_child(f); }, data);
  }
};
inline NativeNodeView NativeTree::navigate(pixie::TreeNode n) const {
  return visit([&](const auto& t) { return NativeNodeView(t.navigate(n)); });
}
template <class T>
using IndexOf = pixie::RootNavigationIndex<T>;
struct NativeIndex {
  Alternatives<IndexOf<LOUDS>, IndexOf<BP>, IndexOf<DFUDS>> data;
  const NativeTree* source;
  NativeIndex(const NativeTree& tree, size_t budget) : source(&tree) {
    tree.visit([&](const auto& t) {
      data = std::make_shared<IndexOf<std::decay_t<decltype(t)>>>(t, budget);
    });
  }
  template <class F>
  decltype(auto) visit(F&& f) const {
    return std::visit([&](const auto& t) -> decltype(auto) { return f(*t); },
                      data);
  }
#define INDEX_METHOD(name)                                  \
  auto name(pixie::TreeNode n) const {                      \
    return visit([&](const auto& t) { return t.name(n); }); \
  }
  INDEX_METHOD(contains)
  INDEX_METHOD(children_complete)
  INDEX_METHOD(represented_children)
  INDEX_METHOD(represented_parent)
#undef INDEX_METHOD
  size_t memory_usage_bytes() const {
    return visit([](const auto& t) { return t.memory_usage_bytes(); });
  }
};
template <class T>
using DecodedOf = pixie::DecodedTree<T>;
struct NativeDecoded {
  Alternatives<DecodedOf<LOUDS>, DecodedOf<BP>, DecodedOf<DFUDS>> data;
  template <class T>
  explicit NativeDecoded(std::shared_ptr<const T> value)
      : data(std::move(value)) {}
  template <class F>
  decltype(auto) visit(F&& f) const {
    return std::visit([&](const auto& t) -> decltype(auto) { return f(*t); },
                      data);
  }
#define DECODED_METHOD(name)                              \
  auto name() const {                                     \
    return visit([](const auto& t) { return t.name(); }); \
  }
  DECODED_METHOD(size)
  DECODED_METHOD(root)
  DECODED_METHOD(scanned_bits)
  DECODED_METHOD(scanned_regions)
  DECODED_METHOD(memory_usage_bytes)
#undef DECODED_METHOD
#define PARTIAL_METHOD(name)                                \
  auto name(pixie::TreeNode n) const {                      \
    return visit([&](const auto& t) { return t.name(n); }); \
  }
  PARTIAL_METHOD(contains)
  PARTIAL_METHOD(children_complete)
  PARTIAL_METHOD(represented_children)
  PARTIAL_METHOD(represented_parent)
#undef PARTIAL_METHOD
  template <class F>
  void for_each_node(F&& f) const {
    visit([&](const auto& t) { t.for_each_node(f); });
  }
  template <class F>
  void events(F&& f) const {
    visit([&](const auto& t) { t.events(f); });
  }
};
template <class T>
using ContextOf = pixie::TreeTraversalContext<T>;
struct NativeContext {
  std::variant<std::unique_ptr<ContextOf<LOUDS>>,
               std::unique_ptr<ContextOf<BP>>,
               std::unique_ptr<ContextOf<DFUDS>>>
      data;
  NativeContext(const NativeTree& tree,
                size_t budget,
                const NativeIndex* index) {
    if (index && index->source != &tree)
      throw std::invalid_argument("root index belongs to another tree");
    tree.visit([&](const auto& t) {
      using T = std::decay_t<decltype(t)>;
      const auto* native_index =
          index ? std::get<std::shared_ptr<const IndexOf<T>>>(index->data).get()
                : nullptr;
      data = std::make_unique<ContextOf<T>>(t, budget, native_index);
    });
  }
#define CONTEXT_METHOD(name)                                          \
  auto name() const {                                                 \
    return std::visit([](const auto& t) { return t->name(); }, data); \
  }
  CONTEXT_METHOD(clear)
  CONTEXT_METHOD(scan_scratch_bytes)
  CONTEXT_METHOD(retained_bytes)
  CONTEXT_METHOD(memory_usage_bytes)
#undef CONTEXT_METHOD
#define SCAN_METHOD(name)                                                    \
  auto name(pixie::TreeNode node, size_t bits) {                             \
    return std::visit(                                                       \
        [&](auto& t) {                                                       \
          return std::make_shared<const NativeDecoded>(t->name(node, bits)); \
        },                                                                   \
        data);                                                               \
  }
  SCAN_METHOD(scan)
  SCAN_METHOD(fetch)
#undef SCAN_METHOD
};
