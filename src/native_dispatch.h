#pragma once

#include <pixie/tree/bp.h>
#include <pixie/tree/dfuds.h>
#include <algorithm>
#include <string>
#include <type_traits>
#include <variant>

using LOUDS = pixie::tree::LoudsTree<>;
using BP = pixie::tree::BPTree<pixie::RmMBTree<>>;
using DFUDS = pixie::tree::DFUDSTree<pixie::RmMBTree<>>;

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
  auto name(pixie::tree::TreeNode n) const {                \
    return visit([&](const auto& t) { return t.name(n); }); \
  }
  NAV_METHOD(degree)
  NAV_METHOD(is_leaf)
  NAV_METHOD(is_root)
  NAV_METHOD(is_last_child)
  NAV_METHOD(parent)
  NAV_METHOD(next_sibling)
#undef NAV_METHOD
  // Python checks source ownership before forwarding a handle here.
  bool contains(pixie::tree::TreeNode n) const { return n.number < size(); }
  bool children_complete(pixie::tree::TreeNode) const { return true; }
  auto represented_children(pixie::tree::TreeNode n) const {
    std::vector<pixie::tree::TreeNode> children;
    for_each_child(n, [&](auto c) { children.push_back(c); });
    return children;
  }
  std::optional<pixie::tree::TreeNode> represented_parent(
      pixie::tree::TreeNode n) const {
    return parent(n);
  }
  auto child(pixie::tree::TreeNode n, size_t i) const {
    return visit([&](const auto& t) { return t.child(n, i); });
  }
  template <class F>
  void for_each_child(pixie::tree::TreeNode n, F&& f) const {
    visit([&](const auto& t) { t.for_each_child(n, f); });
  }
  std::string bp_topology(size_t start, size_t count) const {
    return visit([&](const auto& t) { return t.parentheses(start, count); });
  }
  // Render logical bits; LOUDS adds a display-only opening at source offset
  // zero.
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
  NativeNodeView navigate(pixie::tree::TreeNode node) const;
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
inline NativeNodeView NativeTree::navigate(pixie::tree::TreeNode n) const {
  return visit([&](const auto& t) { return NativeNodeView(t.navigate(n)); });
}
template <class T>
using IndexOf = pixie::tree::RootNavigationIndex<T>;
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
  auto name(pixie::tree::TreeNode n) const {                \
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
using DecodedOf =
    decltype(std::declval<pixie::tree::TreeTraversalContext<T>&>().fetch(
        std::declval<pixie::tree::TreeNode>(),
        size_t{}));
using SourceNode = pixie::tree::TreeNode;
struct NativeDecoded {
  std::variant<DecodedOf<LOUDS>, DecodedOf<BP>, DecodedOf<DFUDS>> data;
  size_t limit;
  template <class T>
  NativeDecoded(T part, size_t bits) : data(std::move(part)), limit(bits) {}
  template <class F>
  decltype(auto) visit(F&& f) const {
    return std::visit(f, data);
  }

  size_t size() const {
    return visit([](const auto& t) { return t.size(); });
  }
  size_t memory_usage_bytes() const {
    return visit([](const auto& t) { return t.memory_usage_bytes(); });
  }
  std::optional<SourceNode> root() const {
    return visit([](const auto& t) -> std::optional<SourceNode> {
      if (t.empty())
        return {};
      return t.source_node(t.root());
    });
  }
  // Fetched nodes follow their source numbering in every encoding.
  static size_t lookup(const auto& t, SourceNode n) {
    auto nodes = t.nodes();
    auto it = std::ranges::lower_bound(
        nodes, n.number, {}, [&](auto i) { return t.source_node(i).number; });
    return it != nodes.end() && t.source_node(*it) == n ? *it : t.size();
  }
  static size_t checked_local(const auto& t, SourceNode n) {
    auto i = lookup(t, n);
    if (i == t.size())
      throw std::out_of_range("node outside fetched part");
    return i;
  }
  bool contains(SourceNode n) const {
    return visit([&](const auto& t) { return lookup(t, n) != t.size(); });
  }
  bool children_complete(SourceNode n) const {
    return visit([&](const auto& t) {
      return t.children_complete(checked_local(t, n));
    });
  }
  auto represented_children(SourceNode n) const {
    return visit([&](const auto& t) {
      std::vector<SourceNode> children;
      t.for_each_child(checked_local(t, n),
                       [&](auto i) { children.push_back(t.source_node(i)); });
      return children;
    });
  }
  std::optional<SourceNode> represented_parent(SourceNode n) const {
    return visit([&](const auto& t) -> std::optional<SourceNode> {
      auto i = checked_local(t, n);
      if (t.is_root(i) && !t.source_tree().is_root(n))
        return {};
      return t.source_node(t.parent(i));
    });
  }
  void for_each_node(auto&& f) const {
    visit([&](const auto& t) {
      for (auto i : t.nodes())
        f(t.source_node(i));
    });
  }
  void events(auto&& f) const {
    visit([&](const auto& t) {
      if (t.empty())
        return;
      auto i = t.root();
      for (;;) {
        f(t.source_node(i), true);
        if (!t.is_leaf(i)) {
          i = t.first_child(i);
          continue;
        }
        for (;;) {
          f(t.source_node(i), false);
          if (t.is_root(i))
            return;
          if (!t.is_last_child(i)) {
            i = t.next_sibling(i);
            break;
          }
          i = t.parent(i);
        }
      }
    });
  }
  size_t scanned_bits() const {
    return visit([&](const auto& t) {
      size_t bits = 0;
      if constexpr (std::is_same_v<std::decay_t<decltype(t)>, DecodedOf<BP>>) {
        for (auto i : t.nodes())
          bits += 1 + t.children_complete(i);
        // A capacity stop reads the next opening before refusing a new record.
        if (!t.empty() && !t.children_complete(t.root()) && bits < limit)
          ++bits;
      } else {
        // Each unary record spans degree ones and its terminating zero.
        for (auto i : t.nodes())
          bits += 1 + t.source_tree().degree(t.source_node(i));
      }
      return std::min(bits, limit);
    });
  }
  size_t scanned_regions() const {
    return visit([](const auto& t) -> size_t {
      size_t regions = !t.empty();
      if constexpr (std::is_same_v<std::decay_t<decltype(t)>,
                                   DecodedOf<LOUDS>>) {
        for (auto i : t.nodes())
          regions += !t.is_leaf(i);
      }
      return regions;
    });
  }
};
template <class T>
using ContextOf = pixie::tree::TreeTraversalContext<T>;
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
  CONTEXT_METHOD(scan_scratch_bytes)
#undef CONTEXT_METHOD
  std::shared_ptr<const NativeDecoded> retained;
  void clear() { retained.reset(); }
  size_t retained_bytes() const {
    return retained && retained->size() ? retained->memory_usage_bytes() : 0;
  }
  size_t memory_usage_bytes() const {
    return std::visit([](const auto& t) { return t->memory_usage_bytes(); },
                      data) +
           retained_bytes();
  }
  auto scan(SourceNode node, size_t bits) {
    return std::visit(
        [&](auto& t) {
          return std::make_shared<const NativeDecoded>(t->fetch(node, bits),
                                                       bits);
        },
        data);
  }
  auto fetch(SourceNode node, size_t bits) {
    retained = scan(node, bits);
    return retained;
  }
};
