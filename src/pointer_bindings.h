#pragma once

// Mutable Python construction adapter. Allocations stay stable as nodes append.
struct PointerNative {
  struct Record {
    size_t id;
    Record* parent;
    Record* first = nullptr;
    Record* last = nullptr;
    Record* next = nullptr;
  };
  using Node = const Record*;
  std::vector<std::unique_ptr<Record>> nodes;
  explicit PointerNative(const std::vector<std::vector<size_t>>& adjacency) {
    for (size_t i = 0; i < adjacency.size(); ++i)
      nodes.push_back(std::make_unique<Record>(Record{i, nullptr}));
    for (size_t i = 0; i < adjacency.size(); ++i) {
      auto* parent = nodes[i].get();
      parent->parent = nodes[adjacency[i][0]].get();
      for (size_t j = 1; j < adjacency[i].size(); ++j) {
        auto* child = nodes[adjacency[i][j]].get();
        if (parent->last)
          parent->last->next = child;
        else
          parent->first = child;
        parent->last = child;
      }
    }
  }
  size_t add_node(int64_t parent_id) {
    if (parent_id < 0 || static_cast<uint64_t>(parent_id) >= nodes.size())
      throw nb::index_error("parent_id out of range");
    auto* parent = nodes[parent_id].get();
    auto child = std::make_unique<Record>(Record{nodes.size(), parent});
    auto* handle = child.get();
    nodes.push_back(
        std::move(child));  // Publish links only after allocation succeeds.
    if (parent->last)
      parent->last->next = handle;
    else
      parent->first = handle;
    parent->last = handle;
    return handle->id;
  }
  size_t size() const { return nodes.size(); }
  Node root() const { return nodes.front().get(); }
  size_t node_number(Node n) const { return n->id; }
  bool is_root(Node n) const { return n == root(); }
  bool is_leaf(Node n) const { return !n->first; }
  bool is_last_child(Node n) const { return !n->next; }
  Node parent(Node n) const { return n->parent; }
  Node first_child(Node n) const { return n->first ? n->first : n; }
  Node next_sibling(Node n) const { return n->next ? n->next : n; }
  size_t degree(Node n) const {
    size_t d = 0;
    for (auto c = n->first; c; c = c->next)
      ++d;
    return d;
  }
  Node child(Node n, size_t i) const {
    auto c = n->first;
    while (i--)
      c = c->next;
    return c;
  }
  template <class F>
  void for_each_child(Node n, F&& f) const {
    for (auto c = n->first; c; c = c->next)
      f(c);
  }
};
using PointerOwner = std::shared_ptr<PointerNative>;
struct PointerNode {
  PointerOwner owner;
  PointerNative::Node handle;
};

// Validate before entering the unchecked native reference constructor.
struct PointerTree {
  PointerOwner owner;
  PointerTree() : PointerTree(std::vector<std::vector<int64_t>>(1)) {}
  explicit PointerTree(const std::vector<std::vector<std::int64_t>>& children) {
    const size_t n = children.size();
    if (!n)
      throw std::invalid_argument("a tree must contain a root");
    std::vector<std::vector<size_t>> adjacency(n);
    std::vector<bool> parent(n, false);
    parent[0] = true;
    for (auto& row : adjacency)
      row.push_back(0);
    for (size_t i = 0; i < n; ++i) {
      for (auto child : children[i]) {
        if (child < 0 || static_cast<uint64_t>(child) >= n || parent[child])
          throw std::invalid_argument(
              "invalid child list: out-of-range or repeated parent");
        parent[child] = true;
        adjacency[child][0] = i;
        adjacency[i].push_back(static_cast<size_t>(child));
      }
    }
    std::vector<size_t> queue{0};
    for (size_t i = 0; i < queue.size(); ++i)
      for (auto child : children[queue[i]])
        queue.push_back(child);
    if (queue.size() != n)
      throw std::invalid_argument(
          "child lists must form one tree rooted at zero");
    owner = std::make_shared<PointerNative>(adjacency);
  }
  static PointerTree from_bp(const std::string& text) {
    if (text.empty())
      reject_encoding(InputEncoding::BP, "BP input must not be empty");
    const bool binary = text.front() == '1' || text.front() == '0';
    const char open = binary ? '1' : '(', close = binary ? '0' : ')';
    std::vector<std::vector<int64_t>> children;
    std::vector<size_t> stack;
    for (char c : text) {
      if (c == open) {
        if (stack.empty() && !children.empty())
          reject_encoding(InputEncoding::BP,
              "BP input must describe exactly one tree");
        const size_t id = children.size();
        children.emplace_back();
        if (!stack.empty())
          children[stack.back()].push_back(id);
        stack.push_back(id);
      } else if (c == close) {
        if (stack.empty())
          reject_encoding(InputEncoding::BP, "unbalanced BP input");
        stack.pop_back();
      } else {
        reject_encoding(InputEncoding::BP,
            "BP input must contain only parentheses or only binary digits");
      }
    }
    if (!stack.empty())
      reject_encoding(InputEncoding::BP, "unbalanced BP input");
    return PointerTree(children);
  }
  PointerNative::Node checked(const PointerNode& n) const {
    if (owner != n.owner)
      throw std::invalid_argument("node belongs to another tree");
    return n.handle;
  }
  LoudsTree to_louds() const {
    return LoudsTree(std::make_shared<NativeTree>(LOUDS(*owner)));
  }
  std::string parentheses() const {
    std::string result;
    std::vector<std::pair<PointerNative::Node, bool>> stack{
        {owner->root(), true}};
    while (!stack.empty()) {
      auto [node, entering] = stack.back();
      stack.pop_back();
      result += entering ? '(' : ')';
      if (!entering)
        continue;
      stack.emplace_back(node, false);
      std::vector<PointerNative::Node> children;
      owner->for_each_child(node,
                            [&](auto child) { children.push_back(child); });
      for (auto it = children.rbegin(); it != children.rend(); ++it)
        stack.emplace_back(*it, true);
    }
    return result;
  }
};
