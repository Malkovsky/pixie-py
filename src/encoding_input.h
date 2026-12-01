#pragma once

#include <pixie/tree/ordered_adjacency.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

enum class InputEncoding { BP, DFUDS, LOUDS };

inline std::string_view encoding_hint(InputEncoding encoding) {
  switch (encoding) {
    case InputEncoding::BP:
      return "Expected BP: one balanced tree, using () or binary 10 "
             "(1=open, 0=close). Example: '(()())' or '110100' "
             "(a root with two leaves).";
    case InputEncoding::DFUDS:
      return "Expected native DFUDS: degree ones then zero, in preorder, "
             "without a leading sentinel. Example: '(()))' or '11000' "
             "(a root with two leaves). Use Tree.from_bp(...) for BP input.";
    case InputEncoding::LOUDS:
      return "Expected native LOUDS: degree ones then zero, in BFS order. "
             "Example: '(()))' or '11000' (a root with two leaves). "
             "The display-only leading opening is also accepted: '((()))' "
             "or '111000'. Use Tree.from_bp(...) for BP input.";
  }
  return {};
}

[[noreturn]] inline void reject_encoding(InputEncoding encoding,
                                         const std::string& reason) {
  throw std::invalid_argument(reason + ". " +
                              std::string(encoding_hint(encoding)));
}

inline pixie::tree::OrderedAdjacency parse_encoding_to_adjacency(
    const std::string& text,
    InputEncoding encoding) {
  if (text.empty())
    return pixie::tree::OrderedAdjacency(pixie::tree::OrderedAdjacency::Rows{});

  const bool binary = text.front() == '1' || text.front() == '0';
  const char one = binary ? '1' : '(', zero = binary ? '0' : ')';
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != one && text[i] != zero)
      reject_encoding(
          encoding,
          "Invalid character or mixed alphabet at offset " + std::to_string(i));
  }

  size_t start = 0;
  if (encoding == InputEncoding::LOUDS && text.size() % 2 == 0) {
    if (text.front() != one)
      reject_encoding(encoding, "The LOUDS display prefix must be an opening");
    start = 1;
  }

  const size_t bits = text.size() - start;
  if ((encoding == InputEncoding::BP) != (bits % 2 == 0))
    reject_encoding(encoding, "Incorrect encoding length");

  size_t pending = encoding == InputEncoding::BP ? 0 : 1;
  size_t ones = 0;
  for (size_t i = start; i < text.size(); ++i) {
    if (text[i] == one) {
      ++pending;
      ++ones;
    } else {
      if (!pending)
        reject_encoding(encoding,
                        "Unexpected closing at offset " + std::to_string(i));
      --pending;
    }
    if (!pending && i + 1 != text.size())
      reject_encoding(encoding,
                      "Tree ends before offset " + std::to_string(i + 1));
  }
  if (pending)
    reject_encoding(encoding, "Incomplete tree encoding");

  const size_t n = encoding == InputEncoding::BP ? ones : bits - ones;
  pixie::tree::OrderedAdjacency::Rows rows;
  rows.reserve(n);

  if (encoding == InputEncoding::BP) {
    std::vector<size_t> stack;
    for (size_t i = start; i < text.size(); ++i) {
      if (text[i] == one) {
        const size_t id = rows.size();
        rows.emplace_back();
        if (!stack.empty())
          rows[stack.back()].push_back(id);
        stack.push_back(id);
      } else {
        stack.pop_back();
      }
    }
  } else if (encoding == InputEncoding::DFUDS) {
    std::vector<std::pair<size_t, size_t>> stack;
    size_t degree = 0;
    for (size_t i = start; i < text.size(); ++i) {
      if (text[i] == one) {
        ++degree;
      } else {
        const size_t id = rows.size();
        rows.emplace_back();
        if (!stack.empty()) {
          rows[stack.back().first].push_back(id);
          if (--stack.back().second == 0)
            stack.pop_back();
        }
        if (degree > 0)
          stack.emplace_back(id, degree);
        degree = 0;
      }
    }
  } else {
    rows.resize(n);
    size_t node = 0;
    size_t next_child = 1;
    size_t degree = 0;
    for (size_t i = start; i < text.size(); ++i) {
      if (text[i] == one) {
        ++degree;
      } else {
        rows[node].reserve(degree);
        for (size_t k = 0; k < degree; ++k)
          rows[node].push_back(next_child++);
        ++node;
        degree = 0;
      }
    }
  }

  return pixie::tree::OrderedAdjacency(std::move(rows));
}
