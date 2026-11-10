#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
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
             "(a root with two leaves). Use DFUDSTree.from_bp(...) for BP "
             "input.";
    case InputEncoding::LOUDS:
      return "Expected native LOUDS: degree ones then zero, in BFS order. "
             "Example: '(()))' or '11000' (a root with two leaves). "
             "The display-only leading opening is also accepted: '((()))' "
             "or '111000'. Use LoudsTree.from_bp(...) for BP input.";
  }
  return {};
}

[[noreturn]] inline void reject_encoding(InputEncoding encoding,
                                         const std::string& reason) {
  throw std::invalid_argument(reason + ". " +
                              std::string(encoding_hint(encoding)));
}

struct ParsedEncoding {
  std::vector<uint64_t> words;
  size_t nodes = 0;
};

// Validate before handing packed words to unchecked native tree constructors.
inline ParsedEncoding parse_native_encoding(const std::string& text,
                                            InputEncoding encoding) {
  if (text.empty())
    reject_encoding(encoding, "Tree input must not be empty");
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
  ParsedEncoding result;
  result.nodes = encoding == InputEncoding::BP ? ones : bits - ones;
  result.words.resize(bits / 64 + (bits % 64 != 0), 0);
  for (size_t i = 0; i < bits; ++i) {
    if (text[start + i] == one)
      result.words[i / 64] |= uint64_t{1} << (i % 64);
  }
  return result;
}
