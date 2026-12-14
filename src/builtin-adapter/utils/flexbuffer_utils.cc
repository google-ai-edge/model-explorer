// Copyright 2026 The AI Edge Model Explorer Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =============================================================================

#include "utils/flexbuffer_utils.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/base.h"
#include "flatbuffers/flexbuffers.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

namespace model_explorer {
namespace adapter {
namespace {

constexpr int kMaxFormatDepth = 64;

bool IsValidUtf8(absl::string_view text) {
  return llvm::json::isUTF8(llvm::StringRef(text.data(), text.size()));
}

bool AppendBounded(absl::string_view text, size_t& remaining_bytes,
                   std::string& out) {
  if (text.size() > remaining_bytes) {
    return false;
  }
  out.append(text.data(), text.size());
  remaining_bytes -= text.size();
  return true;
}

bool AppendEscapedBounded(absl::string_view text, size_t& remaining_bytes,
                          std::string& out) {
  if (!AppendBounded("\"", remaining_bytes, out)) {
    return false;
  }
  for (unsigned char c : text) {
    switch (c) {
      case '\n':
        if (!AppendBounded("\\n", remaining_bytes, out)) return false;
        break;
      case '\t':
        if (!AppendBounded("\\t", remaining_bytes, out)) return false;
        break;
      case '\r':
        if (!AppendBounded("\\r", remaining_bytes, out)) return false;
        break;
      case '\b':
        if (!AppendBounded("\\b", remaining_bytes, out)) return false;
        break;
      case '\f':
        if (!AppendBounded("\\f", remaining_bytes, out)) return false;
        break;
      case '\"':
        if (!AppendBounded("\\\"", remaining_bytes, out)) return false;
        break;
      case '\\':
        if (!AppendBounded("\\\\", remaining_bytes, out)) return false;
        break;
      default:
        if (c >= 0x20 && c <= 0x7E) {
          const char ch = static_cast<char>(c);
          if (!AppendBounded(absl::string_view(&ch, 1), remaining_bytes, out)) {
            return false;
          }
        } else {
          if (!AppendBounded(absl::StrFormat("\\x%02x", c), remaining_bytes,
                             out)) {
            return false;
          }
        }
        break;
    }
  }
  return AppendBounded("\"", remaining_bytes, out);
}

bool ShouldQuoteNestedKey(absl::string_view key) {
  if (key.empty() ||
      (!absl::ascii_isalpha(static_cast<unsigned char>(key[0])) &&
       key[0] != '_')) {
    return true;
  }
  for (size_t i = 1; i < key.size(); ++i) {
    if (!absl::ascii_isalnum(static_cast<unsigned char>(key[i])) &&
        key[i] != '_') {
      return true;
    }
  }
  return false;
}

bool FormatReference(flexbuffers::Reference ref, bool strings_quoted,
                     bool keys_quoted, int depth, size_t& remaining_bytes,
                     std::string& out);

template <typename VectorT>
bool FormatVector(const VectorT& vec, int depth, size_t& remaining_bytes,
                  std::string& out) {
  if (!AppendBounded("[ ", remaining_bytes, out)) {
    return false;
  }
  const size_t size = vec.size();
  for (size_t i = 0; i < size; ++i) {
    if (i > 0 && !AppendBounded(", ", remaining_bytes, out)) {
      return false;
    }
    if (!FormatReference(vec[i], /*strings_quoted=*/true,
                         /*keys_quoted=*/false, depth + 1, remaining_bytes,
                         out)) {
      return false;
    }
  }
  return AppendBounded(" ]", remaining_bytes, out);
}

bool FormatReference(flexbuffers::Reference ref, bool strings_quoted,
                     bool keys_quoted, int depth, size_t& remaining_bytes,
                     std::string& out) {
  if (depth > kMaxFormatDepth) {
    return false;
  }
  if (ref.IsString()) {
    const flexbuffers::String str = ref.AsString();
    const absl::string_view text(str.c_str(), str.length());
    if (text.size() > remaining_bytes || !IsValidUtf8(text)) {
      return false;
    }
    return strings_quoted ? AppendEscapedBounded(text, remaining_bytes, out)
                          : AppendBounded(text, remaining_bytes, out);
  }
  if (ref.IsKey()) {
    const absl::string_view key(ref.AsKey());
    if (key.size() > remaining_bytes || !IsValidUtf8(key)) {
      return false;
    }
    return keys_quoted ? AppendEscapedBounded(key, remaining_bytes, out)
                       : AppendBounded(key, remaining_bytes, out);
  }
  if (ref.IsInt()) {
    return AppendBounded(absl::StrCat(ref.AsInt64()), remaining_bytes, out);
  }
  if (ref.IsUInt()) {
    return AppendBounded(absl::StrCat(ref.AsUInt64()), remaining_bytes, out);
  }
  if (ref.IsFloat()) {
    return AppendBounded(absl::StrCat(ref.AsDouble()), remaining_bytes, out);
  }
  if (ref.IsNull()) {
    return AppendBounded("null", remaining_bytes, out);
  }
  if (ref.IsBool()) {
    return AppendBounded(ref.AsBool() ? "true" : "false", remaining_bytes, out);
  }
  if (ref.IsMap()) {
    const flexbuffers::Map map = ref.AsMap();
    const flexbuffers::TypedVector keys = map.Keys();
    const flexbuffers::Vector values = map.Values();
    if (keys.size() != values.size()) {
      return false;
    }
    if (!AppendBounded("{ ", remaining_bytes, out)) {
      return false;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
      if (i > 0 && !AppendBounded(", ", remaining_bytes, out)) {
        return false;
      }
      const absl::string_view nested_key(keys[i].AsKey());
      const bool quote_key = keys_quoted || ShouldQuoteNestedKey(nested_key);
      if (!FormatReference(keys[i], /*strings_quoted=*/true, quote_key,
                           depth + 1, remaining_bytes, out) ||
          !AppendBounded(": ", remaining_bytes, out) ||
          !FormatReference(values[i], /*strings_quoted=*/true, keys_quoted,
                           depth + 1, remaining_bytes, out)) {
        return false;
      }
    }
    return AppendBounded(" }", remaining_bytes, out);
  }
  if (ref.IsVector()) {
    return FormatVector(ref.AsVector(), depth, remaining_bytes, out);
  }
  if (ref.IsTypedVector()) {
    return FormatVector(ref.AsTypedVector(), depth, remaining_bytes, out);
  }
  if (ref.IsFixedTypedVector()) {
    return FormatVector(ref.AsFixedTypedVector(), depth, remaining_bytes, out);
  }
  if (ref.IsBlob()) {
    const flexbuffers::Blob blob = ref.AsBlob();
    const absl::string_view raw_blob(reinterpret_cast<const char*>(blob.data()),
                                     blob.size());
    return AppendEscapedBounded(raw_blob, remaining_bytes, out);
  }
  return AppendBounded("(?)", remaining_bytes, out);
}

}  // namespace

std::optional<std::vector<CustomOptionAttribute>> DecodeFlexbufferCustomOptions(
    absl::Span<const uint8_t> bytes, size_t max_input_bytes,
    size_t max_output_bytes) {
  if (bytes.empty()) {
    return std::vector<CustomOptionAttribute>{};
  }
  if (bytes.size() > max_input_bytes ||
      bytes.size() >= FLATBUFFERS_MAX_BUFFER_SIZE) {
    return std::nullopt;
  }
  // Passing a reuse tracker keeps verification linear in `bytes.size()`, while
  // FormatReference enforces `max_output_bytes` and `kMaxFormatDepth` so shared
  // references cannot amplify CPU or memory during formatting.
  std::vector<uint8_t> reuse_tracker;
  if (!flexbuffers::VerifyBuffer(bytes.data(), bytes.size(), &reuse_tracker)) {
    return std::nullopt;
  }
  const flexbuffers::Reference root =
      flexbuffers::GetRoot(bytes.data(), bytes.size());
  if (!root.IsMap()) {
    return std::nullopt;
  }
  const flexbuffers::Map map = root.AsMap();
  const flexbuffers::TypedVector keys = map.Keys();
  const flexbuffers::Vector values = map.Values();
  if (keys.size() != values.size()) {
    return std::nullopt;
  }

  std::vector<CustomOptionAttribute> result;
  result.reserve(keys.size());
  size_t remaining_bytes = max_output_bytes;
  for (size_t i = 0; i < keys.size(); ++i) {
    const absl::string_view key(keys[i].AsKey());
    if (key.empty() || key.size() > remaining_bytes || !IsValidUtf8(key)) {
      return std::nullopt;
    }
    remaining_bytes -= key.size();

    std::string formatted_value;
    if (!FormatReference(values[i], /*strings_quoted=*/false,
                         /*keys_quoted=*/false, /*depth=*/0, remaining_bytes,
                         formatted_value)) {
      return std::nullopt;
    }
    result.push_back(CustomOptionAttribute{
        .key = std::string(key),
        .value = std::move(formatted_value),
    });
  }
  return result;
}

}  // namespace adapter
}  // namespace model_explorer
