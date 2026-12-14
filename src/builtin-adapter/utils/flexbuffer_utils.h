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

#ifndef MODEL_EXPLORER_BACKEND_UTILS_FLEXBUFFER_UTILS_H_
#define MODEL_EXPLORER_BACKEND_UTILS_FLEXBUFFER_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace model_explorer {
namespace adapter {

// Placeholder attribute value emitted when non-empty custom options cannot be
// decoded as a valid UTF-8 FlexBuffer map within formatting limits.
inline constexpr absl::string_view kNonDeserializableCustomOptions =
    "<non-deserializable>";

// Default upper bounds on FlexBuffer custom-options input and formatted output
// sizes to keep verification and formatting bounded in CPU and memory.
inline constexpr size_t kDefaultMaxFlexbufferBytes = 1024 * 1024;
inline constexpr size_t kDefaultMaxFlexbufferFormattedBytes = 1024 * 1024;

// A decoded custom-options key/value attribute pair guaranteed to contain
// non-empty UTF-8 keys and valid UTF-8 values.
struct CustomOptionAttribute {
  std::string key;
  std::string value;
};

// Decodes a FlexBuffer custom-options map into UTF-8 key/value attribute pairs.
//
// Returns an empty vector when `bytes` is empty or encodes a valid empty map.
// Returns `std::nullopt` if `bytes` exceeds `max_input_bytes`, fails
// FlexBuffer verification, is not a map, has mismatched key/value cardinalities
// (top-level or nested), contains empty top-level keys or non-UTF-8 keys or
// strings, or exceeds `max_output_bytes` or maximum nesting depth during
// formatting.
std::optional<std::vector<CustomOptionAttribute>> DecodeFlexbufferCustomOptions(
    absl::Span<const uint8_t> bytes,
    size_t max_input_bytes = kDefaultMaxFlexbufferBytes,
    size_t max_output_bytes = kDefaultMaxFlexbufferFormattedBytes);

}  // namespace adapter
}  // namespace model_explorer

#endif  // MODEL_EXPLORER_BACKEND_UTILS_FLEXBUFFER_UTILS_H_
