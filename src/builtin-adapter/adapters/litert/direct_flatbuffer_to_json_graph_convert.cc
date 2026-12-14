// Copyright 2024 The AI Edge Model Explorer Authors.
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

#include "adapters/litert/direct_flatbuffer_to_json_graph_convert.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/base.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/vector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "adapters/litert/litertlm/litertlm_header_schema_generated.h"
#include "adapters/litert/litertlm/litertlm_read.h"
#include "adapters/litert/quantization_formatter.h"
#include "common/graphnode_builder.h"
#include "common/schema_structs.h"
#include "common/status_reporter.h"
#include "common/visualize_config.h"
#include "utils/attribute_printer.h"
#include "utils/convert_type.h"
#include "utils/diagnostic_collector.h"
#include "utils/flexbuffer_utils.h"
#include "utils/load_opdefs.h"
#include "utils/namespace_heuristics.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"
#include "tensorflow/compiler/mlir/lite/allocation.h"
#include "tensorflow/compiler/mlir/lite/core/absl_error_model_builder.h"
#include "tensorflow/compiler/mlir/lite/flatbuffer_operator.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/const_tensor_utils.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_dialect.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_types.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/file_system.h"
#include "tensorflow/core/framework/tensor.pb.h"

namespace model_explorer {
namespace adapter {
namespace {

using ::mlir::TFL::FlatBufferModelAbslError;
using ::model_explorer::adapter::OpMetadata;
using ::tflite::BuiltinOperator;
using ::tflite::ModelT;
using ::tflite::OperatorCodeT;
using ::tflite::OperatorT;
using ::tflite::SubGraphT;
using ::tflite::TensorT;

constexpr absl::string_view kGraphInputs = "GraphInputs";
constexpr absl::string_view kGraphOutputs = "GraphOutputs";
constexpr absl::string_view kPseudoConst = "pseudo_const";
constexpr absl::string_view kTensorIndex = "tensor_index";
constexpr absl::string_view kTensorName = "tensor_name";
constexpr absl::string_view kTensorShape = "tensor_shape";
constexpr absl::string_view kTensorTag = "__tensor_tag";
constexpr absl::string_view kValue = "__value";
constexpr absl::string_view kSignatureName = "signature_name";

struct EdgeInfo {
  std::string source_node_id = "";
  std::string source_node_output_id = "";
  std::string target_node_input_id = "";
};

using EdgeMap = absl::flat_hash_map<int, EdgeInfo>;
using SignatureNameMap = absl::flat_hash_map<int, std::string>;
using SignatureMap = absl::flat_hash_map<int, SignatureNameMap>;
using Tensors = std::vector<std::unique_ptr<TensorT>>;
using OperatorCodes = std::vector<std::unique_ptr<OperatorCodeT>>;
using Buffers = std::vector<std::unique_ptr<tflite::BufferT>>;
using SignatureDefs = std::vector<std::unique_ptr<tflite::SignatureDefT>>;
using OpdefsMap = absl::flat_hash_map<std::string, OpMetadata>;

enum NodeType {
  kInputNode,
  kOutputNode,
  kConstNode,
};

// A struct to hold the context for building a subgraph.
struct SubgraphBuildContext {
  SubgraphBuildContext(const SubGraphT& subgraph_t,
                       const SignatureNameMap& signature_name_map,
                       Subgraph& subgraph)
      : subgraph_t(subgraph_t),
        signature_name_map(signature_name_map),
        subgraph(subgraph) {
    // Reserves the node ids for original nodes stored in Flatbuffer.
    node_ids.reserve(subgraph_t.operators.size());
    for (int i = 0; i < subgraph_t.operators.size(); ++i) {
      node_ids.push_back(absl::StrCat(i));
    }
  }

  // The subgraph data from the flatbuffer model.
  const SubGraphT& subgraph_t;
  // Map from the tensor index to input/output signature name.
  const SignatureNameMap& signature_name_map;

  // -- Mutable state while building the subgraph. --
  // Map from tensor index to EdgeInfo.
  EdgeMap edge_map;
  // The node ids for the subgraph.
  std::vector<std::string> node_ids;
  // The Model Explorer subgraph to be built.
  Subgraph& subgraph;
  // Aggregated diagnostics for the subgraph.
  DiagnosticCollector diagnostics;
  // Quantization metadata built so far, keyed by tensor.
  absl::flat_hash_map<const TensorT*, QuantizationMetadata>
      quantization_metadata;
};

// A helper class to hold the LiteRT model data and convert it to Model Explorer
// JSON graph.
class FlatbufferToJsonConverter {
 public:
  FlatbufferToJsonConverter(const VisualizeConfig& config,
                            std::unique_ptr<FlatBufferModelAbslError> model_ptr,
                            std::unique_ptr<ModelT> model,
                            StatusReporter* reporter = nullptr);

  // Disables copy/move for this class.
  FlatbufferToJsonConverter(const FlatbufferToJsonConverter&) = delete;
  FlatbufferToJsonConverter& operator=(const FlatbufferToJsonConverter&) =
      delete;

  // Builds a graph from the flatbuffer model.
  absl::StatusOr<Graph> BuildGraph();

 private:
  // Returns a bounds-checked zero-copy slice of the underlying model
  // allocation at `[offset, offset + size)`.
  absl::StatusOr<absl::Span<const uint8_t>> GetAllocationSlice(
      uint64_t offset, uint64_t size) const ABSL_ATTRIBUTE_LIFETIME_BOUND;

  // Returns a zero-copy view of `tensor`'s buffer data.
  absl::StatusOr<absl::Span<const uint8_t>> GetBufferSpan(
      const TensorT& tensor) const ABSL_ATTRIBUTE_LIFETIME_BOUND;

  // Appends `tensor`'s quantization metadata to the node metadata, if any.
  void AddQuantizationParameters(const TensorT* absl_nullable tensor,
                                 EdgeType edge_type, int rel_idx,
                                 SubgraphBuildContext& context,
                                 GraphNodeBuilder& builder) const;

  // Adds the constant value to the node attribute.
  absl::Status AddConstantToNodeAttr(const TensorT& tensor,
                                     GraphNodeBuilder& builder) const;

  // Adds an auxiliary node (GraphInputs, GraphOutputs or const node) to the
  // subgraph.
  absl::Status AddAuxiliaryNode(NodeType node_type,
                                const std::vector<int>& tensor_indices,
                                SubgraphBuildContext& context);

  // Converts subgraph index to attributes for certain ops (e.g. If, While).
  absl::Status SubgraphIdxToAttributes(
      const tflite::OperatorT& op, SubgraphBuildContext& context,
      llvm::SmallVectorImpl<mlir::NamedAttribute>& attributes);

  // Adds the options of the given op to the node attribute. Logic is referred
  // from `ConvertOp` in tensorflow/compiler/mlir/lite/flatbuffer_import.cc.
  absl::Status AddOptionsToNodeAttribute(const OperatorT& op,
                                         SubgraphBuildContext& context,
                                         GraphNodeBuilder& builder);

  // Optionally adds tensor tags from tflite op defs to the node metadata.
  absl::Status AddTensorTags(const OperatorT& op, SubgraphBuildContext& context,
                             GraphNodeBuilder& builder);

  // Adds a node to the Model Explorer subgraph.
  absl::Status AddNode(int node_index, SubgraphBuildContext& context);

  // Adds a subgraph to the Model Explorer graph.
  absl::Status AddSubgraph(int subgraph_index, Graph& graph);

  // -- Initialized in constructor --
  // Config for visualization.
  const VisualizeConfig& config_;
  // Map from op name to op metadata.
  const OpdefsMap op_defs_;
  // Non-null pointer to the flatbuffer model.
  std::unique_ptr<FlatBufferModelAbslError> model_ptr_;
  // MLIR context and builder for creating MLIR attributes.
  mlir::MLIRContext mlir_context_;  // Owns the mlir context.
  mlir::Builder mlir_builder_;

  // Parsed model from the flatbuffer.
  std::unique_ptr<ModelT> model_;
  // List of op names.
  std::vector<std::string> op_names_;
  // List of function names.
  std::vector<std::string> func_names_;
  // Map from subgraph index to signature name map.
  SignatureMap signature_map_;
  // Status reporter.
  StatusReporter* reporter_ = nullptr;
};

std::string EdgeInfoDebugString(const EdgeInfo& edge_info) {
  return absl::StrCat("sourceNodeId: ", edge_info.source_node_id,
                      ", sourceNodeOutputId: ", edge_info.source_node_output_id,
                      ", targetNodeInputId: ", edge_info.target_node_input_id);
}

// Returns the lowercase op name string from the given op code.
std::string GetOpNameFromOpCode(const OperatorCodeT& op_code) {
  BuiltinOperator builtin_code = tflite::GetBuiltinCode(&op_code);
  return absl::AsciiStrToLower(tflite::EnumNameBuiltinOperator(builtin_code));
}

// Returns true if `tensor_index` refers to a valid entry in `tensors`.
bool IsValidTensorIndex(int tensor_index, const Tensors& tensors) {
  return tensor_index >= 0 &&
         static_cast<size_t>(tensor_index) < tensors.size();
}

// Offsets 0 (unset) and 1 (exporter placeholder) indicate inline buffer data;
// any `uint64_t` offset > 1 addresses external data in the model allocation.
bool HasExternalBufferOffset(uint64_t offset) { return offset > 1; }

void CustomOptionsSpanToAttributes(
    absl::Span<const uint8_t> custom_options, mlir::Builder mlir_builder,
    llvm::SmallVectorImpl<mlir::NamedAttribute>& attributes) {
  std::optional<std::vector<CustomOptionAttribute>> decoded =
      DecodeFlexbufferCustomOptions(custom_options);
  if (!decoded.has_value()) {
    attributes.emplace_back(mlir_builder.getNamedAttr(
        "custom_options",
        mlir_builder.getStringAttr(kNonDeserializableCustomOptions)));
    return;
  }
  for (const CustomOptionAttribute& attr : *decoded) {
    attributes.emplace_back(mlir_builder.getNamedAttr(
        attr.key, mlir_builder.getStringAttr(attr.value)));
  }
}

// Returns a list of op names from the given op codes.
// The index in the list should guarantee to match opcode_index in Operator.
std::vector<std::string> GetOpNames(const OperatorCodes& op_codes) {
  std::vector<std::string> op_names;
  op_names.reserve(op_codes.size());
  for (const auto& op : op_codes) {
    op_names.push_back(GetOpNameFromOpCode(*op));
  }
  return op_names;
}

// Populates edge info to EdgeMap or inserts the edge info if it doesn't exist
// in EdgeMap.
void PopulateEdgeInfo(const int tensor_index, const EdgeInfo& edge_info,
                      EdgeMap& edge_map) {
  auto [it, inserted] = edge_map.try_emplace(tensor_index, edge_info);
  if (!inserted) {
    if (!edge_info.source_node_id.empty()) {
      it->second.source_node_id = edge_info.source_node_id;
    }
    if (!edge_info.source_node_output_id.empty()) {
      it->second.source_node_output_id = edge_info.source_node_output_id;
    }
    if (!edge_info.target_node_input_id.empty()) {
      it->second.target_node_input_id = edge_info.target_node_input_id;
    }
  }
}

bool EdgeInfoIncomplete(const EdgeInfo& edge_info) {
  return edge_info.source_node_id.empty() ||
         edge_info.source_node_output_id.empty() ||
         edge_info.target_node_input_id.empty();
}

// Appends the incoming edge to the graph node builder.
void AppendIncomingEdge(const EdgeInfo& edge_info, GraphNodeBuilder& builder) {
  builder.AppendEdgeInfo(edge_info.source_node_id,
                         edge_info.source_node_output_id,
                         edge_info.target_node_input_id);
}

// Helper function to report operation progress within a subgraph.
absl::Status ReportOpProgress(StatusReporter* reporter, int64_t current_op_idx,
                              int64_t total_ops, absl::string_view op_label,
                              absl::string_view subgraph_name) {
  std::string message;
  if (total_ops > 0) {
    if (!op_label.empty()) {
      message = absl::StrCat("Processing op ", current_op_idx + 1, "/",
                             total_ops, " (", op_label, ")");
    } else {
      message =
          absl::StrCat("Processing op ", current_op_idx + 1, "/", total_ops);
    }
  }
  return StatusReporter::Report(reporter, LifecycleStage::kProcessingOperations,
                                current_op_idx, total_ops, message,
                                subgraph_name, op_label);
}

// Obtains the node namespace based on the node label and related tensor names.
std::string GenerateNodeName(absl::string_view node_label,
                             const std::vector<int>& tensor_indices,
                             SubgraphBuildContext& context) {
  const Tensors& tensors = context.subgraph_t.tensors;
  if (tensor_indices.empty()) return "";
  std::vector<std::string> candidate_names;
  for (const int index : tensor_indices) {
    // Skips optional (-1) and out-of-range tensor indices.
    if (!IsValidTensorIndex(index, tensors)) {
      continue;
    }
    std::string tensor_name = tensors[index]->name;
    std::vector<std::string> tmp_names =
        absl::StrSplit(tensor_name, ';', absl::SkipEmpty());
    for (absl::string_view name : tmp_names) {
      candidate_names.push_back(std::string(name));
    }
  }
  return TfliteNodeNamespaceHeuristic(node_label, candidate_names);
}

// Converts the buffer data to an ElementsAttr. Logic is referred from
// `BuildConstOp` in tensorflow/compiler/mlir/lite/flatbuffer_import.cc.
absl::StatusOr<mlir::ElementsAttr> ConvertBufferToAttr(
    const TensorT& tensor, const std::vector<uint8_t>& buffer,
    mlir::Builder mlir_builder) {
  // TODO: b/319741948 - Support buffer for SparseConstOp and VariableOp
  if (tensor.sparsity != nullptr) {
    return absl::UnimplementedError("Sparse const op is not supported yet.");
  }

  if (tensor.is_variable) {
    return absl::UnimplementedError("Variable op is not supported yet.");
  }

  ABSL_ASSIGN_OR_RETURN(mlir::TensorType type,
                        mlir::TFL::GetTensorType(tensor, mlir_builder,
                                                 /*is_constant=*/true,
                                                 /*is_intermediate=*/false,
                                                 /*get_storage=*/true));
  const auto shaped_type = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (shaped_type == nullptr) {
    return absl::InternalError("Constant doesn't have a shape");
  }

  mlir::ElementsAttr value;
  if (mlir::TFL::IsQuantized(tensor)) {
    const bool truncate =
        shaped_type.getElementType().getIntOrFloatBitWidth() == 64;
    ABSL_ASSIGN_OR_RETURN(
        value, mlir::TFL::ConvertIntBuffer(shaped_type, buffer, truncate));
    return value;
  }

  const mlir::Type elem_type = shaped_type.getElementType();
  if (const auto float_type = mlir::dyn_cast<mlir::FloatType>(elem_type)) {
    ABSL_ASSIGN_OR_RETURN(value,
                          mlir::TFL::ConvertFloatBuffer(shaped_type, buffer));
  } else if (mlir::isa<mlir::IntegerType>(elem_type)) {
    ABSL_ASSIGN_OR_RETURN(value,
                          mlir::TFL::ConvertIntBuffer(shaped_type, buffer));
  } else if (mlir::isa<mlir::TF::StringType>(elem_type)) {
    tensorflow::TensorProto repr =
        mlir::TFL::ConvertTfliteConstTensor(tensor, buffer);
    std::vector<llvm::StringRef> refs;
    refs.reserve(repr.string_val_size());

    for (absl::string_view ref : repr.string_val()) {
      refs.push_back({ref.data(), ref.size()});
    }

    value = mlir::DenseStringElementsAttr::get(shaped_type, refs);
  } else {
    return absl::UnimplementedError("Constant of unsupported type.");
  }

  return value;
}

// Appends the metadata to the graph node builder.
void AppendMetadata(EdgeType edge_type, int metadata_id, int tensor_index,
                    SubgraphBuildContext& context, GraphNodeBuilder& builder) {
  const Tensors& tensors = context.subgraph_t.tensors;
  if (!IsValidTensorIndex(tensor_index, tensors)) {
    return;
  }
  const SignatureNameMap& signature_name_map = context.signature_name_map;
  // Appends tensor index.
  builder.AppendAttrToMetadata(edge_type, metadata_id, kTensorIndex,
                               absl::StrCat(tensor_index));
  // Appends tensor name.
  builder.AppendAttrToMetadata(edge_type, metadata_id, kTensorName,
                               tensors[tensor_index]->name);
  // Appends tensor shape.
  builder.AppendAttrToMetadata(edge_type, metadata_id, kTensorShape,
                               StringifyTensorShape(*tensors[tensor_index]));
  // Appends tensor signature name.
  auto name_it = signature_name_map.find(tensor_index);
  if (name_it != signature_name_map.end()) {
    builder.AppendAttrToMetadata(edge_type, metadata_id, kSignatureName,
                                 name_it->second);
  }
}

// Validates whether the subgraph is complete with all nodes and edges.
void ValidateSubgraph(absl::string_view subgraph_name,
                      SubgraphBuildContext& context) {
  const std::vector<std::string>& node_ids = context.node_ids;
  const EdgeMap& edge_map = context.edge_map;

  absl::flat_hash_set<std::string> node_ids_set(node_ids.begin(),
                                                node_ids.end());
  if (node_ids_set.size() != node_ids.size()) {
    ABSL_LOG(WARNING) << "Node ids are not unique in subgraph " << subgraph_name
                      << " (found " << node_ids.size() << " total nodes, "
                      << node_ids_set.size() << " unique IDs).";
    ABSL_VLOG(2) << "Node ids: " << absl::StrJoin(node_ids, ",");
  }

  for (const auto& [tensor_index, edge_info] : edge_map) {
    if (EdgeInfoIncomplete(edge_info)) {
      context.diagnostics.RecordIncompleteEdge(tensor_index,
                                               EdgeInfoDebugString(edge_info));
    }
  }
}

// Returns true if the node name is in the root space, i.e. it doesn't contain
// any slashes.
bool IsInRootSpace(absl::string_view node_name) {
  // If the node name doesn't contain '/', it's in the root namespace.
  return !absl::StrContains(node_name, '/');
}

// Returns the shared namespace of the given node namespaces.
// For example, if the node namespaces are ["a/b/c/d", "a/b/c", "a/b/f"], the
// shared namespace is "a/b".
std::string GetSharedNamespace(const std::vector<std::string>& node_names) {
  bool initialized = false;
  std::vector<std::string> namespace_parts;
  int shared_prefix_length = 0;  // Keep track of the shared prefix length.

  for (absl::string_view node_name : node_names) {
    // We skip the root namespace when finding the shared namespace.
    if (IsInRootSpace(node_name)) {
      continue;
    }
    if (!initialized) {
      namespace_parts = absl::StrSplit(node_name, '/');
      shared_prefix_length = namespace_parts.size();
      initialized = true;
      continue;
    }
    // Compares the node name, only keep the shared namespace parts.
    std::vector<std::string> compared_parts = absl::StrSplit(node_name, '/');
    int min_size = std::min(shared_prefix_length, (int)compared_parts.size());
    int current_match_length = 0;
    for (int i = 0; i < min_size; ++i) {
      if (namespace_parts[i] == compared_parts[i]) {
        current_match_length++;
      } else {
        break;  // Exit inner loop on mismatch.
      }
    }

    shared_prefix_length = current_match_length;
    if (shared_prefix_length == 0) {
      return "";
    }
  }
  namespace_parts.resize(shared_prefix_length);
  return absl::StrJoin(namespace_parts, "/");
}

// Post-processes the subgraph, performing operations after the subgraph is
// built.
void PostProcessSubgraph(Subgraph& subgraph) {
  // Creates a map from node ID to the node's index in the `subgraph.nodes`
  // vector. This allows for efficient lookup of nodes by ID.
  absl::flat_hash_map<std::string, int> node_id_to_index;
  for (int i = 0; i < subgraph.nodes.size(); ++i) {
    node_id_to_index[subgraph.nodes[i].node_id] = i;
  }

  // Find the "GraphOutputs" node and get the IDs of its input nodes.
  // The "GraphOutputs" node is assumed to be closer to the end of the nodes
  // vector, so the iteration starts from the end for efficiency.
  std::vector<std::string> input_node_ids;
  for (int i = subgraph.nodes.size() - 1; i >= 0; --i) {
    const GraphNode& node = subgraph.nodes[i];
    if (node.node_label == kGraphOutputs) {
      // Collect the source node IDs of all incoming edges to the
      // "GraphOutputs" node. These are the input nodes to "GraphOutputs".
      for (const GraphEdge& edge : node.incoming_edges) {
        input_node_ids.push_back(edge.source_node_id);
      }
      break;
    }
  }

  for (absl::string_view node_id : input_node_ids) {
    auto node_it = node_id_to_index.find(node_id);
    if (node_it == node_id_to_index.end()) {
      continue;
    }
    GraphNode& node = subgraph.nodes[node_it->second];
    // Only process nodes that are in the root space, so we don't mess up the
    // namespace of nodes that are already in a nested namespace.
    if (!IsInRootSpace(node.node_name)) {
      continue;
    }
    std::vector<std::string> parent_node_names;
    for (const GraphEdge& edge : node.incoming_edges) {
      auto parent_it = node_id_to_index.find(edge.source_node_id);
      if (parent_it == node_id_to_index.end()) {
        continue;
      }
      const GraphNode& parent_node = subgraph.nodes[parent_it->second];
      parent_node_names.push_back(parent_node.node_name);
    }
    const std::string shared_namespace = GetSharedNamespace(parent_node_names);
    // If a shared namespace exists, prepend it to the current node's name.
    // This effectively moves the node into the shared namespace.
    if (!shared_namespace.empty()) {
      node.node_name = absl::StrCat(shared_namespace, "/", node.node_name);
    }
  }
}

// Returns the subgraph name for the given subgraph index.
// If the subgraph name is empty, use the signature key if it exists. If the
// signature key is also empty, use the default name.
std::string GetSubgraphName(int subgraph_index, const SubGraphT& subgraph_t,
                            const SignatureDefs& signature_defs) {
  if (!subgraph_t.name.empty()) {
    return subgraph_t.name;
  }

  // If the subgraph name is empty, use the signature key if it exists.
  // TODO(yijieyang): We should add this signature key to graph level info
  // regardless.
  for (const auto& signature_def : signature_defs) {
    if (signature_def->subgraph_index == subgraph_index) {
      if (!signature_def->signature_key.empty()) {
        return signature_def->signature_key;
      }
      break;
    }
  }

  return (subgraph_index == 0) ? "main"
                               : absl::StrCat("subgraph_", subgraph_index);
}

absl::StatusOr<absl::Span<const uint8_t>>
FlatbufferToJsonConverter::GetAllocationSlice(uint64_t offset,
                                              uint64_t size) const {
  const tflite::Allocation* allocation = model_ptr_->allocation();
  if (allocation == nullptr || allocation->base() == nullptr) {
    return absl::InvalidArgumentError("Missing model allocation.");
  }
  const uint64_t total_bytes = allocation->bytes();
  if (offset > total_bytes || size > total_bytes - offset ||
      size > std::numeric_limits<size_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Offset ", offset, " and size ", size,
                     " exceed allocation size ", total_bytes, "."));
  }
  const auto* file_begin_ptr =
      reinterpret_cast<const uint8_t*>(allocation->base());
  return absl::MakeConstSpan(file_begin_ptr + offset,
                             static_cast<size_t>(size));
}

absl::StatusOr<absl::Span<const uint8_t>>
FlatbufferToJsonConverter::GetBufferSpan(const TensorT& tensor) const {
  if (tensor.buffer >= model_->buffers.size() ||
      model_->buffers[tensor.buffer] == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid buffer index ", tensor.buffer, " for tensor \"",
                     tensor.name, "\"."));
  }
  const tflite::BufferT& buffer = *model_->buffers[tensor.buffer];
  const uint64_t buffer_offset = buffer.offset;
  const uint64_t buffer_size = buffer.size;
  // Check if constant tensor is stored outside of the flatbuffers.
  if (HasExternalBufferOffset(buffer_offset)) {
    if (!buffer.data.empty()) {
      return absl::InvalidArgumentError(
          "Buffer data and offset cannot be set at the same time.");
    }
    absl::StatusOr<absl::Span<const uint8_t>> slice =
        GetAllocationSlice(buffer_offset, buffer_size);
    if (!slice.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Constant buffer of tensor \"", tensor.name,
                       "\" specified an out of range offset."));
    }
    return slice;
  }
  return absl::MakeConstSpan(buffer.data);
}

void FlatbufferToJsonConverter::AddQuantizationParameters(
    const TensorT* absl_nullable tensor, const EdgeType edge_type,
    const int rel_idx, SubgraphBuildContext& context,
    GraphNodeBuilder& builder) const {
  if (tensor == nullptr || tensor->quantization == nullptr) return;
  // A tensor appears on several edges (producer output, every consumer input,
  // GraphInputs / GraphOutputs), so its metadata is built and diagnosed once.
  auto [it, inserted] = context.quantization_metadata.try_emplace(tensor);
  if (inserted) {
    it->second = BuildQuantizationMetadata(
        *tensor, context.subgraph_t.tensors,
        [this](const TensorT& t) { return GetBufferSpan(t); },
        config_.const_element_count_limit);
    if (it->second.issue.has_value()) {
      context.diagnostics.RecordQuantizationMismatch(tensor->name,
                                                     *it->second.issue);
    }
  }
  for (const auto& [key, value] : it->second.attrs) {
    builder.AppendAttrToMetadata(edge_type, rel_idx, key, value);
  }
}

absl::Status FlatbufferToJsonConverter::AddConstantToNodeAttr(
    const TensorT& tensor, GraphNodeBuilder& builder) const {
  ABSL_ASSIGN_OR_RETURN(absl::Span<const uint8_t> buffer_span,
                        GetBufferSpan(tensor));
  if (buffer_span.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Buffer data for tensor \"", tensor.name, "\" is empty."));
  }
  // The TFLite const-tensor utilities take `std::vector`, so reuse the inline
  // buffer when present and copy only external-offset slices.
  const std::vector<uint8_t>& inline_buffer =
      model_->buffers[tensor.buffer]->data;
  std::vector<uint8_t> offset_buffer_copy;
  if (inline_buffer.empty()) {
    offset_buffer_copy.assign(buffer_span.begin(), buffer_span.end());
  }
  const std::vector<uint8_t>& buffer =
      inline_buffer.empty() ? offset_buffer_copy : inline_buffer;
  ABSL_ASSIGN_OR_RETURN(mlir::ElementsAttr elem_attr,
                        ConvertBufferToAttr(tensor, buffer, mlir_builder_));
  std::string value;
  llvm::raw_string_ostream sstream(value);
  PrintAttribute(elem_attr, config_.const_element_count_limit, sstream);
  builder.AppendNodeAttribute(/*key=*/kValue, /*value=*/value);
  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::AddAuxiliaryNode(
    NodeType node_type, const std::vector<int>& tensor_indices,
    SubgraphBuildContext& context) {
  // Skips adding auxiliary node if `tensor_indices` is empty.
  // This is to avoid adding GraphInputs/GraphOutputs node when there is no
  // input/output tensor.
  if (tensor_indices.empty()) {
    return absl::OkStatus();
  }
  const Tensors& tensors = context.subgraph_t.tensors;
  for (const int tensor_index : tensor_indices) {
    if (tensor_index == -1 && node_type != NodeType::kConstNode) {
      continue;
    }
    if (!IsValidTensorIndex(tensor_index, tensors)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid tensor index: ", tensor_index));
    }
  }
  EdgeMap& edge_map = context.edge_map;

  EdgeType edge_type;
  std::string node_label, node_name;
  std::vector<std::string>& node_ids = context.node_ids;
  const std::string node_id_str = absl::StrCat(node_ids.size());
  switch (node_type) {
    case NodeType::kInputNode: {
      edge_type = EdgeType::kOutput;
      node_label = kGraphInputs;
      node_name = kGraphInputs;
      break;
    }
    case NodeType::kOutputNode: {
      edge_type = EdgeType::kInput;
      node_label = kGraphOutputs;
      node_name = kGraphOutputs;
      break;
    }
    case NodeType::kConstNode: {
      edge_type = EdgeType::kOutput;
      node_label = kPseudoConst;
      node_name = GenerateNodeName(node_label, tensor_indices, context);
      break;
    }
    default: {
      return absl::InvalidArgumentError("Invalid node type.");
    }
  }
  node_ids.push_back(node_id_str);
  GraphNodeBuilder builder;
  builder.SetNodeInfo(node_id_str, node_label, node_name);

  if (node_type == NodeType::kConstNode) {
    const TensorT& tensor = *tensors[tensor_indices[0]];
    absl::Status status = AddConstantToNodeAttr(tensor, builder);
    // Logs the error and continues to add the node to the graph.
    if (!status.ok()) {
      context.diagnostics.RecordOptionError("Const", status.message());
      ABSL_VLOG(2) << "Failed to add constant attribute: " << status.message();
    }
  }

  for (int i = 0; i < tensor_indices.size(); ++i) {
    const int tensor_index = tensor_indices[i];

    // Skips the optional inputs which are indicated by -1.
    if (tensor_index == -1) {
      continue;
    }

    if (edge_type == EdgeType::kInput) {
      PopulateEdgeInfo(tensor_index, {.target_node_input_id = absl::StrCat(i)},
                       edge_map);
      if (EdgeInfoIncomplete(edge_map.at(tensor_index))) {
        // Adds the const node to subgraph and populates the rest of the
        // tensor's edge info to edge_map. Since kConstNode links to
        // EdgeType::kOutput, it always goes to else branch and should never run
        // into infinite loop.
        ABSL_RETURN_IF_ERROR(AddAuxiliaryNode(
            NodeType::kConstNode, std::vector<int>{tensor_index}, context));
      }
      AppendIncomingEdge(edge_map.at(tensor_index), builder);
      AddQuantizationParameters(tensors[tensor_index].get(), EdgeType::kInput,
                                i, context, builder);
    } else {
      AppendMetadata(EdgeType::kOutput, i, tensor_index, context, builder);
      // Only GraphInputs outputs get quantization metadata here. Pseudo-const
      // outputs skip it because each consumer's input edge already shows it.
      if (node_type == NodeType::kInputNode) {
        AddQuantizationParameters(tensors[tensor_index].get(),
                                  EdgeType::kOutput, i, context, builder);
      }

      PopulateEdgeInfo(tensor_index,
                       {.source_node_id = node_id_str,
                        .source_node_output_id = absl::StrCat(i)},
                       edge_map);
    }
  }
  context.subgraph.nodes.push_back(std::move(builder).Build());
  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::SubgraphIdxToAttributes(
    const tflite::OperatorT& op, SubgraphBuildContext& context,
    llvm::SmallVectorImpl<mlir::NamedAttribute>& attributes) {
  // Helper lambda to validate a subgraph index and add it as a SymbolRef
  // attribute. This handles the common case for control flow and other ops.
  auto add_symbol_ref_attr = [&](int32_t index,
                                 llvm::StringRef attr_name) -> absl::Status {
    if (index < 0 || static_cast<size_t>(index) >= func_names_.size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", index));
    }
    const auto attr = mlir::SymbolRefAttr::get(mlir_builder_.getContext(),
                                               func_names_[index]);
    attributes.emplace_back(mlir_builder_.getNamedAttr(attr_name, attr));
    return absl::OkStatus();
  };

  if (auto* opts = op.builtin_options.AsCallOnceOptions()) {
    // Special handling for CallOnceOptions as it uses a StringAttr instead of
    // SymbolRefAttr.
    const int32_t init_idx = opts->init_subgraph_index;
    if (init_idx < 0 || static_cast<size_t>(init_idx) >= func_names_.size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", init_idx));
    }
    const auto init_attr = mlir_builder_.getStringAttr(func_names_[init_idx]);
    attributes.emplace_back(
        mlir_builder_.getNamedAttr("session_init_function", init_attr));
  } else if (auto* opts = op.builtin_options.AsIfOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->then_subgraph_index, "then_branch"));
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->else_subgraph_index, "else_branch"));
    attributes.emplace_back(mlir_builder_.getNamedAttr(
        "is_stateless", mlir_builder_.getBoolAttr(false)));
  } else if (auto* opts = op.builtin_options.AsWhileOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->cond_subgraph_index, "cond"));
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->body_subgraph_index, "body"));
  } else if (auto* opts = op.builtin_options_2.AsStablehloReduceOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->body_subgraph_index, "body"));
  } else if (auto* opts =
                 op.builtin_options_2.AsStablehloReduceWindowOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->body_subgraph_index, "body"));
  } else if (auto* opts = op.builtin_options_2.AsStablehloSortOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->comparator_subgraph_index, "comparator"));
  } else if (auto* opts = op.builtin_options_2.AsStablehloWhileOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->cond_subgraph_index, "cond"));
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->body_subgraph_index, "body"));
  } else if (auto* opts = op.builtin_options_2.AsStablehloScatterOptions()) {
    ABSL_RETURN_IF_ERROR(
        add_symbol_ref_attr(opts->update_computation_subgraph_index,
                            "update_computation_func_name"));
  } else if (auto* opts = op.builtin_options_2.AsStableHLOCompositeOptions()) {
    ABSL_RETURN_IF_ERROR(add_symbol_ref_attr(opts->decomposition_subgraph_index,
                                             "decomposition"));
  }

  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::AddOptionsToNodeAttribute(
    const OperatorT& op, SubgraphBuildContext& context,
    GraphNodeBuilder& builder) {
  llvm::SmallVector<mlir::NamedAttribute, 2> attrs;
  const OperatorCodeT& op_code = *model_->operator_codes[op.opcode_index];
  const BuiltinOperator builtin_code = tflite::GetBuiltinCode(&op_code);
  if (builtin_code == tflite::BuiltinOperator_CUSTOM) {
    // Overwrites the node label with the custom op code.
    absl::string_view custom_code = op_code.custom_code;
    builder.SetNodeLabel(custom_code);
    if (op.custom_options_format != tflite::CustomOptionsFormat_FLEXBUFFERS) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported custom options format: ",
          tflite::EnumNameCustomOptionsFormat(op.custom_options_format)));
    }
    absl::Span<const uint8_t> custom_options;
    if (HasExternalBufferOffset(op.large_custom_options_offset)) {
      ABSL_ASSIGN_OR_RETURN(custom_options,
                            GetAllocationSlice(op.large_custom_options_offset,
                                               op.large_custom_options_size));
    } else {
      custom_options = op.custom_options;
    }
    CustomOptionsSpanToAttributes(custom_options, mlir_builder_, attrs);
  } else {
    mlir::BuiltinOptionsToAttributes(op.builtin_options, mlir_builder_, attrs);
    mlir::BuiltinOptions2ToAttributes(op.builtin_options_2, mlir_builder_,
                                      attrs);
  }
  absl::Status status = SubgraphIdxToAttributes(op, context, attrs);
  if (!status.ok()) {
    context.diagnostics.RecordOptionError(builder.GetNodeLabel(),
                                          status.message());
    ABSL_VLOG(2) << "Failed to extract subgraph index attributes for "
                 << builder.GetNodeLabel() << ": " << status.message();
  }
  std::string value;
  llvm::raw_string_ostream sstream(value);
  for (const mlir::NamedAttribute& attr : attrs) {
    const mlir::Attribute& attr_val = attr.getValue();

    // FlatSymbolRefAttr represents the reference to a function call in several
    // tf ops (eg. tf.PartitionedCall, tf.While, tf.If etc). In another word,
    // its value refers to the child subgraph of this parent node.
    if (const auto flat_symbol_attr =
            llvm::dyn_cast_or_null<::mlir::FlatSymbolRefAttr>(attr_val);
        flat_symbol_attr != nullptr) {
      llvm::StringRef subgraph_id = flat_symbol_attr.getValue();
      builder.AppendSubgraphId(subgraph_id);
    }

    // Sets the limit to -1 since BuiltinOptions don't involve constant weights.
    PrintAttribute(attr_val, /*size_limit=*/-1, sstream);
    builder.AppendNodeAttribute(attr.getName().str(), value);
    value.clear();
  }
  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::AddTensorTags(
    const OperatorT& op, SubgraphBuildContext& context,
    GraphNodeBuilder& builder) {
  const std::string op_label = builder.GetNodeLabel();
  auto it = op_defs_.find(op_label);
  if (it == op_defs_.end()) {
    context.diagnostics.RecordMissingOpDef(op_label);
    return absl::OkStatus();
  }
  const OpMetadata& op_metadata = it->second;
  if (op_metadata.arguments.size() <= op.inputs.size()) {
    for (size_t i = 0; i < op_metadata.arguments.size(); ++i) {
      if (!op_metadata.arguments[i].empty()) {
        builder.AppendAttrToMetadata(EdgeType::kInput, i, kTensorTag,
                                     op_metadata.arguments[i]);
      }
    }
  }
  if (op_metadata.results.size() <= op.outputs.size()) {
    for (size_t i = 0; i < op_metadata.results.size(); ++i) {
      if (!op_metadata.results[i].empty()) {
        builder.AppendAttrToMetadata(EdgeType::kOutput, i, kTensorTag,
                                     op_metadata.results[i]);
      }
    }
  }
  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::AddNode(const int node_index,
                                                SubgraphBuildContext& context) {
  const OperatorT& op = *context.subgraph_t.operators[node_index];
  std::vector<std::string>& node_ids = context.node_ids;
  EdgeMap& edge_map = context.edge_map;
  const Tensors& tensors = context.subgraph_t.tensors;

  if (op.opcode_index >= op_names_.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Opcode index ", op.opcode_index,
                     " matches no op name for node ", node_index));
  }
  const std::string node_id_str = node_ids[node_index];
  absl::string_view node_label = op_names_[op.opcode_index];
  const std::string node_name =
      GenerateNodeName(node_label, op.outputs, context);
  GraphNodeBuilder builder;
  builder.SetNodeInfo(node_id_str, node_label, node_name);
  ABSL_VLOG(2) << "Adding node " << node_index << " [" << node_id_str
               << "] op: " << node_label;
  // Logs the error and continues to add the node to the graph.
  absl::Status status = AddOptionsToNodeAttribute(op, context, builder);
  if (!status.ok()) {
    context.diagnostics.RecordOptionError(node_label, status.message());
    ABSL_VLOG(2) << "Failed to add options to node attribute: "
                 << status.message();
  }

  for (int i = 0; i < op.inputs.size(); ++i) {
    const int tensor_index = op.inputs[i];

    // Skips the optional inputs which are indicated by -1.
    if (tensor_index == -1) {
      continue;
    }
    if (!IsValidTensorIndex(tensor_index, tensors)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid input tensor index: ", tensor_index));
    }
    PopulateEdgeInfo(tensor_index, {.target_node_input_id = absl::StrCat(i)},
                     edge_map);
    // Since nodes are stored in execution order, EdgeInfo is incomplete only
    // when the input tensor is constant and not an output of a node. Thus we
    // create an auxiliary constant node to align with graph structure.
    if (EdgeInfoIncomplete(edge_map.at(tensor_index))) {
      ABSL_RETURN_IF_ERROR(AddAuxiliaryNode(
          NodeType::kConstNode, std::vector<int>{tensor_index}, context));
    }
    AppendIncomingEdge(edge_map.at(tensor_index), builder);
    AddQuantizationParameters(tensors[tensor_index].get(), EdgeType::kInput, i,
                              context, builder);
  }

  for (int i = 0; i < op.outputs.size(); ++i) {
    const int tensor_index = op.outputs[i];
    if (!IsValidTensorIndex(tensor_index, tensors)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid output tensor index: ", tensor_index));
    }
    AppendMetadata(EdgeType::kOutput, i, tensor_index, context, builder);
    PopulateEdgeInfo(tensor_index,
                     {.source_node_id = node_id_str,
                      .source_node_output_id = absl::StrCat(i)},
                     edge_map);

    AddQuantizationParameters(tensors[tensor_index].get(), EdgeType::kOutput, i,
                              context, builder);
  }

  ABSL_RETURN_IF_ERROR(AddTensorTags(op, context, builder));

  context.subgraph.nodes.push_back(std::move(builder).Build());
  return absl::OkStatus();
}

absl::Status FlatbufferToJsonConverter::AddSubgraph(const int subgraph_index,
                                                    Graph& graph) {
  // Gets the required subgraph and signature data from the model.
  const SubGraphT& subgraph_t = *model_->subgraphs[subgraph_index];
  const std::string subgraph_name =
      GetSubgraphName(subgraph_index, subgraph_t, model_->signature_defs);

  ABSL_RETURN_IF_ERROR(StatusReporter::Report(
      reporter_, LifecycleStage::kProcessingSubgraphs, subgraph_index,
      model_->subgraphs.size(),
      absl::StrCat("Processing subgraph ", subgraph_index + 1, "/",
                   model_->subgraphs.size(), ": ", subgraph_name),
      subgraph_name));

  SignatureNameMap signature_name_map;
  if (auto it = signature_map_.find(subgraph_index);
      it != signature_map_.end()) {
    signature_name_map = it->second;
  }

  // Creates a Model Explorer subgraph and its context.
  Subgraph subgraph(subgraph_name);
  subgraph.subgraph_index = subgraph_index;
  SubgraphBuildContext context(subgraph_t, signature_name_map, subgraph);

  // Adds GraphInputs node to the subgraph.
  ABSL_RETURN_IF_ERROR(StatusReporter::Report(
      reporter_, LifecycleStage::kBuildingNodesAndEdges, 0,
      subgraph_t.operators.size() + 2, "Adding GraphInputs auxiliary node",
      subgraph_name));
  ABSL_RETURN_IF_ERROR(
      AddAuxiliaryNode(NodeType::kInputNode, subgraph_t.inputs, context));

  for (int i = 0; i < subgraph_t.operators.size(); ++i) {
    absl::string_view op_label = "";
    if (subgraph_t.operators[i]->opcode_index < op_names_.size()) {
      op_label = op_names_[subgraph_t.operators[i]->opcode_index];
    }
    ABSL_RETURN_IF_ERROR(ReportOpProgress(
        reporter_, i, subgraph_t.operators.size(), op_label, subgraph_name));
    ABSL_RETURN_IF_ERROR(AddNode(i, context));
  }

  // Adds GraphOutputs node to the subgraph.
  ABSL_RETURN_IF_ERROR(StatusReporter::Report(
      reporter_, LifecycleStage::kBuildingNodesAndEdges,
      subgraph_t.operators.size() + 1, subgraph_t.operators.size() + 2,
      "Adding GraphOutputs auxiliary node", subgraph_name));
  ABSL_RETURN_IF_ERROR(
      AddAuxiliaryNode(NodeType::kOutputNode, subgraph_t.outputs, context));

  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter_, LifecycleStage::kSubgraphValidation,
      "Validating subgraph integrity", subgraph_name));
  ValidateSubgraph(subgraph_name, context);
  context.diagnostics.EmitSummary(subgraph_name);

  std::string diag_json = context.diagnostics.ToJson();
  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter_, LifecycleStage::kPostprocessingSubgraph,
      "Postprocessing subgraph namespaces", subgraph_name, diag_json));
  PostProcessSubgraph(subgraph);
  graph.subgraphs.push_back(std::move(subgraph));
  return absl::OkStatus();
}

FlatbufferToJsonConverter::FlatbufferToJsonConverter(
    const VisualizeConfig& config,
    std::unique_ptr<FlatBufferModelAbslError> model_ptr,
    std::unique_ptr<ModelT> model, StatusReporter* reporter)
    : config_(config),
      op_defs_(LoadTfliteOpdefs()),
      model_ptr_(std::move(model_ptr)),
      mlir_context_(mlir::MLIRContext()),
      mlir_builder_(&mlir_context_),
      model_(std::move(model)),
      reporter_(reporter) {
  op_names_ = GetOpNames(model_->operator_codes);

  // Registers mlir dialects.
  mlir::DialectRegistry registry;
  registry.insert<mlir::TFL::TensorFlowLiteDialect, mlir::TF::TensorFlowDialect,
                  mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect>();
  mlir::func::registerAllExtensions(registry);
  mlir_context_.appendDialectRegistry(registry);
  mlir_context_.loadDialect<
      mlir::TFL::TensorFlowLiteDialect, mlir::TF::TensorFlowDialect,
      mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect>();

  // Initializes function names.
  func_names_.reserve(model_->subgraphs.size());
  for (const auto& subgraph : model_->subgraphs) {
    func_names_.push_back(subgraph->name);
  }

  // Initializes signature map.
  for (const auto& signature_def : model_->signature_defs) {
    SignatureNameMap signature_name_map;
    for (const auto& tensormap : signature_def->inputs) {
      signature_name_map.emplace(tensormap->tensor_index, tensormap->name);
    }
    for (const auto& tensormap : signature_def->outputs) {
      signature_name_map.emplace(tensormap->tensor_index, tensormap->name);
    }
    signature_map_.emplace(signature_def->subgraph_index,
                           std::move(signature_name_map));
  }
}

absl::StatusOr<Graph> FlatbufferToJsonConverter::BuildGraph() {
  Graph graph;
  for (int index = 0; index < model_->subgraphs.size(); ++index) {
    ABSL_RETURN_IF_ERROR(AddSubgraph(index, graph));
  }
  return graph;
}

absl::StatusOr<Graph> BuildGraphFromContent(const VisualizeConfig& config,
                                            absl::string_view model_content,
                                            StatusReporter* reporter) {
  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter, LifecycleStage::kParsingModel, "Parsing FlatBuffer model AST"));
  std::unique_ptr<FlatBufferModelAbslError> model_ptr =
      FlatBufferModelAbslError::VerifyAndBuildFromBuffer(model_content.data(),
                                                         model_content.size());
  if (model_ptr == nullptr || model_ptr->GetModel() == nullptr) {
    return absl::InvalidArgumentError("Failed to build model from buffer.");
  }
  std::unique_ptr<ModelT> model(model_ptr->GetModel()->UnPack());
  if (model == nullptr) {
    return absl::InvalidArgumentError("Failed to unpack FlatBuffer model.");
  }
  FlatbufferToJsonConverter converter(config, std::move(model_ptr),
                                      std::move(model), reporter);
  return converter.BuildGraph();
}

constexpr size_t kHeaderPrefixSize = 32;
constexpr size_t kHeaderEndOffsetByteOffset = 24;
constexpr uint64_t kMaxHeaderSize = 100 * 1024 * 1024;  // 100 MB

std::string FormatGraphCollection(const GraphCollection& collection) {
  llvm::json::Value json_result(collection.Json());
  return llvm::formatv("{0:2}", json_result);
}

absl::StatusOr<const flatbuffers::Vector<
    flatbuffers::Offset<litert::lm::schema::SectionObject>>*>
GetLiteRTLMSectionObjects(const litert::lm::schema::LitertlmHeader& header) {
  if (!header.metadata || !header.metadata->section_metadata() ||
      !header.metadata->section_metadata()->objects()) {
    return absl::InvalidArgumentError(
        "LiteRTLM metadata, section_metadata, or objects is null.");
  }
  return header.metadata->section_metadata()->objects();
}

absl::StatusOr<std::string> ConvertLitertlmDirectlyToJson(
    const VisualizeConfig& config, tsl::RandomAccessFile* file,
    absl::string_view header_prefix, uint64_t file_size,
    StatusReporter* reporter) {
  if (header_prefix.size() < kHeaderPrefixSize) {
    return absl::InvalidArgumentError(
        "Header prefix is smaller than 32 bytes.");
  }
  uint64_t header_end_offset = flatbuffers::ReadScalar<uint64_t>(
      header_prefix.data() + kHeaderEndOffsetByteOffset);
  if (header_end_offset < kHeaderPrefixSize) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid header end offset: ", header_end_offset,
                     " is smaller than prefix size ", kHeaderPrefixSize));
  }
  if (header_end_offset > file_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid header size: ", header_end_offset,
                     " bytes exceeds file size ", file_size, " bytes."));
  }
  if (header_end_offset > kMaxHeaderSize) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid header size: ", header_end_offset,
                     " bytes exceeds maximum allowed limit."));
  }

  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter, LifecycleStage::kParsingContainerHeader,
      "Parsing LiteRT-LM container header"));

  // Read full header metadata [0, header_end_offset).
  std::string header_data(header_end_offset, '\0');
  absl::string_view header_slice;
  ABSL_RETURN_IF_ERROR(
      file->Read(0, header_slice, absl::MakeSpan(header_data)));

  litert::lm::schema::LitertlmHeader header;
  ABSL_RETURN_IF_ERROR(litert::lm::schema::ReadHeaderFromLiteRTLM(
      const_cast<char*>(header_slice.data()), header_slice.size(), &header));

  ABSL_ASSIGN_OR_RETURN(const auto* section_objects,
                        GetLiteRTLMSectionObjects(header));

  // Range-read only TFLiteModel section slices.
  GraphCollection collection;
  for (size_t i = 0; i < section_objects->size(); ++i) {
    const auto* sec_obj = section_objects->Get(i);
    if (sec_obj->data_type() ==
        litert::lm::schema::AnySectionDataType_TFLiteModel) {
      if (sec_obj->end_offset() < sec_obj->begin_offset()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid section offset: begin ", sec_obj->begin_offset(),
            " is greater than end ", sec_obj->end_offset()));
      }
      if (sec_obj->end_offset() > file_size) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid section offset: end ", sec_obj->end_offset(),
                         " exceeds file size ", file_size));
      }
      ABSL_RETURN_IF_ERROR(StatusReporter::Report(
          reporter, LifecycleStage::kReadingFile, i, section_objects->size(),
          absl::StrCat("Reading TFLiteModel section ", i)));
      size_t model_len = sec_obj->end_offset() - sec_obj->begin_offset();
      std::string model_content(model_len, '\0');
      absl::string_view model_slice;
      ABSL_RETURN_IF_ERROR(file->Read(sec_obj->begin_offset(), model_slice,
                                      absl::MakeSpan(model_content)));
      ABSL_ASSIGN_OR_RETURN(
          Graph graph, BuildGraphFromContent(config, model_slice, reporter));
      collection.graphs.push_back(std::move(graph));
    }
  }

  if (collection.graphs.empty()) {
    return absl::InvalidArgumentError(
        "No TFLiteModel sections found in LiteRT-LM container.");
  }

  ABSL_RETURN_IF_ERROR(
      StatusReporter::ReportStage(reporter, LifecycleStage::kSerializingJson,
                                  "Serializing JSON graph collection"));

  std::string result = FormatGraphCollection(collection);

  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter, LifecycleStage::kCompleted, "LiteRT-LM conversion completed"));

  return result;
}

}  // namespace

// Converts custom options to attributes.
// Logic referred from `CustomOptionsToAttributes` in
// tensorflow/compiler/mlir/lite/flatbuffer_operator.cc.
void CustomOptionsToAttributes(
    const std::vector<uint8_t>& custom_options, mlir::Builder mlir_builder,
    llvm::SmallVectorImpl<mlir::NamedAttribute>& attributes) {
  CustomOptionsSpanToAttributes(custom_options, mlir_builder, attributes);
}

absl::StatusOr<std::string> ConvertFlatbufferDirectlyToJson(
    const VisualizeConfig& config, absl::string_view model_path,
    StatusReporter* reporter) {
  ABSL_RETURN_IF_ERROR(
      StatusReporter::ReportStage(reporter, LifecycleStage::kStarting,
                                  "Initializing FlatBuffer conversion"));

  tsl::Env* env = tsl::Env::Default();
  std::unique_ptr<tsl::RandomAccessFile> file;
  ABSL_RETURN_IF_ERROR(
      env->NewRandomAccessFile(std::string(model_path), &file));

  uint64_t file_size = 0;
  ABSL_RETURN_IF_ERROR(env->GetFileSize(std::string(model_path), &file_size));
  if (file_size > std::numeric_limits<size_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("File size ", file_size, " exceeds limit."));
  }

  ABSL_RETURN_IF_ERROR(
      StatusReporter::Report(reporter, LifecycleStage::kReadingFile, 0,
                             file_size, "Reading file header prefix"));

  std::array<char, kHeaderPrefixSize> header_prefix;
  absl::string_view prefix_slice;
  absl::Status status =
      file->Read(0, prefix_slice, absl::MakeSpan(header_prefix));

  if (status.ok() && prefix_slice.size() == header_prefix.size() &&
      litert::lm::schema::IsLiteRTLMFile(prefix_slice)) {
    return ConvertLitertlmDirectlyToJson(config, file.get(), prefix_slice,
                                         file_size, reporter);
  }

  // Handles .tflite file.
  ABSL_RETURN_IF_ERROR(
      StatusReporter::Report(reporter, LifecycleStage::kReadingFile, 0,
                             file_size, "Reading .tflite file into memory"));

  std::string content(static_cast<size_t>(file_size), '\0');
  absl::string_view content_slice;
  ABSL_RETURN_IF_ERROR(file->Read(0, content_slice, absl::MakeSpan(content)));

  GraphCollection collection;
  ABSL_ASSIGN_OR_RETURN(Graph graph,
                        BuildGraphFromContent(config, content_slice, reporter));
  collection.graphs.push_back(std::move(graph));

  ABSL_RETURN_IF_ERROR(
      StatusReporter::ReportStage(reporter, LifecycleStage::kSerializingJson,
                                  "Serializing JSON graph collection"));

  std::string result = FormatGraphCollection(collection);

  ABSL_RETURN_IF_ERROR(StatusReporter::ReportStage(
      reporter, LifecycleStage::kCompleted, "FlatBuffer conversion completed"));

  return result;
}

}  // namespace adapter
}  // namespace model_explorer
