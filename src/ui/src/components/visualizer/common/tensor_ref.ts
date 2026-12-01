/**
 * @license
 * Copyright 2026 The Model Explorer Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

/** Canonical structured identifier for a tensor produced by a node output. */
export declare interface TensorRef {
  graphId: string;
  nodeId: string;
  outputId: string;
}

/** Compact provenance reference for a tensor carried by a laid-out edge. */
export declare interface EdgeTensorRef {
  sourceNodeId: string;
  outputId: string;
}

/**
 * Returns a collision-free lookup key for the given tensor reference.
 *
 * Uses NUL separators so arbitrary node IDs (for example, containing `|` or
 * `:`) never collide.
 */
export function toTensorKey(ref: TensorRef): string {
  return `${ref.graphId}\0${ref.nodeId}\0${ref.outputId}`;
}
