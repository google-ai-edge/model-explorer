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

import {
  SyncNavigationData,
  SyncNavigationMode,
} from '../components/visualizer/common/sync_navigation';
import {NodeDataProviderData} from '../components/visualizer/common/types';
import {VisualizerConfig} from '../components/visualizer/common/visualizer_config';
import {VisualizerUiState} from '../components/visualizer/common/visualizer_ui_state';

/** Model source entry inside `StartupConfiguration` (extends legacy `ModelSource`). */
export declare interface StartupModelSource {
  url: string;
  converterId?: string;
  adapterId?: string;
  adapterSettings?: Record<string, unknown>;
}

/** URL/path-backed node data entry for server-hosted startup configurations. */
export declare interface StartupNodeDataSourceEntry {
  source: string;
  targetModel?: string;
}

/** Inline node data entry for custom-element startup configurations. */
export declare interface StartupNodeDataInlineEntry {
  data: NodeDataProviderData;
  targetModel?: string;
}

/** Node data entry carrying either a remote `source` or inline `data`. */
export type StartupNodeDataEntry =
  | StartupNodeDataSourceEntry
  | StartupNodeDataInlineEntry;

/** Default node data run to select after graphs finish loading. */
export declare interface DefaultNodeDataRun {
  runName: string;
  targetModel?: string;
}

/** Initial sync navigation mode and optional mapping data. */
export declare interface StartupSyncConfig {
  mode: SyncNavigationMode;
  data?: SyncNavigationData;
}

/**
 * Declarative startup configuration schema (v1) served by
 * `GET /api/v1/startup_config?id=<id>` and accepted by `<model-explorer-visualizer>`.
 */
export declare interface StartupConfiguration {
  version: 1;
  models?: StartupModelSource[];
  adapterSettings?: Record<string, unknown>;
  /** Exactly one of `source` (URL/path, server app) or `data` (inline). */
  nodeData?: StartupNodeDataEntry[];
  defaultNodeDataRun?: DefaultNodeDataRun;
  uiState?: VisualizerUiState;
  visualizerConfig?: Partial<VisualizerConfig>;
  sync?: StartupSyncConfig;
}

/**
 * Shallow-merges global and per-model adapter settings so per-model keys win.
 */
export function resolveModelAdapterSettings(
  globalSettings?: Record<string, unknown>,
  modelSettings?: Record<string, unknown>,
): Record<string, unknown> {
  return {
    ...(globalSettings ?? {}),
    ...(modelSettings ?? {}),
  };
}
