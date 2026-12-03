/**
 * @license
 * Copyright 2024 The Model Explorer Authors. All Rights Reserved.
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

import {GraphCollection} from '../components/visualizer/common/input_graph';
import {StartupConfiguration} from '../components/visualizer/common/startup_configuration';
import {TensorDecoration} from '../components/visualizer/common/tensor_decoration';
import {TensorRef} from '../components/visualizer/common/tensor_ref';
import {
  NodeDataProviderData,
  NodeDataProviderGraphData,
} from '../components/visualizer/common/types';
import {VisualizerConfig} from '../components/visualizer/common/visualizer_config';
import {VisualizerUiState} from '../components/visualizer/common/visualizer_ui_state';
import {
  FitPaneGraphOptions,
  FocusNodeOptions,
  PaneViewport,
  PaneViewportTarget,
  SetPaneSelectionOptions,
  SetPaneViewportOptions,
} from '../components/visualizer/pane_viewport_types';

/** Type for model explorer options exposed to global scope. */
export declare interface ModelExplorerGlobal {
  /**
   * The base url for all the asset files (e.g. styles, font texture)
   * required by the Model Explorer visualizer UI component.
   *
   * Don't include the trailing "/".
   *
   * By default, the asset files are served at 'static_files/*'.
   */
  assetFilesBaseUrl?: string;

  /**
   * The url for the layout web worker script.
   *
   * This should typically be a relative/absolute path on the host serving the
   * site, e.g. "/path/to/worker.js". By default, the worker script is served
   * at 'worker.js'.
   */
  workerScriptPath?: string;

  /**
   * Optional Content-Security-Policy `style-src` nonce forwarded to Angular's
   * `CSP_NONCE` provider and stamped on inline `<style>` elements injected into
   * the ShadowRoot. Must be set before loading the Custom Element bundle.
   */
  cspNonce?: string;

  /**
   * Optional URL (or `data:` URI) for the Material Icons `.woff2` font
   * registered via the `FontFace` API, or `'none'` to skip registration when
   * the host document already loads Material Icons.
   */
  iconFontUrl?: string;

  /**
   * Optional pre-resolved CSS text injected as a `<style>` element inside the
   * ShadowRoot instead of fetching `${assetFilesBaseUrl}/styles.css`.
   */
  stylesCssText?: string;
}

// See comments in wrapper.ts for more details.
export declare interface ModelExplorerVisualizer {
  graphCollections?: GraphCollection[];
  config?: VisualizerConfig;
  initialUiState?: VisualizerUiState;
  benchmark?: boolean;
  theme?: 'light' | 'dark';
  startupConfiguration?: StartupConfiguration;

  selectNode: (
    nodeId: string,
    graphId: string,
    collectionLabel?: string,
    paneIndex?: number,
  ) => void;

  addNodeDataProviderData: (
    name: string,
    data: NodeDataProviderGraphData,
    paneIndex?: number,
    clearExisting?: boolean,
  ) => void;

  addNodeDataProviderDataWithGraphIndex: (
    name: string,
    data: NodeDataProviderData,
    paneIndex?: number,
    clearExisting?: boolean,
  ) => void;

  refreshTheme: () => void;

  readPaneViewport: (paneIndex?: number) => PaneViewport | null;

  setPaneViewport: (
    viewport: PaneViewportTarget,
    paneIndex?: number,
    options?: SetPaneViewportOptions,
  ) => boolean;

  fitPaneGraph: (paneIndex?: number, options?: FitPaneGraphOptions) => boolean;

  focusNodeViewport: (
    nodeId: string,
    paneIndex?: number,
    options?: FocusNodeOptions,
  ) => boolean;

  setPaneSelection: (
    nodeId: string,
    paneIndex?: number,
    options?: SetPaneSelectionOptions,
  ) => boolean;

  setPaneBackground: (color: string | null, paneIndex?: number) => boolean;

  /**
   * Replaces tensor decorations for paneIndex, or for all panes by
   * tensor.graphId when omitted ([] clears). A non-empty set switches
   * ShowOnEdge to "Tensor badges" unless the user chose an item this session.
   * Emits no tensor events.
   */
  setTensorDecorations: (
    decorations: TensorDecoration[],
    paneIndex?: number,
  ) => void;

  setSelectedTensor: (tensor: TensorRef | null, paneIndex?: number) => boolean;
}

type WithProperties<P> = {
  [property in keyof P]: P[property];
};

declare global {
  var modelExplorer: ModelExplorerGlobal;

  interface HTMLElementTagNameMap {
    'model-explorer-visualizer': HTMLElement &
      WithProperties<ModelExplorerVisualizer>;
  }
}

export * from '../components/visualizer/common/edge_overlays';
export * from '../components/visualizer/common/input_graph';
export * from '../components/visualizer/common/startup_configuration';
export * from '../components/visualizer/common/sync_navigation';
export {TaskType} from '../components/visualizer/common/task';
export * from '../components/visualizer/common/tensor_decoration';
export type {TensorRef} from '../components/visualizer/common/tensor_ref';
export * from '../components/visualizer/common/types';
export * from '../components/visualizer/common/visualizer_config';
export * from '../components/visualizer/common/visualizer_ui_state';
export type {
  FitPaneGraphOptions,
  FocusNodeOptions,
  PaneViewport,
  PaneViewportTarget,
  SetPaneSelectionOptions,
  SetPaneViewportOptions,
} from '../components/visualizer/pane_viewport_types';
