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

import {EdgeOverlaysData} from './edge_overlays';
import {SyncNavigationData} from './sync_navigation';
import {
  LegendConfig,
  NodeStylerRule,
  RendererType,
  ToolbarConfig,
  ViewOnNodeConfig,
} from './types';

/**
 * A set of config keys that their changes can be applied by re-rendering the
 * graph without re-processing it from scratch.
 */
export const CONFIG_KEYS_CAN_RERENDER = new Set<string>([
  'nodeAttrsToHide',
  'edgeLabelFontSize',
  'infoPanelFontSize',
  'edgeColor',
  'edgeColorDarkMode',
  'opNodeBgColorLightMode',
  'opNodeBgColorDarkMode',
  'disallowVerticalEdgeLabels',
  'showOpNodeOutOfLayerEdgesWithoutSelecting',
  'highlightLayerNodeInputsOutputs',
  'hideEmptyNodeDataEntries',
  'showSidePanelOnNodeSelection',
  'maxEdgeLabelCharCount',
]);

/**
 * A set of config keys that their changes must be applied by re-running the
 * adapters.
 */
export const CONFIG_KEYS_SHOULD_RERUN_ADAPTERS = new Set<string>([
  'maxConstValueCount',
]);

/** Configs for the visualizer. */
export declare interface VisualizerConfig {
  /**
   * A list of labels. Nodes whose label matches any label in the list
   * (case-insensitive) will be hidden from the visualzation.
   */
  nodeLabelsToHide?: string[];

  /**
   * Key-value pairs of node attribute key to value regex. Nodes whose
   * attribute value matches any regex in the dict will be hidden from the
   * visualzation.
   */
  nodeAttrsToHide?: Record<string, string>;

  /** The maximum number of child nodes under a layer node. Default: 400. */
  artificialLayerNodeCountThreshold?: number;

  /** The font size of the edge label. Default: 7.5. */
  edgeLabelFontSize?: number;

  /** The font size of the info panel. Default: 12. */
  infoPanelFontSize?: number;

  /** The font size of the node attributes table. Default: 9. */
  nodeAttrsTableFontSize?: number;

  /** The font size of the op node label. Default: 11. */
  opNodeLabelFontSize?: number;

  /**
   * The maximum width for node labels.
   *
   * If set, node labels will be wrapped to multiple lines if they exceed this
   * width.
   * If unset (default), the node labels will have a default maximum width.
   */
  maxNodeLabelWidth?: number;

  /** The font size of the group node label. Default: 11. */
  groupNodeLabelFontSize?: number;

  /** The color of the edges in light mode. Default: #aaa. */
  edgeColor?: string;

  /** The color of the edges in dark mode. Default: #666. */
  edgeColorDarkMode?: string;

  /** The background color of op nodes in light mode. Default: #fff. */
  opNodeBgColorLightMode?: string;

  /** The background color of op nodes in dark mode. Default: #0e0e0e. */
  opNodeBgColorDarkMode?: string;

  /** The maximum number of constant values to display. Default: 16. */
  maxConstValueCount?: number;

  /**
   * The maximum number of characters to display for an edge label.
   *
   * Default: unlimited (unset).
   */
  maxEdgeLabelCharCount?: number;

  /** Whether to disallow laying out edge labels vertically. */
  disallowVerticalEdgeLabels?: boolean;

  /** Whether to enable subgraph selection. */
  enableSubgraphSelection?: boolean;

  /**
   * Whether to enable the "export to resource" button in the
   * selection panel.
   */
  enableExportToResource?: boolean;

  /**
   * Whether to enable the "export selected nodes" button in the
   * selection panel.
   */
  enableExportSelectedNodes?: boolean;

  /**
   * The label to override the "export selected nodes" button in the
   * selection panel.
   */
  exportSelectedNodesButtonLabel?: string;

  /**
   * The icon to override the "export selected nodes" button in the
   * selection panel.
   */
  exportSelectedNodesButtonIcon?: string;

  /** Whether to keep layers with a single child. */
  keepLayersWithASingleChild?: boolean;

  /**
   * Whether to show op node edges to other nodes out of the layer without
   * needing to select the node first.
   */
  showOpNodeOutOfLayerEdgesWithoutSelecting?: boolean;

  /** Whether to highlight layer node inputs and outputs. */
  highlightLayerNodeInputsOutputs?: boolean;

  /** Whether to hide empty node data entries. */
  hideEmptyNodeDataEntries?: boolean;

  /** The default node styler rules. */
  nodeStylerRules?: NodeStylerRule[];

  /** The data for navigation syncing. */
  syncNavigationData?: SyncNavigationData;

  /** List of data for edge overlays that will be applied to the left pane. */
  edgeOverlaysDataListLeftPane?: EdgeOverlaysData[];

  /** List of data for edge overlays that will be applied to the right pane. */
  edgeOverlaysDataListRightPane?: EdgeOverlaysData[];

  /**
   * Per-pane edge overlays indexed by `paneIndex` (`0..MAX_PANES-1`).
   *
   * When present for pane 0 or 1, this entry takes precedence over
   * `edgeOverlaysDataListLeftPane` / `edgeOverlaysDataListRightPane`.
   */
  edgeOverlaysDataListByPane?: EdgeOverlaysData[][];

  /**
   * Default graph renderer.
   *
   * @deprecated This field is no longer used.
   */
  defaultRenderer?: RendererType;

  /**
   * Whether to use the SVG text renderer.
   */
  svgTextRenderer?: boolean;

  /**
   * Whether to hide the title bar.
   */
  hideTitleBar?: boolean;

  /**
   * Whether to hide the tool bar.
   */
  hideToolBar?: boolean;

  /**
   * Whether to hide the info panel.
   */
  hideInfoPanel?: boolean;

  /**
   * Whether to hide the node data in the info panel.
   * Node data can still be seen on the node overlays.
   * This only shows/hides the node data in the info panel.
   */
  hideNodeDataInInfoPanel?: boolean;

  /**
   * Whether to hide the legends.
   */
  hideLegends?: boolean;

  /**
   * A list of node info keys (regex) to hide from the "node info" section in
   * the side panel.
   */
  nodeInfoKeysToHide?: string[];

  /**
   * A list of metadata keys (regex) to hide from the "inputs" section in the
   * side panel.
   */
  inputMetadataKeysToHide?: string[];

  /**
   * A list of metadata keys (regex) to hide from the "outputs" section in the
   * side panel.
   */
  outputMetadataKeysToHide?: string[];

  /**
   * If set, rename the "op name" item in the node info to this string.
   */
  renameNodeInfoOpNameTo?: string;

  /**
   * If set, show the side panel only when a node is selected. When omitted,
   * defaults to `true` for 3+ pane layouts (floating on the active pane) and
   * `false` for 1–2 pane layouts.
   */
  showSidePanelOnNodeSelection?: boolean;

  /**
   * If set, rename the node data provider panel title to this string.
   */
  renameNodeDataProviderPanelTitleTo?: string;

  /**
   * Config for the legends panel.
   */
  legendConfig?: LegendConfig;

  /**
   * Config for the toolbar.
   */
  viewOnNodeConfig?: ViewOnNodeConfig;

  /**
   * Config for the toolbar.
   */
  toolbarConfig?: ToolbarConfig;

  /**
   * If set, this factor will be applied to the zoom-fit scale on node.
   */
  extraZoomFactorOnNode?: number;

  /**
   * If set, expand the values in the info panel by default.
   */
  expandInfoPanelValuesByDefault?: boolean;
  /**
   * If set, enable the background texture which will draw a grid with dots on
   * the background.
   */
  enableBackgroundTexture?: boolean;

  /**
   * If set, highlight all downstream outputs of the selected node.
   */
  highlightAllDownstreamOutputs?: boolean;

  /** The width of the highlighted edges. Default 1.5 */
  highlightedEdgeWidth?: number;

  /** The scale of the highlighted edges' arrowheads. Default 1. */
  highlightedEdgeArrowScale?: number;

  /**
   * Whether to opt in to the legacy `window.postMessage` protocol when running
   * inside a host-isolated container such as `<model-explorer-visualizer>`.
   * Defaults to `false` in host-isolated mode.
   */
  enablePostMessageApi?: boolean;
}
