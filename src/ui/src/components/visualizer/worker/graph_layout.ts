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

import {
  DEFAULT_NODE_ATTRS_TABLE_FONT_SIZE,
  EXPANDED_NODE_DATA_PROVIDER_SUMMARY_BOTTOM_PADDING,
  EXPANDED_NODE_DATA_PROVIDER_SUMMARY_ROW_HEIGHT,
  EXPANDED_NODE_DATA_PROVIDER_SUMMARY_TOP_PADDING,
  EXPANDED_NODE_DATA_PROVIDER_SYUMMARY_FONT_SIZE,
  LABEL_PADDING,
  LAYOUT_MARGIN_X,
  MAX_IO_ROWS_IN_ATTRS_TABLE,
  NODE_ATTRS_TABLE_FONT_SIZE_TO_HEIGHT_RATIO,
  NODE_ATTRS_TABLE_LABEL_VALUE_PADDING,
  NODE_ATTRS_TABLE_LEFT_RIGHT_PADDING,
  NODE_ATTRS_TABLE_MARGIN_TOP_FACTOR,
  NODE_ATTRS_TABLE_VALUE_MAX_CHAR_COUNT,
  NODE_DATA_PROVIDER_SHOW_ON_NODE_TYPE_PREFIX,
} from '../common/consts';
import {
  GroupNode,
  ModelEdge,
  ModelGraph,
  ModelNode,
  OpNode,
} from '../common/model_graph';
import {
  GraphNodeConfig,
  KeyValueList,
  LayoutDirection,
  NodeDataProviderRunData,
  Point,
  Rect,
  ShowOnNodeItemData,
  ShowOnNodeItemType,
} from '../common/types';
import {
  genSortedValueInfos,
  generateCurvePoints,
  getGroupNodeAttrsKeyValuePairsForAttrsTable,
  getGroupNodeFieldLabelsFromShowOnNodeItemTypes,
  getLabelWidth,
  getLayoutDirection,
  getLayoutMarginTop,
  getMultiLineLabelExtraHeight,
  getNodeInfoFieldValue,
  getNodeLabelHeight,
  getNodeLabelYPadding,
  getOpNodeAttrsKeyValuePairsForAttrsTable,
  getOpNodeDataProviderKeyValuePairsForAttrsTable,
  getOpNodeFieldLabelsFromShowOnNodeItemTypes,
  getOpNodeInputsKeyValuePairsForAttrsTable,
  getOpNodeOutputsKeyValuePairsForAttrsTable,
  getRunName,
  getTerminalOutputIds,
  isGroupNode,
  isOpNode,
  splitLabel,
  wrapLabel,
} from '../common/utils';
import {VisualizerConfig} from '../common/visualizer_config';

import {Dagre, DagreGraphInstance} from './dagre_types';

/** Node height for test cases. */
export const NODE_HEIGHT_FOR_TEST = 26;

/** The margin for the bottom side of the layout */
export const LAYOUT_MARGIN_BOTTOM = 16;

/** Node width for test cases. */
export const NODE_WIDTH_FOR_TEST = 50;

/** Vertical (TB) layout clearance reserved for unconsumed output pins + badges. */
export const TERMINAL_STUB_CLEARANCE = 32;

/** Horizontal (LR) layout clearance accommodating badge width in flow direction. */
export const TERMINAL_STUB_LR_CLEARANCE = 56;

const MIN_NODE_WIDTH = 80;

const ATTRS_TABLE_MARGIN_X = 8;

/** A node in dagre. */
export declare interface DagreNode {
  id: string;
  width: number;
  height: number;
  x?: number;
  y?: number;
  config?: GraphNodeConfig;
  terminalStubClearance?: number;
}

interface LayoutGraph {
  nodes: {[id: string]: DagreNode};
  incomingEdges: {[fromId: string]: string[]};
  outgoingEdges: {[fromId: string]: string[]};
}

/**
 * To manage graph layout related tasks.
 *
 * TODO: distribute this task to multiple workers to improvement performance.
 */
export class GraphLayout {
  dagreGraph!: DagreGraphInstance;

  private attrsTableRowHeight: number;
  private attrsTableFontSize: number;

  constructor(
    private readonly modelGraph: ModelGraph,
    private readonly dagre: Dagre,
    private readonly showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
    private readonly nodeDataProviderRuns: Record<
      string,
      NodeDataProviderRunData
    >,
    private readonly selectedNodeDataProviderRunId: string | undefined,
    private readonly testMode = false,
    private readonly config?: VisualizerConfig,
    private readonly edgeTensorMode = false,
  ) {
    this.dagreGraph = new this.dagre.graphlib.Graph();
    this.attrsTableFontSize =
      config?.nodeAttrsTableFontSize ?? DEFAULT_NODE_ATTRS_TABLE_FONT_SIZE;
    this.attrsTableRowHeight =
      this.attrsTableFontSize * NODE_ATTRS_TABLE_FONT_SIZE_TO_HEIGHT_RATIO;
  }

  /** Lays out the model graph rooted from the given root node.  */
  layout(rootNodeId?: string): Rect {
    // Get the children nodes of the given root node.
    let rootNode: GroupNode | undefined = undefined;
    let nodes: ModelNode[] = [];
    if (rootNodeId == null) {
      nodes = this.modelGraph.rootNodes;
    } else {
      rootNode = this.modelGraph.nodesById[rootNodeId] as GroupNode;
      nodes = (rootNode.nsChildrenIds || []).map(
        (nodeId) => this.modelGraph.nodesById[nodeId],
      );
    }

    // Init.
    this.configLayout(this.dagreGraph, rootNode);
    const layoutDirection = getLayoutDirection(
      this.modelGraph,
      rootNodeId ?? '',
    );

    // Get layout graph.
    const layoutGraph = getLayoutGraph(
      rootNode?.id || '',
      nodes,
      this.modelGraph,
      this.showOnNodeItemTypes,
      this.nodeDataProviderRuns,
      this.selectedNodeDataProviderRunId,
      this.testMode,
      false,
      this.config,
      this.edgeTensorMode,
    );

    // Set nodes/edges to dagre.
    for (const id of Object.keys(layoutGraph.nodes)) {
      const dagreNode = layoutGraph.nodes[id];
      if (
        dagreNode.config?.pinToGroupTop ||
        dagreNode.config?.pinToGroupBottom
      ) {
        continue;
      }
      this.dagreGraph.setNode(id, dagreNode);
    }
    for (const fromNodeId of Object.keys(layoutGraph.outgoingEdges)) {
      for (const toNodeId of layoutGraph.outgoingEdges[fromNodeId]) {
        this.dagreGraph.setEdge(fromNodeId, toNodeId);
      }
    }

    // Run the layout algorithm.
    this.dagre.layout(this.dagreGraph);

    // Set the results back to the original model nodes and calculate the bound
    // that contains all the nodes.
    let minX = Number.MAX_VALUE;
    let minY = Number.MAX_VALUE;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const node of nodes) {
      const dagreNode = layoutGraph.nodes[node.id];
      if (!dagreNode) {
        console.warn(`Node "${node.id}" is not in the dagre layout result`);
        continue;
      }
      node.x = (dagreNode.x || 0) - dagreNode.width / 2;
      node.y = (dagreNode.y || 0) - dagreNode.height / 2;
      node.width = dagreNode.width;
      node.height = dagreNode.height;
      node.localOffsetX = 0;
      node.localOffsetY = 0;

      // Don't consider the bound of the node if it's pinned to the top or bottom
      // of the group. Include any terminal stub clearance in maxX/maxY before
      // restoring the op node's box dimension below.
      if (
        !dagreNode.config?.pinToGroupTop &&
        !dagreNode.config?.pinToGroupBottom
      ) {
        minX = Math.min(minX, node.x);
        minY = Math.min(minY, node.y);
        maxX = Math.max(maxX, node.x + node.width);
        maxY = Math.max(maxY, node.y + node.height);
      }

      const clearance = dagreNode.terminalStubClearance ?? 0;
      if (clearance > 0) {
        if (layoutDirection === LayoutDirection.LEFT_RIGHT) {
          node.width -= clearance;
        } else {
          node.height -= clearance;
        }
      }
    }

    // Expand the bound to include all the edges.
    let minEdgeX = Number.MAX_VALUE;
    let minEdgeY = Number.MAX_VALUE;
    let maxEdgeX = Number.NEGATIVE_INFINITY;
    let maxEdgeY = Number.NEGATIVE_INFINITY;
    const dagreEdgeRefs = this.dagreGraph.edges();
    const edges: ModelEdge[] = [];
    for (const dagreEdge of dagreEdgeRefs) {
      const fromNode = this.modelGraph.nodesById[dagreEdge.v];
      const toNode = this.modelGraph.nodesById[dagreEdge.w];
      if (fromNode == null) {
        console.warn(`Edge from node not found: "${dagreEdge.v}"`);
        continue;
      }
      if (toNode == null) {
        console.warn(`Edge to node not found: "${dagreEdge.w}"`);
        continue;
      }
      const rawPoints = this.dagreGraph.edge(dagreEdge).points as Point[];
      const points = rawPoints.map((pt) => ({x: pt.x, y: pt.y}));
      // For hybrid ops (having both normal outgoing edges and terminal
      // outputs), snap outgoing edge start points back from the inflated
      // clearance boundary onto the actual node box before curve generation.
      const fromClearance =
        layoutGraph.nodes[dagreEdge.v]?.terminalStubClearance ?? 0;
      if (fromClearance > 0 && points.length > 0) {
        if (layoutDirection === LayoutDirection.LEFT_RIGHT) {
          const boxRight = (fromNode.x ?? 0) + (fromNode.width ?? 0);
          if (points[0].x > boxRight) {
            points[0] = {x: boxRight, y: points[0].y};
          }
        } else {
          const boxBottom = (fromNode.y ?? 0) + (fromNode.height ?? 0);
          if (points[0].y > boxBottom) {
            points[0] = {x: points[0].x, y: boxBottom};
          }
        }
      }
      // tslint:disable-next-line:no-any Allow arbitrary types.
      const d3 = (globalThis as any)['d3'];
      // tslint:disable-next-line:no-any Allow arbitrary types.
      const three = (globalThis as any)['THREE'];
      const curvePoints =
        typeof three === 'undefined'
          ? []
          : generateCurvePoints(
              points,
              d3['line'],
              d3[
                layoutDirection === LayoutDirection.TOP_BOTTOM
                  ? 'curveMonotoneY'
                  : 'curveMonotoneX'
              ],
              three,
              layoutDirection === LayoutDirection.TOP_BOTTOM,
            );
      const edgeId = `${fromNode.id}|${toNode.id}`;
      const layoutEdgeEntry =
        this.modelGraph.layoutGraphEdges[rootNodeId || '']?.[fromNode.id]?.[
          toNode.id
        ];
      const modelEdge: ModelEdge = {
        id: edgeId,
        fromNodeId: fromNode.id,
        toNodeId: toNode.id,
        points,
        curvePoints,
      };
      if (Array.isArray(layoutEdgeEntry)) {
        modelEdge.tensorRefs = layoutEdgeEntry.map((ref) => ({...ref}));
      }
      edges.push(modelEdge);
      for (const point of points) {
        minEdgeX = Math.min(minEdgeX, point.x);
        minEdgeY = Math.min(minEdgeY, point.y);
        maxEdgeX = Math.max(maxEdgeX, point.x);
        maxEdgeY = Math.max(maxEdgeY, point.y);
      }
    }
    this.modelGraph.edgesByGroupNodeIds[rootNodeId || ''] = edges;

    // Offset nodes to take into account of edges going out of the bound of all
    // the nodes.
    if (minEdgeX < minX) {
      for (const node of nodes) {
        node.localOffsetX = Math.max(0, minX - minEdgeX);
      }
    }

    minX = Math.min(minEdgeX, minX);
    maxX = Math.max(maxEdgeX, maxX);

    // Make sure the subgraph width is at least the width of the root node and
    // the width of the pin-to-group-top node if it exists.
    let subgraphFullWidth = maxX - minX + LAYOUT_MARGIN_X * 2;
    if (rootNode) {
      let parentNodeWidth = getNodeWidth(
        rootNode,
        this.modelGraph,
        this.showOnNodeItemTypes,
        this.nodeDataProviderRuns,
        this.selectedNodeDataProviderRunId,
        this.testMode,
        this.config,
      );
      if (rootNode.pinToTopOpNode) {
        const pinToTopNodeWidth =
          getNodeWidth(
            rootNode.pinToTopOpNode,
            this.modelGraph,
            this.showOnNodeItemTypes,
            this.nodeDataProviderRuns,
            this.selectedNodeDataProviderRunId,
            this.testMode,
            this.config,
          ) +
          LAYOUT_MARGIN_X * 2;
        parentNodeWidth = Math.max(parentNodeWidth, pinToTopNodeWidth);
      }
      if (rootNode.pinToBottomOpNode) {
        const pinToBottomNodeWidth =
          getNodeWidth(
            rootNode.pinToBottomOpNode,
            this.modelGraph,
            this.showOnNodeItemTypes,
            this.nodeDataProviderRuns,
            this.selectedNodeDataProviderRunId,
            this.testMode,
            this.config,
          ) +
          LAYOUT_MARGIN_X * 2;
        parentNodeWidth = Math.max(parentNodeWidth, pinToBottomNodeWidth);
      }
      if (subgraphFullWidth < parentNodeWidth) {
        const extraOffsetX = (parentNodeWidth - subgraphFullWidth) / 2;
        for (const node of nodes) {
          if (!node.localOffsetX) {
            node.localOffsetX = 0;
          }
          node.localOffsetX += extraOffsetX;
        }
        subgraphFullWidth = parentNodeWidth;
      }
    }

    // Special handling for the group node with only one pin-to-group-top
    // child node.
    if (
      nodes.length === 1 &&
      isOpNode(nodes[0]) &&
      (nodes[0].config?.pinToGroupTop || nodes[0].config?.pinToGroupBottom)
    ) {
      minX = 0;
      minY = 0;
      maxY = -15;
    }

    // Offset downwards if the root node has attrs table shown.
    if (rootNode && isGroupNode(rootNode)) {
      const attrsRowCount = getGroupNodeAttrsTableRowCount(
        rootNode,
        this.modelGraph,
        this.showOnNodeItemTypes,
      );
      if (attrsRowCount > 0) {
        const localOffsetY = attrsRowCount * this.attrsTableRowHeight + 16;
        for (const node of nodes) {
          node.localOffsetY = localOffsetY;
        }
        maxY += localOffsetY;
      }
    }

    return {
      x: minX,
      y: minY,
      width: subgraphFullWidth - LAYOUT_MARGIN_X * 2,
      height: maxY - minY,
    };
  }

  private configLayout(dagreGraph: DagreGraphInstance, rootNode?: GroupNode) {
    const layoutDirection = getLayoutDirection(
      this.modelGraph,
      rootNode?.id ?? '',
    );
    let rankdir = '';
    switch (layoutDirection) {
      case LayoutDirection.TOP_BOTTOM:
        rankdir = 'TB';
        break;
      case LayoutDirection.LEFT_RIGHT:
        rankdir = 'LR';
        break;
      default:
        rankdir = 'TB';
    }

    // See available configs here:
    // https://github.com/dagrejs/dagre/wiki#configuring-the-layout.
    dagreGraph.setGraph({
      rankdir,
      nodesep: this.modelGraph.layoutConfigs?.nodeSep ?? 20,
      ranksep: this.modelGraph.layoutConfigs?.rankSep ?? 50,
      edgesep: this.modelGraph.layoutConfigs?.edgeSep ?? 20,
      marginx: LAYOUT_MARGIN_X,
      marginy: rootNode ? getLayoutMarginTop(rootNode, this.config) : 36,
    });
    // No edge labels.
    dagreGraph.setDefaultEdgeLabel(() => ({}));
  }
}

/** An utility function to get the node width using an offscreen canvas. */
export function getNodeWidth(
  node: ModelNode,
  modelGraph: ModelGraph,
  showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
  nodeDataProviderRuns: Record<string, NodeDataProviderRunData>,
  selectedNodeDataProviderRunId: string | undefined,
  testMode = false,
  config?: VisualizerConfig,
) {
  // Always return 32 in test mode, unless maxNodeLabelWidth is set.
  if (testMode && !config?.maxNodeLabelWidth) {
    return NODE_WIDTH_FOR_TEST;
  }

  const fontSize =
    config?.nodeAttrsTableFontSize ?? DEFAULT_NODE_ATTRS_TABLE_FONT_SIZE;
  const nodeAttrsTableValueMaxWidth =
    fontSize * NODE_ATTRS_TABLE_VALUE_MAX_CHAR_COUNT;

  const label = node.label;
  let lines: string[] = [];
  if (config?.maxNodeLabelWidth) {
    lines = wrapLabel(
      label,
      config.maxNodeLabelWidth,
      getNodeLabelHeight(node, config),
      isGroupNode(node),
    );
  } else {
    lines = splitLabel(label);
  }
  let labelWidth = 0;
  for (const line of lines) {
    labelWidth = Math.max(
      getLabelWidth(line, getNodeLabelHeight(node, config), isGroupNode(node)) +
        LABEL_PADDING,
      labelWidth,
    );
  }
  // Add space to label width for the "expand/collapse icon" at the left and the
  // "more" icon at the right.
  if (isGroupNode(node)) {
    labelWidth += 28;
  }

  // Calculate the width of attrs table.
  //
  // Figure out the max width of all the labels and values respectively.
  let maxAttrLabelWidth = 0;
  let maxAttrValueWidth = 0;
  let maxExpandedNodeDataProviderLabelWidth = 0;
  if (isOpNode(node)) {
    // Basic info.
    //
    // Gather field ids for the selected show-on-node items.
    const fieldIds: string[] =
      getOpNodeFieldLabelsFromShowOnNodeItemTypes(showOnNodeItemTypes);
    // Calculate width.
    for (const fieldId of fieldIds) {
      const attrLabelWidth = getLabelWidth(`${fieldId}:`, fontSize, true);
      const value = getNodeInfoFieldValue(node, fieldId);
      const attrValueWidth = getLabelWidth(value, fontSize, false);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, attrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, attrValueWidth);
    }

    // Attrs.
    if (showOnNodeItemTypes[ShowOnNodeItemType.OP_ATTRS]?.selected) {
      const keyValuePairs = getOpNodeAttrsKeyValuePairsForAttrsTable(
        node,
        showOnNodeItemTypes[ShowOnNodeItemType.OP_ATTRS]?.filterRegex || '',
      );
      const widths = getMaxAttrLabelAndValueWidth(keyValuePairs, fontSize);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, widths.maxAttrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, widths.maxAttrValueWidth);
    }

    // Inputs.
    if (showOnNodeItemTypes[ShowOnNodeItemType.OP_INPUTS]?.selected) {
      const keyValuePairs = getOpNodeInputsKeyValuePairsForAttrsTable(
        node,
        modelGraph,
      );
      const widths = getMaxAttrLabelAndValueWidth(keyValuePairs, fontSize);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, widths.maxAttrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, widths.maxAttrValueWidth);
    }

    // Outputs
    if (showOnNodeItemTypes[ShowOnNodeItemType.OP_OUTPUTS]?.selected) {
      const keyValuePairs = getOpNodeOutputsKeyValuePairsForAttrsTable(node);
      const widths = getMaxAttrLabelAndValueWidth(keyValuePairs, fontSize);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, widths.maxAttrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, widths.maxAttrValueWidth);
    }

    // Node data providers.
    const nodeDataProviderKeyValuePairs =
      getOpNodeDataProviderKeyValuePairsForAttrsTable(
        node,
        modelGraph.id,
        showOnNodeItemTypes,
        nodeDataProviderRuns,
        config,
      );
    const nodeDataProviderWidths = getMaxAttrLabelAndValueWidth(
      nodeDataProviderKeyValuePairs,
      fontSize,
    );
    maxAttrLabelWidth = Math.max(
      maxAttrLabelWidth,
      nodeDataProviderWidths.maxAttrLabelWidth,
    );
    maxAttrValueWidth = Math.max(
      maxAttrValueWidth,
      nodeDataProviderWidths.maxAttrValueWidth,
    );
  } else if (isGroupNode(node)) {
    // Basic info
    //
    // Gather basic info field ids for the selected show-on-node items.
    const basicInfoFieldIds: string[] =
      getGroupNodeFieldLabelsFromShowOnNodeItemTypes(showOnNodeItemTypes);
    // Calculate width.
    for (const fieldId of basicInfoFieldIds) {
      const attrLabelWidth = getLabelWidth(`${fieldId}:`, fontSize, true);
      const value = getNodeInfoFieldValue(node, fieldId);
      const attrValueWidth = getLabelWidth(value, fontSize, false);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, attrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, attrValueWidth);
    }

    // Attrs.
    if (showOnNodeItemTypes[ShowOnNodeItemType.LAYER_NODE_ATTRS]?.selected) {
      const keyValuePairs = getGroupNodeAttrsKeyValuePairsForAttrsTable(
        node,
        modelGraph,
        showOnNodeItemTypes[ShowOnNodeItemType.LAYER_NODE_ATTRS]?.filterRegex ||
          '',
      );
      const widths = getMaxAttrLabelAndValueWidth(keyValuePairs, fontSize);
      maxAttrLabelWidth = Math.max(maxAttrLabelWidth, widths.maxAttrLabelWidth);
      maxAttrValueWidth = Math.max(maxAttrValueWidth, widths.maxAttrValueWidth);
    }

    // Expanded node data provider summary.
    if (
      isGroupNode(node) &&
      !node.expanded &&
      selectedNodeDataProviderRunId &&
      nodeDataProviderRuns[selectedNodeDataProviderRunId]
    ) {
      const run = nodeDataProviderRuns[selectedNodeDataProviderRunId];
      const showExpandedSummaryOnGroupNode =
        (run.nodeDataProviderData ?? {})[modelGraph.id]
          ?.showExpandedSummaryOnGroupNode ?? false;
      if (showExpandedSummaryOnGroupNode) {
        const valueInfos = genSortedValueInfos(
          node,
          modelGraph,
          (run.results ?? {})[modelGraph.id],
        );
        for (const valueInfo of valueInfos) {
          const labelWidth =
            getLabelWidth(
              `${valueInfo.label} 100% (${valueInfo.count})`,
              EXPANDED_NODE_DATA_PROVIDER_SYUMMARY_FONT_SIZE,
              false,
            ) + 30;
          maxExpandedNodeDataProviderLabelWidth = Math.max(
            maxExpandedNodeDataProviderLabelWidth,
            labelWidth,
          );
        }
      }
    }
  }
  maxAttrValueWidth = Math.min(maxAttrValueWidth, nodeAttrsTableValueMaxWidth);
  let attrsTableWidth =
    maxAttrLabelWidth +
    maxAttrValueWidth +
    NODE_ATTRS_TABLE_LEFT_RIGHT_PADDING * 2 +
    NODE_ATTRS_TABLE_LABEL_VALUE_PADDING;
  if (maxAttrLabelWidth > 0 || maxAttrValueWidth > 0) {
    attrsTableWidth += ATTRS_TABLE_MARGIN_X * 2;
  }
  return Math.max(
    Math.max(MIN_NODE_WIDTH, Math.max(labelWidth, attrsTableWidth)),
    maxExpandedNodeDataProviderLabelWidth,
  );
}

/** An utility function to get the node height. */
export function getNodeHeight(
  node: ModelNode,
  modelGraph: ModelGraph,
  showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
  nodeDataProviderRuns: Record<string, NodeDataProviderRunData>,
  selectedNodeDataProviderRunId: string | undefined,
  testMode = false,
  forceRecalculate = false,
  config?: VisualizerConfig,
) {
  if (testMode && !config?.maxNodeLabelWidth) {
    return NODE_HEIGHT_FOR_TEST;
  }

  if (node.height != null && !forceRecalculate) {
    return node.height;
  }

  const fontSize =
    config?.nodeAttrsTableFontSize ?? DEFAULT_NODE_ATTRS_TABLE_FONT_SIZE;
  const rowHeight = fontSize * NODE_ATTRS_TABLE_FONT_SIZE_TO_HEIGHT_RATIO;

  // Extra height for multi-line label.
  const extraMultiLineLabelHeight = getMultiLineLabelExtraHeight(node, config);

  // Count how many rows will be in the attrs table.
  let attrsTableRowCount = 0;
  if (isOpNode(node)) {
    attrsTableRowCount = getOpNodeAttrsTableRowCount(
      showOnNodeItemTypes,
      node,
      nodeDataProviderRuns,
      modelGraph,
      config,
    );
  } else if (isGroupNode(node)) {
    attrsTableRowCount = getGroupNodeAttrsTableRowCount(
      node,
      modelGraph,
      showOnNodeItemTypes,
    );
  }

  // Count rows in the expanded node data provider data.
  let expandedNodeDataProviderRowCount = 0;
  if (
    isGroupNode(node) &&
    !node.expanded &&
    selectedNodeDataProviderRunId &&
    nodeDataProviderRuns[selectedNodeDataProviderRunId]
  ) {
    const run = nodeDataProviderRuns[selectedNodeDataProviderRunId];
    const showExpandedSummaryOnGroupNode =
      (run.nodeDataProviderData ?? {})[modelGraph.id]
        ?.showExpandedSummaryOnGroupNode ?? false;
    if (showExpandedSummaryOnGroupNode) {
      const valueInfos = genSortedValueInfos(
        node,
        modelGraph,
        (run.results ?? {})[modelGraph.id],
      );
      expandedNodeDataProviderRowCount = valueInfos.length;
    }
  }

  return (
    // Node label top padding.
    getNodeLabelYPadding(node, config) +
    // Node label height.
    getNodeLabelHeight(node, config) +
    // Extra height for multi-line label.
    extraMultiLineLabelHeight +
    // Attrs table height.
    attrsTableRowCount * rowHeight +
    // The distance between the bottom of node label and attrs table.
    (attrsTableRowCount > 0
      ? getNodeLabelYPadding(node, config) * NODE_ATTRS_TABLE_MARGIN_TOP_FACTOR
      : 0) +
    // Expanded node data provider summary table height.
    expandedNodeDataProviderRowCount *
      EXPANDED_NODE_DATA_PROVIDER_SUMMARY_ROW_HEIGHT +
    (expandedNodeDataProviderRowCount > 0
      ? EXPANDED_NODE_DATA_PROVIDER_SUMMARY_TOP_PADDING +
        EXPANDED_NODE_DATA_PROVIDER_SUMMARY_BOTTOM_PADDING
      : 0) +
    // Node bottom padding.
    (((isGroupNode(node) && !node.expanded) || isOpNode(node)) &&
    attrsTableRowCount > 0
      ? rowHeight / 2
      : getNodeLabelYPadding(node, config))
  );
}

/** Gets a layout graph for the given nodes. */
export function getLayoutGraph(
  rootGroupNodeId: string,
  nodes: ModelNode[],
  modelGraph: ModelGraph,
  showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
  nodeDataProviderRuns: Record<string, NodeDataProviderRunData>,
  selectedNodeDataProviderRunId: string | undefined,
  testMode = false,
  useFakeNodeSize = false,
  config?: VisualizerConfig,
  edgeTensorMode = false,
): LayoutGraph {
  const layoutGraph: LayoutGraph = {
    nodes: {},
    incomingEdges: {},
    outgoingEdges: {},
  };
  const layoutDirection = getLayoutDirection(modelGraph, rootGroupNodeId);

  // Create layout graph nodes.
  for (const node of nodes) {
    if (isOpNode(node) && node.hideInLayout) {
      continue;
    }
    const dagreNode: DagreNode = {
      id: node.id,
      width:
        node.width ||
        (useFakeNodeSize
          ? 10
          : getNodeWidth(
              node,
              modelGraph,
              showOnNodeItemTypes,
              nodeDataProviderRuns,
              selectedNodeDataProviderRunId,
              testMode,
              config,
            )),
      height: useFakeNodeSize
        ? 10
        : getNodeHeight(
            node,
            modelGraph,
            showOnNodeItemTypes,
            nodeDataProviderRuns,
            selectedNodeDataProviderRunId,
            testMode,
            false,
            config,
          ),
      config: isOpNode(node) ? node.config : undefined,
    };
    if (
      edgeTensorMode &&
      !useFakeNodeSize &&
      isOpNode(node) &&
      !node.config?.pinToGroupTop &&
      !node.config?.pinToGroupBottom &&
      getTerminalOutputIds(node, modelGraph).length > 0
    ) {
      const clearance =
        layoutDirection === LayoutDirection.LEFT_RIGHT
          ? TERMINAL_STUB_LR_CLEARANCE
          : TERMINAL_STUB_CLEARANCE;
      if (layoutDirection === LayoutDirection.LEFT_RIGHT) {
        dagreNode.width += clearance;
      } else {
        dagreNode.height += clearance;
      }
      dagreNode.terminalStubClearance = clearance;
    }
    layoutGraph.nodes[node.id] = dagreNode;
  }

  // Set layout graph edges.
  const curLayoutGraphEdges =
    modelGraph.layoutGraphEdges[rootGroupNodeId] || {};
  for (const [fromNodeId, toNodeIds] of Object.entries(curLayoutGraphEdges)) {
    for (const toNodeId of Object.keys(toNodeIds)) {
      // Ignore edges from/to nodes pinned to group top.
      const fromNode = modelGraph.nodesById[fromNodeId];
      const toNode = modelGraph.nodesById[toNodeId];
      if (fromNode && isOpNode(fromNode) && fromNode.config?.pinToGroupTop) {
        continue;
      }
      if (toNode && isOpNode(toNode) && toNode.config?.pinToGroupTop) {
        continue;
      }
      if (fromNode && isOpNode(fromNode) && fromNode.config?.pinToGroupBottom) {
        continue;
      }
      if (toNode && isOpNode(toNode) && toNode.config?.pinToGroupBottom) {
        continue;
      }
      addLayoutGraphEdge(layoutGraph, fromNodeId, toNodeId);
    }
  }

  return layoutGraph;
}

function getOpNodeAttrsTableRowCount(
  showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
  node: OpNode,
  nodeDataProviderRuns: Record<string, NodeDataProviderRunData>,
  modelGraph: ModelGraph,
  config?: VisualizerConfig,
): number {
  // Basic info fields.
  const baiscFieldIds =
    getOpNodeFieldLabelsFromShowOnNodeItemTypes(showOnNodeItemTypes);

  // Node attributes.
  const attrsCount = showOnNodeItemTypes[ShowOnNodeItemType.OP_ATTRS]?.selected
    ? getOpNodeAttrsKeyValuePairsForAttrsTable(
        node,
        showOnNodeItemTypes[ShowOnNodeItemType.OP_ATTRS]?.filterRegex || '',
      ).length
    : 0;

  // Inputs.
  let inputsCount = showOnNodeItemTypes[ShowOnNodeItemType.OP_INPUTS]?.selected
    ? Object.keys(node.incomingEdges || []).length
    : 0;
  if (inputsCount > MAX_IO_ROWS_IN_ATTRS_TABLE) {
    inputsCount = MAX_IO_ROWS_IN_ATTRS_TABLE + 1;
  }

  // Outputs.
  let outputsCount = showOnNodeItemTypes[ShowOnNodeItemType.OP_OUTPUTS]
    ?.selected
    ? Object.keys(node.outputsMetadata || {}).length
    : 0;
  if (outputsCount > MAX_IO_ROWS_IN_ATTRS_TABLE) {
    outputsCount = MAX_IO_ROWS_IN_ATTRS_TABLE + 1;
  }

  // Node data providers.
  const nodeDataProviderCount = Object.keys(showOnNodeItemTypes)
    .filter((type) => showOnNodeItemTypes[type].selected)
    .filter(
      (showOnNodeItemType: string) =>
        showOnNodeItemType.startsWith(
          NODE_DATA_PROVIDER_SHOW_ON_NODE_TYPE_PREFIX,
        ) &&
        Object.values(nodeDataProviderRuns).some((run) => {
          const result = ((run.results || {})?.[modelGraph.id] || {})[node.id];
          if (config?.hideEmptyNodeDataEntries && !result) {
            return false;
          }
          return (
            getRunName(run, modelGraph) ===
            showOnNodeItemType.replace(
              NODE_DATA_PROVIDER_SHOW_ON_NODE_TYPE_PREFIX,
              '',
            )
          );
        }),
    ).length;

  return (
    baiscFieldIds.length +
    attrsCount +
    inputsCount +
    outputsCount +
    nodeDataProviderCount
  );
}

function getGroupNodeAttrsTableRowCount(
  node: GroupNode,
  modelGraph: ModelGraph,
  showOnNodeItemTypes: Record<string, ShowOnNodeItemData>,
): number {
  const baiscFieldIds =
    getGroupNodeFieldLabelsFromShowOnNodeItemTypes(showOnNodeItemTypes);

  // Node attributes.
  const attrsCount = showOnNodeItemTypes[ShowOnNodeItemType.LAYER_NODE_ATTRS]
    ?.selected
    ? getGroupNodeAttrsKeyValuePairsForAttrsTable(
        node,
        modelGraph,
        showOnNodeItemTypes[ShowOnNodeItemType.LAYER_NODE_ATTRS]?.filterRegex ||
          '',
      ).length
    : 0;
  return baiscFieldIds.length + attrsCount;
}

function addLayoutGraphEdge(
  layoutGraph: LayoutGraph,
  fromNodeId: string,
  toNodeId: string,
) {
  if (layoutGraph.outgoingEdges[fromNodeId] == null) {
    layoutGraph.outgoingEdges[fromNodeId] = [];
  }
  layoutGraph.outgoingEdges[fromNodeId].push(toNodeId);

  if (layoutGraph.incomingEdges[toNodeId] == null) {
    layoutGraph.incomingEdges[toNodeId] = [];
  }
  layoutGraph.incomingEdges[toNodeId].push(fromNodeId);
}

function getMaxAttrLabelAndValueWidth(
  keyValuePairs: KeyValueList,
  fontSize: number,
): {
  maxAttrLabelWidth: number;
  maxAttrValueWidth: number;
} {
  let maxAttrLabelWidth = 0;
  let maxAttrValueWidth = 0;
  for (const {key, value} of keyValuePairs) {
    const attrLabelWidth = getLabelWidth(key, fontSize, true);
    maxAttrLabelWidth = Math.max(maxAttrLabelWidth, attrLabelWidth);
    let trimmedValue = value;
    if (value.length > NODE_ATTRS_TABLE_VALUE_MAX_CHAR_COUNT) {
      trimmedValue =
        value.substring(0, NODE_ATTRS_TABLE_VALUE_MAX_CHAR_COUNT - 3) + '...';
    }
    const attrValueWidth = getLabelWidth(trimmedValue, fontSize, false);
    maxAttrValueWidth = Math.max(maxAttrValueWidth, attrValueWidth);
  }
  return {maxAttrLabelWidth, maxAttrValueWidth};
}
 
