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

import {Injectable, inject, signal} from '@angular/core';
import {Subject} from 'rxjs';

import {LOCAL_STORAGE_SERVICE_INJECTION_TOKEN} from '../../common/local_storage_service_interface';
import {
  DEFAULT_GROUP_NODE_CHILDREN_COUNT_THRESHOLD,
  LOCAL_STORAGE_KEY_SHOW_ON_EDGE_ITEM,
  LOCAL_STORAGE_KEY_SHOW_ON_EDGE_ITEM_TYPES_V2,
  LOCAL_STORAGE_KEY_SHOW_ON_NODE_ITEM_TYPES,
} from './common/consts';
import {
  Graph,
  GraphCollection,
  GraphSorting,
  GraphWithLevel,
} from './common/input_graph';
import {ModelGraph, ModelNode} from './common/model_graph';
import {
  AddSnapshotInfo,
  Command,
  DownloadAsPngInfo,
  ExpandOrCollapseAllGraphLayersInfo,
  LocateNodeInfo,
  ModelGraphProcessedEvent,
  NodeInfo,
  Pane,
  RendererInfo,
  RendererOwner,
  RestoreSnapshotInfo,
  SearchResults,
  SelectedNodeInfo,
  ShowOnEdgeItemData,
  ShowOnEdgeItemOldData,
  ShowOnEdgeItemType,
  ShowOnNodeItemData,
  SnapshotData,
} from './common/types';
import {genUid, isOpNode} from './common/utils';
import {VisualizerConfig} from './common/visualizer_config';
import {
  VisualizerPaneLayout,
  VisualizerUiState,
} from './common/visualizer_ui_state';
import {
  ProcessGraphRequest,
  WorkerEvent,
  WorkerEventType,
} from './common/worker_events';
import {ME_HOST_ISOLATED} from './host_isolation';
import {UiStateService} from './ui_state_service';
import {WorkerService} from './worker_service';

/** Maximum number of comparison panes supported by Model Explorer. */
export const MAX_PANES = 4;

/**
 * A service to manage shared data and their updates.
 *
 * It uses signals to store shared data. Various components can react to changes
 * to these signals.
 */
@Injectable()
export class AppService {
  readonly curGraphCollections = signal<GraphCollection[]>([]);

  readonly curToLocateNodeInfo = signal<LocateNodeInfo | undefined>(undefined);

  readonly curSelectedRenderer = signal<RendererInfo | undefined>(undefined);

  readonly collapsedGraphKeys = signal<Set<string>>(new Set<string>());

  readonly spaceKeyToZoomFitClicked = new Subject<{}>();

  readonly searchKeyClicked = new Subject<{}>();

  readonly addSnapshotClicked = new Subject<AddSnapshotInfo>();

  readonly curSnapshotToRestore = new Subject<RestoreSnapshotInfo>();

  readonly expandOrCollapseAllGraphLayersClicked =
    new Subject<ExpandOrCollapseAllGraphLayersInfo>();

  readonly downloadAsPngClicked = new Subject<DownloadAsPngInfo>();

  readonly config = signal<VisualizerConfig | undefined>(undefined);

  readonly curInitialUiState = signal<VisualizerUiState | undefined>(undefined);

  // Panes in the app. Create a single pane by default.
  readonly panes = signal<Pane[]>([
    {
      id: genUid(),
      widthFraction: 1,
    },
  ]);

  readonly selectedPaneId = signal<string>(this.panes()[0].id);

  /** Optional multi-pane layout (`single`, `columns`, `grid`). */
  readonly paneLayout = signal<VisualizerPaneLayout | undefined>(undefined);

  /** Baseline pane index for star-topology Diff States & Sync Navigation. */
  readonly baselinePaneIndex = signal<number>(0);

  readonly modelGraphProcessed$ = new Subject<ModelGraphProcessedEvent>();

  readonly remoteNodeDataPaths = signal<string[]>([]);

  readonly selectedNode = signal<NodeInfo | undefined>(undefined);

  readonly hoveredNode = signal<NodeInfo | undefined>(undefined);

  readonly doubleClickedNode = signal<NodeInfo | undefined>(undefined);

  readonly command = new Subject<Command>();

  readonly theme = signal<string>('light');

  readonly reRenderTrigger = new Subject<{}>();

  // The message to be shown next to the title logo with a loading spinner.
  //
  // Set it to empty string to hide the message.
  readonly processing = signal<string>('');

  testMode = false;

  onPortal = false;

  private groupNodeChildrenCountThresholdFromUrl: string | null = null;

  private paneIdToGraph: Record<string, Graph> = {};

  // An index to all "current" model graphs.
  //
  // After each operation such as expanding/collapsing a layer, the model graph
  // will be stored here.
  private paneIdToCurModelGraphs: Record<string, ModelGraph> = {};

  private readonly localStorageService = inject(
    LOCAL_STORAGE_SERVICE_INJECTION_TOKEN,
  );
  private readonly hostIsolated = inject(ME_HOST_ISOLATED);
  private workerInitialized = false;
  private edgeTensorModeClaimer?: (
    paneId: string,
    paneIndex: number,
    graphId: string,
  ) => boolean;

  /**
   * Registers the per-instance callback used by `PROCESS_GRAPH_REQ` to claim
   * initial `edgeTensorMode` (promoting pending decorations and auto-switching
   * ShowOnEdge when applicable).
   */
  registerEdgeTensorModeClaimer(
    claimer: (paneId: string, paneIndex: number, graphId: string) => boolean,
  ) {
    this.edgeTensorModeClaimer = claimer;
  }

  claimInitialEdgeTensorMode(paneId: string, graphId: string): boolean {
    if (this.edgeTensorModeClaimer !== undefined) {
      return this.edgeTensorModeClaimer(
        paneId,
        this.getPaneIndexById(paneId),
        graphId,
      );
    }
    return (
      this.getShowOnEdgeItem(paneId, paneId)?.type ===
      ShowOnEdgeItemType.TENSOR_BADGES
    );
  }

  constructor(
    private readonly uiStateService: UiStateService,
    private readonly workerService: WorkerService,
  ) {
    this.init();
  }

  addGraphCollections(graphCollections: GraphCollection[]) {
    this.curGraphCollections.update((prevCollections) => {
      const newCollections = [...prevCollections];
      // Original graph id to count.
      const graphIdToCount: Record<string, number> = {};
      for (const collection of graphCollections) {
        // Id to graph, and eliminate duplicated ids.
        const graphById: Record<string, Graph> = {};
        const graphIdToRenamedId: Record<string, string> = {};
        for (const graph of collection.graphs) {
          // Ensure there is no empty graph id.
          if (graph.id == null || graph.id === '') {
            graph.id = 'unnamed_graph';
          }
          const originalGraphId = graph.id;
          let count: number | undefined = graphIdToCount[originalGraphId];
          if (count == null) {
            graphIdToCount[originalGraphId] = 0;
            count = 0;
          } else {
            // Duplicated id detected. Update the graph id.
            graph.id = `${graph.id} (${count + 1})`;
            graphIdToRenamedId[originalGraphId] = graph.id;
          }
          graphIdToCount[originalGraphId] = count + 1;

          graphById[graph.id] = graph;
          graph.collectionLabel = collection.label;
        }

        // Find subgraphs for each graph.
        for (const graph of collection.graphs) {
          for (const node of graph.nodes) {
            if (node.subgraphIds != null && node.subgraphIds.length > 0) {
              node.subgraphIds = node.subgraphIds.map(
                (id) => graphIdToRenamedId[id] || id,
              );
              if (graph.subGraphIds == null) {
                graph.subGraphIds = [];
              }
              graph.subGraphIds.push(...node.subgraphIds);
              for (const subgraphId of node.subgraphIds) {
                const subgraph = graphById[subgraphId];
                if (subgraph) {
                  if (subgraph.parentGraphIds == null) {
                    subgraph.parentGraphIds = [];
                  }
                  if (subgraph.parentGraphIds.includes(graph.id)) {
                    subgraph.parentGraphIds.push(graph.id);
                  }
                }
              }
            }
          }
        }

        // Find the 'root' graphs.
        const rootGraphs: Graph[] = collection.graphs.filter(
          (graph) => graph.parentGraphIds == null,
        );

        // DFS from root graphs.
        const dfsOrderedGraphs: GraphWithLevel[] = [];
        const visitGraph = (root?: Graph, level = 0) => {
          let graphs: Graph[] = [];
          if (root == null) {
            graphs = rootGraphs;
          } else {
            graphs = (root.subGraphIds || [])
              .map((id) => graphById[id])
              .filter((graphs) => graphs != null);
          }

          // Dedup graphs by their ids.
          const uniqueGraphs: Graph[] = [];
          const seenIds: Record<string, boolean> = {};
          for (const graph of graphs) {
            if (!seenIds[graph.id]) {
              uniqueGraphs.push(graph);
              seenIds[graph.id] = true;
            }
          }
          graphs = uniqueGraphs;

          // Sort graphs by collection.graphSorting.
          graphs.sort((g1, g2) => {
            switch (collection.graphSorting) {
              case GraphSorting.NODE_COUNT_ASC:
                return g1.nodes.length - g2.nodes.length;
              case GraphSorting.NODE_COUNT_DESC:
                return g2.nodes.length - g1.nodes.length;
              case GraphSorting.NAME_ASC:
                return g1.id.localeCompare(g2.id);
              case GraphSorting.NAME_DESC:
                return g2.id.localeCompare(g1.id);
              default:
                // Default to node count desc.
                return g2.nodes.length - g1.nodes.length;
            }
          });
          for (const graph of graphs) {
            dfsOrderedGraphs.push({graph, level});
            visitGraph(graph, level + 1);
          }
        };
        visitGraph();
        collection.graphsWithLevel = dfsOrderedGraphs;
      }
      newCollections.push(...graphCollections);
      return newCollections;
    });
  }

  selectGraphInPane(
    graph: Graph,
    paneIndex: number,
    flattenLayers = false,
    snapshot?: SnapshotData,
    initialLayout = true,
  ) {
    if (paneIndex === 1 && this.panes().length === 1) {
      this.openGraphInSplitPane(graph);
      return;
    }

    const panes = this.panes();
    if (
      !Number.isInteger(paneIndex) ||
      paneIndex < 0 ||
      paneIndex >= panes.length
    ) {
      return;
    }

    const curSelectedGraphId = panes[paneIndex].modelGraph?.id || '';
    if (curSelectedGraphId === graph.id) {
      return;
    }

    const pane = panes[paneIndex];
    pane.searchResults = undefined;
    pane.selectedNodeDataProviderRunId = undefined;
    const paneId = pane.id;
    this.paneIdToGraph[paneId] = graph;
    this.uiStateService.setSelectedGraphId(
      graph.id,
      graph.collectionLabel || '',
      this.getPaneIndexById(paneId),
    );

    // Update the last subgraph breadcrumb graph id to match the currently
    // selected graph.
    if (
      pane.subgraphBreadcrumbs != null &&
      pane.subgraphBreadcrumbs.length > 0
    ) {
      const subgraphBreadcrumbs = [...pane.subgraphBreadcrumbs];
      subgraphBreadcrumbs[subgraphBreadcrumbs.length - 1].graphId = graph.id;
      pane.subgraphBreadcrumbs = subgraphBreadcrumbs;
    }

    // Process the graph.
    this.processGraph(paneId, flattenLayers, snapshot, initialLayout);
  }

  selectGraphInCurrentPane(
    graph: Graph,
    flattenLayers = false,
    snapshot?: SnapshotData,
    initialLayout = true,
  ) {
    this.selectGraphInPane(
      graph,
      this.getPaneIndexById(this.selectedPaneId()),
      flattenLayers,
      snapshot,
      initialLayout,
    );
  }

  openGraphInSplitPane(
    graph: Graph,
    flattenLayers = false,
    initialLayout = true,
    openToLeft = false,
  ) {
    const existingPanes = this.panes();
    if (existingPanes.length > 2) {
      if (existingPanes.length < MAX_PANES) {
        const newPaneId = this.addPaneWithGraph(
          graph,
          flattenLayers,
          initialLayout,
        );
        if (newPaneId) {
          this.setPaneWidthFractions(this.panes().map(() => 1));
          this.curSelectedRenderer.set({
            id: newPaneId,
            ownerType: RendererOwner.GRAPH_PANEL,
          });
          this.selectPane(newPaneId);
        }
        return;
      }
      // Already at MAX_PANES: replace an adjacent non-current pane without
      // shifting pane indices or baselinePaneIndex.
      const selectedIdx = this.getPaneIndexById(this.selectedPaneId());
      const targetIdx = openToLeft
        ? selectedIdx > 0
          ? selectedIdx - 1
          : 0
        : selectedIdx === existingPanes.length - 1
          ? existingPanes.length - 2
          : existingPanes.length - 1;
      const targetPane = existingPanes[targetIdx];
      if (targetPane) {
        this.selectGraphInPane(
          graph,
          targetIdx,
          flattenLayers,
          undefined,
          initialLayout,
        );
        this.curSelectedRenderer.set({
          id: targetPane.id,
          ownerType: RendererOwner.GRAPH_PANEL,
        });
        this.selectPane(targetPane.id);
      }
      return;
    }

    // Keep the current pane and remove the other pane when there are two panes.
    if (existingPanes.length === 2) {
      this.panes.update((panes) => {
        if (openToLeft) {
          return [panes[1]];
        } else {
          return [panes[0]];
        }
      });
    }

    // Add a new pane.
    const paneId = genUid();
    this.paneIdToGraph[paneId] = graph;
    this.panes.update((panes) => {
      const firstPane = panes[0];
      firstPane.widthFraction = 0.5;
      const newPane: Pane = {
        id: paneId,
        widthFraction: 0.5,
        flattenLayers,
        showOnNodeItemTypes: {[paneId]: this.getSavedShowOnNodeItemTypes()},
      };
      const savedShowOnEdgeItem = this.getSavedShowOnEdgeItem();
      if (savedShowOnEdgeItem) {
        newPane.showOnEdgeItems = {[paneId]: savedShowOnEdgeItem};
      }
      if (openToLeft) {
        panes.unshift(newPane);
      } else {
        panes.push(newPane);
      }
      return [...panes];
    });

    this.curSelectedRenderer.set({
      // Pane id is the same as the renderer id.
      id: paneId,
      ownerType: RendererOwner.GRAPH_PANEL,
    });

    const paneIndex = this.getPaneIndexById(paneId);
    this.uiStateService.addPane();
    // Select it by default.
    //
    // Need to put it after adding pane in uiStateService so that the second
    // pane is available.
    this.selectPane(paneId);
    this.uiStateService.setSelectedGraphId(
      graph.id,
      graph.collectionLabel || '',
      paneIndex,
    );
    this.uiStateService.setFlattenLayers(flattenLayers, paneIndex);

    // Kick off graph processing.
    console.warn('[Model Explorer startup] Posting split-pane PROCESS_GRAPH_REQ', {
      paneId,
      graphId: graph.id,
      collectionLabel: graph.collectionLabel,
      nodeCount: graph.nodes.length,
      initialLayout,
      flattenLayers,
    });
    const processGraphReq: ProcessGraphRequest = {
      eventType: WorkerEventType.PROCESS_GRAPH_REQ,
      graph,
      showOnNodeItemTypes: this.getShowOnNodeItemTypes(paneId, paneId),
      nodeDataProviderRuns: {},
      config: this.config ? this.config() : undefined,
      paneId,
      groupNodeChildrenCountThreshold:
        this.getGroupNodeChildrenCountThreshold(),
      flattenLayers,
      keepLayersWithASingleChild: this.config()?.keepLayersWithASingleChild,
      initialLayout,
      edgeTensorMode: this.claimInitialEdgeTensorMode(paneId, graph.id),
    };
    this.workerService.worker.postMessage(processGraphReq);
  }

  /**
   * Programmatically appends a pane with `graph` up to `MAX_PANES` (4),
   * returning the new pane ID or `null` if already at `MAX_PANES`.
   */
  addPaneWithGraph(
    graph: Graph,
    flattenLayers = false,
    initialLayout = true,
    widthFraction?: number,
  ): string | null {
    if (this.panes().length >= MAX_PANES) {
      return null;
    }
    const paneId = genUid();
    this.paneIdToGraph[paneId] = graph;
    this.panes.update((panes) => {
      const nextCount = panes.length + 1;
      const defaultFraction = 1 / nextCount;
      const newPane: Pane = {
        id: paneId,
        widthFraction:
          widthFraction != null && widthFraction > 0
            ? widthFraction
            : defaultFraction,
        flattenLayers,
        showOnNodeItemTypes: {[paneId]: this.getSavedShowOnNodeItemTypes()},
      };
      const savedShowOnEdgeItem = this.getSavedShowOnEdgeItem();
      if (savedShowOnEdgeItem) {
        newPane.showOnEdgeItems = {[paneId]: savedShowOnEdgeItem};
      }
      return [...panes, newPane];
    });

    const paneIndex = this.getPaneIndexById(paneId);
    this.uiStateService.appendPane(widthFraction);
    this.uiStateService.setSelectedGraphId(
      graph.id,
      graph.collectionLabel || '',
      paneIndex,
    );
    this.uiStateService.setFlattenLayers(flattenLayers, paneIndex);

    const processGraphReq: ProcessGraphRequest = {
      eventType: WorkerEventType.PROCESS_GRAPH_REQ,
      graph,
      showOnNodeItemTypes: this.getShowOnNodeItemTypes(paneId, paneId),
      nodeDataProviderRuns: {},
      config: this.config ? this.config() : undefined,
      paneId,
      groupNodeChildrenCountThreshold:
        this.getGroupNodeChildrenCountThreshold(),
      flattenLayers,
      keepLayersWithASingleChild: this.config()?.keepLayersWithASingleChild,
      initialLayout,
      edgeTensorMode: this.claimInitialEdgeTensorMode(paneId, graph.id),
    };
    this.workerService.worker.postMessage(processGraphReq);
    return paneId;
  }

  /** Returns the clamped baseline pane index (`0..panes.length-1`, default `0`). */
  getBaselinePaneIndex(): number {
    const count = this.panes().length;
    if (count === 0) {
      return 0;
    }
    const raw = this.baselinePaneIndex();
    return Number.isInteger(raw) && raw >= 0 && raw < count ? raw : 0;
  }

  /** Sets the baseline pane index (clamped to `0..panes.length-1`). */
  setBaselinePaneIndex(index: number) {
    const count = this.panes().length;
    const clamped =
      Number.isInteger(index) && index >= 0 && index < count ? index : 0;
    this.baselinePaneIndex.set(clamped);
    this.uiStateService.setBaselinePaneIndex(clamped);
  }

  /**
   * Returns the index of the active compared pane (the selected pane if it is
   * not Baseline, otherwise the first non-Baseline pane), or `-1` if fewer than
   * two panes are open.
   */
  getActiveComparedPaneIndex(): number {
    const panes = this.panes();
    if (panes.length < 2) {
      return -1;
    }
    const baselinePaneIndex = this.getBaselinePaneIndex();
    const selectedPaneId = this.selectedPaneId();
    const selectedIdx = panes.findIndex((p) => p.id === selectedPaneId);
    if (selectedIdx >= 0 && selectedIdx !== baselinePaneIndex) {
      return selectedIdx;
    }
    return panes.findIndex((_, i) => i !== baselinePaneIndex);
  }

  /** Sets normalized per-pane width fractions across N panes. */
  setPaneWidthFractions(fractions: readonly number[]) {
    this.panes.update((panes) => {
      if (panes.length === 0) {
        return panes;
      }
      const raw = panes.map((_, i) =>
        i < fractions.length && fractions[i] > 0 ? fractions[i] : 0,
      );
      const sum = raw.reduce((acc, v) => acc + v, 0);
      const normalized =
        sum > 0
          ? raw.map((v) => (v > 0 ? v / sum : 1 / panes.length))
          : panes.map(() => 1 / panes.length);
      const finalSum = normalized.reduce((acc, v) => acc + v, 0);
      for (let i = 0; i < panes.length; i++) {
        panes[i].widthFraction = normalized[i] / finalSum;
      }
      return [...panes];
    });
    this.uiStateService.setPaneWidthFractions(
      this.panes().map((p) => p.widthFraction),
    );
  }

  getIsGraphInRightPane(graphId: string): boolean {
    const panes = this.panes();
    return (
      panes.length > 1 && panes[panes.length - 1].modelGraph?.id === graphId
    );
  }

  processGraph(
    paneId: string,
    flattenLayers = false,
    snapshotToRestore?: SnapshotData,
    initialLayout = true,
  ) {
    // Store snapshotToResotre into pane if set.
    if (snapshotToRestore != null) {
      const pane = this.getPaneById(paneId);
      if (pane) {
        pane.snapshotToRestore = snapshotToRestore;
      }
    }

    // Process the graph.
    //
    // TODO: properly cache the processed graph.
    this.setPaneLoading(paneId);
    const graph = this.paneIdToGraph[paneId];
    console.warn('[Model Explorer startup] Posting PROCESS_GRAPH_REQ', {
      paneId,
      graphId: graph?.id,
      collectionLabel: graph?.collectionLabel,
      nodeCount: graph?.nodes?.length ?? 0,
      initialLayout,
      flattenLayers,
    });
    const processGraphReq: ProcessGraphRequest = {
      eventType: WorkerEventType.PROCESS_GRAPH_REQ,
      graph,
      showOnNodeItemTypes: this.getShowOnNodeItemTypes(paneId, paneId),
      nodeDataProviderRuns: {},
      config: this.config ? this.config() : undefined,
      paneId,
      groupNodeChildrenCountThreshold:
        this.getGroupNodeChildrenCountThreshold(),
      flattenLayers,
      keepLayersWithASingleChild: this.config()?.keepLayersWithASingleChild,
      initialLayout,
      edgeTensorMode: this.claimInitialEdgeTensorMode(
        paneId,
        this.paneIdToGraph[paneId].id,
      ),
    };
    this.workerService.worker.postMessage(processGraphReq);
  }

  setFlattenLayersInCurrentPane(flatten: boolean) {
    const pane = this.getSelectedPane();
    if (!pane) {
      return;
    }
    this.panes.update((panes) => {
      pane.flattenLayers = flatten;
      pane.searchResults = undefined;
      return [...panes];
    });

    const paneIndex = this.getPaneIndexById(pane.id);
    this.uiStateService.setFlattenLayers(flatten, paneIndex);
    this.uiStateService.setDeepestExpandedGroupNodeIds([], paneIndex);
  }

  toggleFlattenLayers(paneId: string) {
    const pane = this.getPaneById(paneId);
    if (!pane) {
      return;
    }
    const curFlatten = pane.flattenLayers === true;
    this.panes.update((panes) => {
      pane.flattenLayers = !curFlatten;
      pane.searchResults = undefined;
      return [...panes];
    });

    const paneIndex = this.getPaneIndexById(paneId);
    this.uiStateService.setFlattenLayers(!curFlatten, paneIndex);
    this.uiStateService.setDeepestExpandedGroupNodeIds([], paneIndex);
  }

  getFlattenLayers(paneId: string): boolean {
    return this.getPaneById(paneId)?.flattenLayers === true;
  }

  selectPane(paneId: string) {
    this.selectedPaneId.set(paneId);
    this.uiStateService.selectPane(this.getPaneIndexById(paneId));
  }

  selectPaneByIndex(paneIndex: number) {
    const pane = this.panes()[paneIndex];
    if (pane) {
      this.selectPane(pane.id);
    }
  }

  selectNode(paneId: string, info?: SelectedNodeInfo) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.selectedNodeInfo = info;
      return [...panes];
    });

    this.uiStateService.setSelectedNodeId(
      info?.nodeId || '',
      this.getPaneIndexById(paneId),
    );

    // Post message to parent.
    const modelGraph = this.getPaneById(paneId)?.modelGraph;
    if (modelGraph && this.shouldPostMessageToParent()) {
      const nodeId = info?.nodeId || '';
      const node = modelGraph.nodesById[nodeId];
      if (node && isOpNode(node) && window.parent) {
        const outputMetadata = node.outputsMetadata || {};
        const tensorNames: string[] = [];
        for (const outputId of Object.keys(outputMetadata)) {
          const curMetadata = outputMetadata[outputId];
          const tensorName = curMetadata['tensor_name'];
          if (tensorName) {
            tensorNames.push(tensorName);
          }
        }
        window.parent.postMessage(
          {
            'cmd': 'model-explorer-node-selected',
            'nodeId': nodeId,
            'outputTensorNames': tensorNames,
          },
          '*',
        );
      }
    }

    // Trigger event on visualizer component.
    if (modelGraph) {
      const nodeId = info?.nodeId || '';
      this.updateSelectedNode(
        nodeId,
        modelGraph.id,
        modelGraph.collectionLabel,
        modelGraph.nodesById[nodeId],
        paneId,
      );
    }
  }

  getModelGraphFromSelectedPane(): ModelGraph | undefined {
    return this.getPaneById(this.selectedPaneId())?.modelGraph;
  }

  getModelGraphFromPane(paneId: string): ModelGraph | undefined {
    return this.getPaneById(paneId)?.modelGraph;
  }

  getModelGraphFromPaneIndex(paneIndex: number): ModelGraph | undefined {
    const pane = this.panes()[paneIndex];
    return pane?.modelGraph;
  }

  getSelectedNodeInfoFromSelectedPane(): SelectedNodeInfo | undefined {
    return this.getPaneById(this.selectedPaneId())?.selectedNodeInfo;
  }

  getSelectedPane(): Pane | undefined {
    return this.getPaneById(this.selectedPaneId());
  }

  setPaneWidthFraction(leftFraction: number) {
    this.panes.update((panes) => {
      if (panes.length !== 2) {
        return panes;
      }
      panes[0].widthFraction = leftFraction;
      panes[1].widthFraction = 1 - leftFraction;
      return [...panes];
    });
    this.uiStateService.resizePane(leftFraction);
  }

  setSelectedNodeDataProviderRunId(paneId: string, runId: string | undefined) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.selectedNodeDataProviderRunId = runId;
      return [...panes];
    });
  }

  getSelectedNodeDataProviderRunId(paneId: string): string | undefined {
    return this.getPaneById(paneId)?.selectedNodeDataProviderRunId;
  }

  setPaneHasArtificialLayers(paneId: string, hasArtificialLayers: boolean) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.hasArtificialLayers = hasArtificialLayers;
      return [...panes];
    });
  }

  setNodeToReveal(paneId: string, nodeId: string | undefined) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.nodeIdToReveal = nodeId;
      return [...panes];
    });
  }

  closePane(paneId: string) {
    const panes = this.panes();
    const removedIndex = panes.findIndex((pane) => pane.id === paneId);
    if (removedIndex < 0 || panes.length <= 1) {
      return;
    }

    const prevBaseline = this.getBaselinePaneIndex();
    delete this.paneIdToGraph[paneId];
    delete this.paneIdToCurModelGraphs[paneId];
    this.panes.update((curPanes) => {
      // Remove pane.
      const idx = curPanes.findIndex((pane) => pane.id === paneId);
      if (idx >= 0 && curPanes.length > 1) {
        curPanes.splice(idx, 1);
        this.uiStateService.removePane(idx);
      }

      // Normalize remaining pane widths.
      if (curPanes.length === 1) {
        curPanes[0].widthFraction = 1;
      } else if (curPanes.length > 1) {
        const eq = 1 / curPanes.length;
        for (const pane of curPanes) {
          pane.widthFraction = eq;
        }
      }
      return [...curPanes];
    });

    if (removedIndex === prevBaseline) {
      this.setBaselinePaneIndex(0);
    } else if (removedIndex < prevBaseline) {
      this.setBaselinePaneIndex(prevBaseline - 1);
    }

    // Set selected pane.
    if (this.panes().length > 0) {
      this.selectPane(this.panes()[0].id);
    }
  }

  swapPane() {
    this.panes.update((panes) => {
      if (panes.length !== 2) {
        return panes;
      }
      return [panes[1], panes[0]];
    });

    this.uiStateService.swapPane();
  }

  getPaneById(id: string): Pane | undefined {
    return this.panes().find((pane) => pane.id === id);
  }

  getPaneIndexById(id: string): number {
    return this.panes().findIndex((pane) => pane.id === id);
  }

  getPaneIdByIndex(index: number): string {
    return this.panes()[index]?.id ?? '';
  }

  addSnapshot(snapshotData: SnapshotData, graphId: string, paneId: string) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (pane) {
        if (pane.snapshots == null) {
          pane.snapshots = {};
        }
        if (pane.snapshots[graphId] == null) {
          pane.snapshots[graphId] = [];
        }
        pane.snapshots[graphId].push(snapshotData);
      }
      return [...panes];
    });
  }

  deleteSnapshot(index: number, graphId: string, paneId: string) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (pane && pane.snapshots && pane.snapshots[graphId]) {
        pane.snapshots[graphId].splice(index, 1);
      }
      return [...panes];
    });
  }

  getGraphById(id: string): Graph | undefined {
    for (const collection of this.curGraphCollections()) {
      for (const graph of collection.graphs) {
        if (graph.id === id) {
          return graph;
        }
      }
    }
    return undefined;
  }

  addSubgraphBreadcrumbItem(
    paneId: string,
    prevGraphId: string,
    curGraphId: string,
    prevGraphSnapshot: SnapshotData,
  ) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      const curSubgraphBreadcrumbs = [...(pane.subgraphBreadcrumbs || [])];
      if (curSubgraphBreadcrumbs.length === 0) {
        curSubgraphBreadcrumbs.push({
          graphId: prevGraphId,
          snapshot: prevGraphSnapshot,
        });
      } else {
        curSubgraphBreadcrumbs[curSubgraphBreadcrumbs.length - 1] = {
          graphId: prevGraphId,
          snapshot: prevGraphSnapshot,
        };
      }
      curSubgraphBreadcrumbs.push({graphId: curGraphId});
      pane.subgraphBreadcrumbs = curSubgraphBreadcrumbs;
      return [...panes];
    });
  }

  setCurrentSubgraphBreadcrumb(paneId: string, index: number) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      let curSubgraphBreadcrumbs = [...(pane.subgraphBreadcrumbs || [])];
      curSubgraphBreadcrumbs.splice(index + 1);
      if (curSubgraphBreadcrumbs.length === 1) {
        curSubgraphBreadcrumbs = [];
      }
      pane.subgraphBreadcrumbs = curSubgraphBreadcrumbs;
      return [...panes];
    });
  }

  setSearchResults(paneId: string, searchResults: SearchResults) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.searchResults = searchResults;
      return [...panes];
    });
  }

  clearSearchResults(paneId: string) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      pane.searchResults = {results: {}};
      return [...panes];
    });
  }

  toggleShowOnNode(
    paneId: string,
    rendererId: string,
    type: string,
    valueToSet?: boolean,
  ) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      if (!pane.showOnNodeItemTypes) {
        pane.showOnNodeItemTypes = {};
      }
      if (pane.showOnNodeItemTypes[rendererId] == null) {
        pane.showOnNodeItemTypes[rendererId] = {};
      }
      if (pane.showOnNodeItemTypes[rendererId][type] == null) {
        pane.showOnNodeItemTypes[rendererId][type] = {selected: false};
      }
      const curRendererShowOnNodeItemTypes =
        pane.showOnNodeItemTypes[rendererId][type].selected;
      pane.showOnNodeItemTypes[rendererId] = {
        ...pane.showOnNodeItemTypes[rendererId],
      };
      pane.showOnNodeItemTypes[rendererId][type].selected =
        valueToSet == null ? !curRendererShowOnNodeItemTypes : valueToSet;
      pane.showOnNodeItemTypes = {
        ...pane.showOnNodeItemTypes,
      };
      return [...panes];
    });
  }

  setShowOnEdge(
    paneId: string,
    rendererId: string,
    type: string,
    filterText?: string,
    outputMetadataKey?: string,
    inputMetadataKey?: string,
    sourceNodeAttrKey?: string,
    targetNodeAttrKey?: string,
  ) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      if (!pane.showOnEdgeItems) {
        pane.showOnEdgeItems = {};
      }
      pane.showOnEdgeItems[rendererId] = {
        type,
        filterText,
        outputMetadataKey,
        inputMetadataKey,
        sourceNodeAttrKey,
        targetNodeAttrKey,
      };
      pane.showOnEdgeItems = {
        ...pane.showOnEdgeItems,
      };
      return [...panes];
    });
  }

  setShowOnNodeFilter(
    paneId: string,
    rendererId: string,
    type: string,
    filterRegex: string,
  ) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      if (!pane.showOnNodeItemTypes) {
        pane.showOnNodeItemTypes = {};
      }
      if (pane.showOnNodeItemTypes[rendererId] == null) {
        pane.showOnNodeItemTypes[rendererId] = {};
      }
      if (pane.showOnNodeItemTypes[rendererId][type] == null) {
        pane.showOnNodeItemTypes[rendererId][type] = {selected: false};
      }
      pane.showOnNodeItemTypes[rendererId][type].filterRegex = filterRegex;
      pane.showOnNodeItemTypes = {
        ...pane.showOnNodeItemTypes,
      };
      return [...panes];
    });
  }

  setShowOnNode(
    paneId: string,
    rendererId: string,
    types: Record<string, ShowOnNodeItemData>,
  ) {
    this.panes.update((panes) => {
      const pane = this.getPaneById(paneId);
      if (!pane) {
        return panes;
      }
      if (!pane.showOnNodeItemTypes) {
        pane.showOnNodeItemTypes = {};
      }
      pane.showOnNodeItemTypes = {
        ...pane.showOnNodeItemTypes,
      };
      pane.showOnNodeItemTypes[rendererId] = types;
      return [...panes];
    });
  }

  deleteShowOnNodeItemType(types: string[]) {
    this.panes.update((panes) => {
      for (const pane of panes) {
        pane.showOnNodeItemTypes = {...pane.showOnNodeItemTypes};
        for (const rendererId of Object.keys(pane.showOnNodeItemTypes)) {
          for (const type of types) {
            const showOnNodeItemData =
              pane.showOnNodeItemTypes[rendererId][type];
            if (showOnNodeItemData) {
              showOnNodeItemData.selected = false;
            }
          }
        }
      }
      return [...panes];
    });
  }

  getShowOnNodeItemTypes(
    paneId: string,
    rendererId: string,
  ): Record<string, ShowOnNodeItemData> {
    const pane = this.getPaneById(paneId);
    if (!pane) {
      return {};
    }
    // Make sure to return a copy of the data so that caller's won't accidentally
    // mutate it.
    return JSON.parse(
      JSON.stringify((pane.showOnNodeItemTypes || {})[rendererId] || {}),
    ) as Record<string, ShowOnNodeItemData>;
  }

  getSavedShowOnNodeItemTypes(): Record<string, ShowOnNodeItemData> {
    let curTypes: Record<string, ShowOnNodeItemData> = {};
    if (!this.testMode) {
      const data = this.localStorageService.getItem(
        LOCAL_STORAGE_KEY_SHOW_ON_NODE_ITEM_TYPES,
      );
      if (data) {
        curTypes = JSON.parse(data) as Record<string, ShowOnNodeItemData>;
      }
    }
    return curTypes;
  }

  getSavedShowOnEdgeItem(): ShowOnEdgeItemData | undefined {
    let curItem: ShowOnEdgeItemData | undefined = undefined;
    if (!this.testMode) {
      const data = this.localStorageService.getItem(
        LOCAL_STORAGE_KEY_SHOW_ON_EDGE_ITEM,
      );
      if (data) {
        curItem = JSON.parse(data) as ShowOnEdgeItemData;
      }
      // Try to load the old version of the data.
      else {
        const oldData = this.localStorageService.getItem(
          LOCAL_STORAGE_KEY_SHOW_ON_EDGE_ITEM_TYPES_V2,
        );
        if (oldData) {
          const oldItems = JSON.parse(oldData) as Record<
            string,
            ShowOnEdgeItemOldData
          >;
          if (oldItems[ShowOnEdgeItemType.TENSOR_SHAPE]?.selected) {
            curItem = {
              type: ShowOnEdgeItemType.TENSOR_SHAPE,
            };
          }
        }
      }
    }
    return curItem;
  }

  getShowOnEdgeItem(
    paneId: string,
    rendererId: string,
  ): ShowOnEdgeItemData | undefined {
    const pane = this.getPaneById(paneId);
    if (!pane) {
      return undefined;
    }
    // Make sure to return a copy of the data so that caller's won't accidentally
    // mutate it.
    const curShowOnEdgeItem = (pane.showOnEdgeItems || {})[rendererId];
    if (!curShowOnEdgeItem) {
      return undefined;
    }
    return JSON.parse(JSON.stringify(curShowOnEdgeItem)) as ShowOnEdgeItemData;
  }

  getGraphByPaneId(paneId: string): Graph {
    return this.paneIdToGraph[paneId];
  }

  updateCurrentModelGraph(paneId: string, modelGraph: ModelGraph) {
    this.paneIdToCurModelGraphs[paneId] = modelGraph;
  }

  getCurrentModelGraphFromPane(paneId: string): ModelGraph | undefined {
    return this.paneIdToCurModelGraphs[paneId];
  }

  updateSelectedNode(
    nodeId: string,
    graphId: string,
    collectionLabel: string,
    node?: ModelNode,
    paneId?: string,
  ) {
    const curSelectedNode = this.selectedNode();
    if (
      curSelectedNode?.nodeId !== nodeId ||
      curSelectedNode?.graphId !== graphId ||
      curSelectedNode?.collectionLabel !== collectionLabel
    ) {
      this.selectedNode.set({
        nodeId,
        graphId,
        collectionLabel,
        node,
        paneId,
      });
    }
  }

  updateHoveredNode(
    nodeId: string,
    graphId: string,
    collectionLabel: string,
    node?: ModelNode,
  ) {
    const curHoveredNode = this.hoveredNode();
    if (
      curHoveredNode?.nodeId !== nodeId ||
      curHoveredNode?.graphId !== graphId ||
      curHoveredNode?.collectionLabel !== collectionLabel
    ) {
      this.hoveredNode.set({
        nodeId,
        graphId,
        collectionLabel,
        node,
      });
    }
  }

  updateDoubleClickedNode(
    nodeId: string,
    graphId: string,
    collectionLabel: string,
    node?: ModelNode,
  ) {
    const curDoubleClickedNode = this.doubleClickedNode();
    if (
      curDoubleClickedNode?.nodeId !== nodeId ||
      curDoubleClickedNode?.graphId !== graphId ||
      curDoubleClickedNode?.collectionLabel !== collectionLabel
    ) {
      this.doubleClickedNode.set({
        nodeId,
        graphId,
        collectionLabel,
        node,
      });
    }
  }

  replaceGraph(graph: Graph) {
    this.processing.set('Processing...');

    this.workerService.worker.postMessage({eventType: WorkerEventType.CLEANUP});
    this.curInitialUiState.set(this.uiStateService.curUiState());

    const paneId = this.selectedPaneId();
    const curPane = this.getPaneById(paneId);

    // Update graph collections.
    const newGraphCollections: GraphCollection[] = [];
    for (const collection of this.curGraphCollections()) {
      const newGraphs: Graph[] = [];
      for (const curGraph of collection.graphs) {
        if (curGraph.id === graph.id) {
          newGraphs.push(graph);
        } else {
          newGraphs.push(curGraph);
        }
      }
      const newCollection: GraphCollection = {
        ...collection,
        graphs: newGraphs,
      };
      newGraphCollections.push(newCollection);
    }
    this.curGraphCollections.set([]);
    this.addGraphCollections(newGraphCollections);

    // Kick off graph processing.
    const processGraphReq: ProcessGraphRequest = {
      eventType: WorkerEventType.PROCESS_GRAPH_REQ,
      graph,
      showOnNodeItemTypes: this.getShowOnNodeItemTypes(paneId, paneId),
      nodeDataProviderRuns: {},
      config: this.config ? this.config() : undefined,
      paneId,
      groupNodeChildrenCountThreshold:
        this.getGroupNodeChildrenCountThreshold(),
      flattenLayers: curPane?.flattenLayers ?? false,
      keepLayersWithASingleChild: this.config()?.keepLayersWithASingleChild,
      initialLayout: true,
      replace: true,
      edgeTensorMode: this.claimInitialEdgeTensorMode(paneId, graph.id),
    };
    this.workerService.worker.postMessage(processGraphReq);
  }

  reset() {
    this.workerService.worker.postMessage({eventType: WorkerEventType.CLEANUP});

    this.curGraphCollections.set([]);
    this.curToLocateNodeInfo.set(undefined);
    this.curSelectedRenderer.set(undefined);
    this.config.set(undefined);
    this.curInitialUiState.set(undefined);
    this.panes.set([{id: genUid(), widthFraction: 1}]);
    this.selectedPaneId.set(this.panes()[0].id);
    this.paneLayout.set(undefined);
    this.baselinePaneIndex.set(0);
    this.remoteNodeDataPaths.set([]);
    this.groupNodeChildrenCountThresholdFromUrl = null;
    this.paneIdToGraph = {};
    this.paneIdToCurModelGraphs = {};
    this.collapsedGraphKeys.set(new Set<string>());

    this.init();
  }

  shouldPostMessageToParent(): boolean {
    if (!this.hostIsolated) {
      return true;
    }
    return (
      window.parent !== window && this.config()?.enablePostMessageApi === true
    );
  }

  setupWorker() {
    if (this.workerInitialized) {
      return;
    }
    this.workerInitialized = true;
    this.workerService.init(this.onPortal);
    this.workerService.worker.addEventListener('message', (event) => {
      const workerEvent = event.data as WorkerEvent;
      switch (workerEvent.eventType) {
        // A `Graph` is processed into a `ModelGraph`.
        case WorkerEventType.PROCESS_GRAPH_RESP:
          this.handleGraphProcessed(
            workerEvent.modelGraph,
            workerEvent.paneId,
            workerEvent.replace === true,
          );
          break;
        default:
          break;
      }
    });
  }

  toggleGraphCollapse(key: string) {
    const collapsed = this.collapsedGraphKeys();
    const newSet = new Set(collapsed);
    if (newSet.has(key)) {
      newSet.delete(key);
    } else {
      newSet.add(key);
    }
    this.collapsedGraphKeys.set(newSet);
  }

  private init() {
    // Set default renderer.
    this.curSelectedRenderer.set({
      id: this.panes()[0].id,
      ownerType: RendererOwner.GRAPH_PANEL,
    });

    const params = new URLSearchParams(document.location.search);
    this.testMode = params.get('test_mode') === '1';
    this.groupNodeChildrenCountThresholdFromUrl = params.get(
      'groupNodeChildrenCountThreshold',
    );

    // Load saved show on node item types.
    const pane = this.panes()[0];
    pane.showOnNodeItemTypes = {[pane.id]: this.getSavedShowOnNodeItemTypes()};
    const savedShowOnEdgeItem = this.getSavedShowOnEdgeItem();
    if (savedShowOnEdgeItem) {
      pane.showOnEdgeItems = {[pane.id]: savedShowOnEdgeItem};
    } else {
      pane.showOnEdgeItems = {};
    }
  }

  private handleGraphProcessed(
    modelGraph: ModelGraph,
    paneId: string,
    replace: boolean,
  ) {
    if (!replace) {
      this.panes.update((panes) => {
        for (const pane of panes) {
          if (pane.id === paneId) {
            pane.modelGraph = modelGraph;
            break;
          }
        }
        return [...panes];
      });
      this.modelGraphProcessed$.next({
        paneIndex: this.getPaneIndexById(paneId),
        modelGraph,
      });
    } else {
      // Replace the processed model graph in the corresponding pane,
      this.panes.update((panes) => {
        for (const pane of panes) {
          if (pane.modelGraph?.id === modelGraph.id) {
            pane.modelGraph = modelGraph;
            pane.snapshots = undefined;
            this.updateCurrentModelGraph(pane.id, modelGraph);
          }
        }
        return [...panes];
      });
      this.processing.set('');
    }
  }

  private setPaneLoading(paneId: string) {
    this.panes.update((panes) => {
      for (const pane of panes) {
        if (pane.id === paneId) {
          pane.modelGraph = undefined;
          break;
        }
      }
      return [...panes];
    });
  }

  private getGroupNodeChildrenCountThreshold() {
    let groupNodeChildrenCountThreshold =
      DEFAULT_GROUP_NODE_CHILDREN_COUNT_THRESHOLD;
    if (this.config) {
      groupNodeChildrenCountThreshold =
        this.config()?.artificialLayerNodeCountThreshold ||
        DEFAULT_GROUP_NODE_CHILDREN_COUNT_THRESHOLD;
    }
    if (this.groupNodeChildrenCountThresholdFromUrl != null) {
      groupNodeChildrenCountThreshold = Number(
        this.groupNodeChildrenCountThresholdFromUrl,
      );
    }
    return groupNodeChildrenCountThreshold;
  }
}
