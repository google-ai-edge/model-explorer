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
  ChangeDetectorRef,
  DestroyRef,
  Directive,
  effect,
  ElementRef,
  EventEmitter,
  HostListener,
  inject,
  Input,
  input,
  OnChanges,
  OnDestroy,
  OnInit,
  Output,
  SimpleChanges,
  untracked,
} from '@angular/core';
import {takeUntilDestroyed} from '@angular/core/rxjs-interop';
import {MatSnackBar} from '@angular/material/snack-bar';
import {loadGraphsJson} from '../../common/utils';
import {AppService, MAX_PANES} from './app_service';
import {GLOBAL_KEY} from './common/consts';
import {Graph, GraphCollection} from './common/input_graph';
import {ModelGraph, OpNode} from './common/model_graph';
import {
  SelectionDismissedDetail,
  TensorDecoration,
  TensorEventDetail,
  TensorHoveredDetail,
} from './common/tensor_decoration';
import {TensorRef} from './common/tensor_ref';
import {
  CommandType,
  ModelGraphProcessedEvent,
  NodeAttributePairs,
  NodeDataProviderData,
  NodeDataProviderGraphData,
  NodeInfo,
  SyncNavigationModeChangedEvent,
  ViewOnEdgeMode,
} from './common/types';
import {
  genUid,
  inInputElement,
  isOpNode,
  isWebGlAvailable,
} from './common/utils';
import {type VisualizerConfig} from './common/visualizer_config';
import {type VisualizerUiState} from './common/visualizer_ui_state';
import {WorkerEventType} from './common/worker_events';
import {DiffStateService} from './diff_state_service';
import {ME_HOST_ISOLATED} from './host_isolation';
import {NodeDataProviderExtensionService} from './node_data_provider_extension_service';
import {NodeStylerService} from './node_styler_service';
import {PaneViewportService} from './pane_viewport_service';
import {
  FitPaneGraphOptions,
  FocusNodeOptions,
  PaneViewport,
  PaneViewportTarget,
  SetPaneSelectionOptions,
  SetPaneViewportOptions,
} from './pane_viewport_types';
import {SyncNavigationService} from './sync_navigation_service';
import {TensorDecorationService} from './tensor_decoration_service';
import {ThreejsService} from './threejs_service';
import {UiStateService} from './ui_state_service';
import {VisualizerThemeService} from './visualizer_theme_service';
import {WorkerService} from './worker_service';

/** Base class for model graph visualizer component. */
@Directive()
export abstract class ModelGraphVisualizerBase
  implements OnInit, OnDestroy, OnChanges
{
  @Input({required: true}) graphCollections!: GraphCollection[];

  /** Some visualization related configs. See `VisualizerConfig` for details. */
  @Input() config?: VisualizerConfig;

  /** The UI state to restore on init. */
  @Input() initialUiState?: VisualizerUiState;

  /** Benchmark mode. */
  @Input() benchmark = false;

  /** The theme ('light' or 'dark') of the visualizer. */
  readonly theme = input<string>('light');

  /** The sources (file paths) of node data. */
  @Input() nodeDataSources: string[] = [];

  /** Whether the visualizer is running on AI Edge Portal. */
  @Input() onPortal = false;

  /** Triggered when the title is clicked. */
  @Output() readonly titleClicked = new EventEmitter<void>();

  /**
   * Triggered when UI state changes.
   *
   * UI state includes the current selected node, expanded layers, split-pane
   * status, etc. Save the event data and feed it back to `initialUiState` above
   * to restore the state on init.
   */
  @Output() readonly uiStateChanged = new EventEmitter<VisualizerUiState>();

  /** Triggered when a model graph has been processed. */
  @Output()
  readonly modelGraphProcessed = new EventEmitter<ModelGraphProcessedEvent>();

  /** Triggered when a remote node data paths are updated. */
  @Output() readonly remoteNodeDataPathsChanged = new EventEmitter<string[]>();

  /** Triggered when the sync navigation mode is changed. */
  @Output() readonly syncNavigationModeChanged =
    new EventEmitter<SyncNavigationModeChangedEvent>();

  /** Triggered when the selected node is changed. */
  @Output() readonly selectedNodeChanged = new EventEmitter<NodeInfo>();

  /** Triggered when the hovered node is changed. */
  @Output() readonly hoveredNodeChanged = new EventEmitter<NodeInfo>();

  /** Triggered when the double clicked node is changed. */
  @Output() readonly doubleClickedNodeChanged = new EventEmitter<NodeInfo>();

  /** Triggered when the node search shortcut (Ctrl/Cmd+F) is pressed. */
  @Output() readonly nodeSearchTriggered = new EventEmitter<void>();

  /** Triggered when the node styler dialog is opened. */
  @Output() readonly nodeStylerOpened = new EventEmitter<void>();

  /** Triggered when a user selects a tensor via badge, picker, or terminal stub. */
  @Output() readonly tensorSelected = new EventEmitter<TensorEventDetail>();

  /** Triggered when pointer/keyboard hover enters or leaves a tensor. */
  @Output() readonly tensorHovered = new EventEmitter<TensorHoveredDetail>();

  /** Triggered when the user dismisses active selection via background click or Escape. */
  @Output() readonly selectionDismissed =
    new EventEmitter<SelectionDismissedDetail>();

  curProcessedModelGraph?: ModelGraph;
  ready = false;
  readonly isWebGlAvailable = isWebGlAvailable();

  readonly appService = inject(AppService);
  readonly diffStateService = inject(DiffStateService);
  readonly syncNavigationService = inject(SyncNavigationService);
  readonly changeDetectorRef = inject(ChangeDetectorRef);
  readonly destroyRef = inject(DestroyRef);
  readonly el = inject(ElementRef<HTMLElement>);
  readonly workerService = inject(WorkerService);
  readonly snackBar = inject(MatSnackBar);
  readonly threejsService = inject(ThreejsService);
  readonly uiStateService = inject(UiStateService);
  readonly nodeDataProviderExtensionService = inject(
    NodeDataProviderExtensionService,
  );
  readonly nodeStylerService = inject(NodeStylerService);
  readonly visualizerThemeService = inject(VisualizerThemeService);
  readonly paneViewportService = inject(PaneViewportService);
  readonly tensorDecorationService = inject(TensorDecorationService);
  private readonly hostIsolated = inject(ME_HOST_ISOLATED);
  private isActiveInstance = !this.hostIsolated;
  private windowMessageListenerAttached = false;
  private initialized = false;
  private destroyed = false;

  private readonly mouseDownHandler = (event: MouseEvent) => {
    if (!this.appService.shouldPostMessageToParent()) {
      return;
    }
    window.parent.postMessage(
      {
        'cmd': 'model-explorer-mousedown',
      },
      '*',
    );
  };

  private readonly activeInstanceListener = (event: Event) => {
    this.isActiveInstance = event
      .composedPath()
      .includes(this.el.nativeElement);
  };

  private readonly windowMessageHandler = (e: MessageEvent) => {
    if (
      this.hostIsolated &&
      e.source !== window.parent &&
      e.source !== window
    ) {
      return;
    }
    const rawData = e.data;
    if (rawData == null || typeof rawData !== 'object') {
      return;
    }
    const data = rawData as Record<string, unknown>;
    switch (data['cmd']) {
      case 'model-explorer-load-node-data-file': {
        const path = data['path'];
        if (typeof path === 'string' && path !== '') {
          this.handleGetNodeDataPathFromPostMessage(path);
        }
        break;
      }
      case 'model-explorer-select-node-by-output-tensor-name': {
        const tensorName = data['tensorName'];
        if (typeof tensorName === 'string' && tensorName !== '') {
          this.handleSelectNodeByOutputTensorNameFromPostMessage(tensorName);
        }
        break;
      }
      case 'model-explorer-select-node-by-node-id': {
        const nodeId = data['nodeId'];
        if (typeof nodeId === 'string' && nodeId !== '') {
          this.handleSelectNodeByNodeIdFromPostMessage(nodeId);
        }
        break;
      }
      case 'model-explorer-load-graph-collections': {
        const graphJson = data['graphCollections'];
        const fileName =
          typeof data['fileName'] === 'string' && data['fileName'] !== ''
            ? data['fileName']
            : 'postMessage';
        if (graphJson) {
          // tslint:disable-next-line:no-any Matches loadGraphsJson input contract.
          const result = loadGraphsJson(graphJson as any, fileName);
          if (result.graphCollections) {
            this.appService.reset();
            this.uiStateService.reset();
            this.appService.addGraphCollections(result.graphCollections);
            const graphCollections = this.appService.curGraphCollections();
            if (
              graphCollections.length > 0 &&
              graphCollections[0].graphs.length > 0
            ) {
              this.appService.selectGraphInCurrentPane(
                graphCollections[0].graphs[0],
              );
            }
          }
        }
        break;
      }
      default:
        break;
    }
  };

  constructor() {

    if (this.hostIsolated) {
      document.addEventListener(
        'pointerdown',
        this.activeInstanceListener,
        true,
      );
      document.addEventListener('focusin', this.activeInstanceListener, true);
    }

    effect(() => {
      const curUiState = this.uiStateService.curUiState();
      if (!curUiState) {
        return;
      }
      this.uiStateChanged.emit(curUiState);
    });

    effect(() => {
      this.remoteNodeDataPathsChanged.emit(
        this.appService.remoteNodeDataPaths(),
      );
    });

    effect(() => {
      this.selectedNodeChanged.emit(this.appService.selectedNode());
    });

    effect(() => {
      this.hoveredNodeChanged.emit(this.appService.hoveredNode());
    });

    effect(() => {
      this.doubleClickedNodeChanged.emit(this.appService.doubleClickedNode());
    });

    effect(() => {
      const curTheme = this.theme();
      if (!this.hostIsolated) {
        document.body.dataset['metheme'] = curTheme;
      }
      untracked(() => {
        this.appService.theme.update(() => curTheme);
      });
    });

    effect(() => {
      this.appService.config();
      if (this.initialized && !this.destroyed) {
        this.syncWindowMessageListener();
      }
    });

    this.appService.modelGraphProcessed$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((event) => {
        this.modelGraphProcessed.next(event);
      });

    this.syncNavigationService.syncNavigationModeChanged$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((event) => {
        this.syncNavigationModeChanged.next(event);
      });

    this.tensorDecorationService.tensorSelected$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((detail) => {
        this.tensorSelected.emit(detail);
        this.syncNavigationService.updateTensorNavigationSource({
          paneIndex: detail.paneIndex,
          tensor: detail.tensor,
        });
      });

    this.tensorDecorationService.tensorHovered$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((detail) => {
        this.tensorHovered.emit(detail);
      });

    this.tensorDecorationService.selectionDismissed$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((detail) => {
        this.selectionDismissed.emit(detail);
        this.syncNavigationService.updateTensorNavigationSource({
          paneIndex: detail.paneIndex,
          tensor: null,
        });
      });

    this.initThreejs();

    // Data and functions needed for testing.
    if (!this.hostIsolated) {
      // tslint:disable-next-line:no-any Allow arbitrary types.
      const windowAny = window as any;
      if (windowAny[GLOBAL_KEY] == null) {
        windowAny[GLOBAL_KEY] = {
          renderers: {},
        };
      }
    }
  }

  ngOnInit() {
    this.initInternal();
  }

  ngOnChanges(changes: SimpleChanges) {
    if (changes['graphCollections']) {
      if (!changes['graphCollections'].isFirstChange()) {
        this.appService.reset();
        this.uiStateService.reset();
        this.tensorDecorationService.reset();
        this.cleanUp();
        this.initInternal();
      }
    }
  }

  ngOnDestroy() {
    this.destroyed = true;
    if (this.hostIsolated) {
      document.removeEventListener(
        'pointerdown',
        this.activeInstanceListener,
        true,
      );
      document.removeEventListener(
        'focusin',
        this.activeInstanceListener,
        true,
      );
    }
    this.cleanUp();
  }

  @HostListener('document:keydown', ['$event'])
  handleKeyboardEvent(event: KeyboardEvent) {
    if (this.hostIsolated && !this.isActiveInstance) {
      return;
    }
    // Press "SPACE" to zoom-to-fit the currently selected renderer.
    if (event.key === ' ' && !event.defaultPrevented) {
      if (!inInputElement()) {
        this.appService.spaceKeyToZoomFitClicked.next({});
      }
    }
    // Press ctrl/cmd+f for search.
    else if (event.key === 'f' && (event.ctrlKey || event.metaKey)) {
      if (!inInputElement()) {
        if (!this.config?.hideTitleBar) {
          event.preventDefault();
        }
        this.nodeSearchTriggered.emit();
        this.appService.searchKeyClicked.next({});
      }
    }
    // Press "Escape" to dismiss active tensor selection or open picker in the
    // selected pane (skip if already handled by `#tensor-picker` or nothing active).
    else if (event.key === 'Escape') {
      if (!event.defaultPrevented && !inInputElement()) {
        const selectedPane =
          this.appService.getSelectedPane() ?? this.appService.panes()[0];
        const hasActiveState = (paneId: string) =>
          this.tensorDecorationService.getSelectedTensor(paneId) != null ||
          this.tensorDecorationService.hasOpenPicker(paneId);
        const targetPane =
          selectedPane && hasActiveState(selectedPane.id)
            ? selectedPane
            : this.appService.panes().find((pane) => hasActiveState(pane.id));
        if (targetPane) {
          const paneIndex = this.appService.getPaneIndexById(targetPane.id);
          this.tensorDecorationService.emitUserSelectionDismissed({
            paneIndex: paneIndex >= 0 ? paneIndex : 0,
            trigger: 'escape',
          });
        }
      }
    }
  }

  handleDragOver(event: DragEvent) {
    // This needs to be here to disable unnecessary drop animation.
    event.preventDefault();
  }

  async handleDrop(event: DragEvent) {
    if (!event.dataTransfer) {
      return;
    }
    event.stopPropagation();
    event.preventDefault();

    // Collect the dropped node data files.
    const files: File[] = [];
    if (event.dataTransfer?.items) {
      // Use DataTransferItemList interface to access the file(s)
      Array.from(event.dataTransfer.items).forEach((item, i) => {
        // If dropped items aren't files, reject them
        if (item.kind === 'file') {
          const file = item.getAsFile();
          if (file) {
            files.push(file);
          }
        }
      });
    } else {
      // Use DataTransfer interface to access the file(s)
      files.push(...Array.from(event.dataTransfer?.files || []));
    }

    // Handle the dropped node data json files.
    let hasValidFiles = false;
    if (files.length !== 0) {
      for (const file of files) {
        if (!file.name.endsWith('.json')) {
          continue;
        }

        // Read json file.
        const fileReader = new FileReader();
        // tslint:disable-next-line:no-any Allow arbitrary types.
        const jsonObj = await new Promise<any>((resolve) => {
          fileReader.onload = (event) => {
            const jsonObj = JSON.parse(
              event.target?.result as string,
              // tslint:disable-next-line:no-any Allow arbitrary types.
            ) as any;
            resolve(jsonObj);
          };
          fileReader.readAsText(file);
        });

        // Add to graph
        //
        // Node data for a single graph.
        if (
          jsonObj['results'] != null &&
          jsonObj['results']['results'] == null
        ) {
          this.addNodeDataProviderData(file.name, jsonObj);
          hasValidFiles = true;
        }
        // Node data for a model.
        else if (
          Object.values(jsonObj).some(
            // tslint:disable-next-line:no-any Allow arbitrary types.
            (value: any) => value['results'] != null,
          )
        ) {
          this.addNodeDataProviderDataWithGraphIndex(file.name, jsonObj);
          hasValidFiles = true;
        }
      }
    }

    if (!hasValidFiles) {
      this.snackBar.open('File(s) not supported', 'Dismiss');
    }
  }

  /**
   * Select the given node with all its parent layers expanded.
   *
   * @param nodeId the id of the node to search for.
   * @param graphId the id of the graph to search for the given node.
   * @param collectionLabel (optional) the label of the collection to search for
   *     the given node. If unset, we will go through all collections in
   *     `graphCollections`.
   * @param paneIndex the index of the pane (0 or 1) to select the node in.
   */
  selectNode(
    nodeId: string,
    graphId: string,
    collectionLabel?: string,
    paneIndex = 0,
  ) {
    // Find the collection.
    let collectionsToSearch: GraphCollection[] =
      this.appService.curGraphCollections();
    if (collectionLabel) {
      const collection = this.appService
        .curGraphCollections()
        .find(
          (collection) =>
            collection.label.toLowerCase() === collectionLabel.toLowerCase(),
        );
      if (!collection) {
        console.warn(
          `Failed to locate collection with label "${collectionLabel}"`,
        );
        return;
      }
      collectionsToSearch = [collection];
    }

    // Find the graph.
    let targetGraph: Graph | undefined = undefined;
    for (const collection of collectionsToSearch) {
      const graph = collection.graphs.find((graph) => graph.id === graphId);
      if (graph) {
        targetGraph = graph;
        break;
      }
    }
    if (!targetGraph) {
      console.warn(`Failed to locate graph with id "${graphId}"`);
      return;
    }

    // Reveal node.
    this.appService.selectGraphInPane(targetGraph, paneIndex);
    const paneId = this.appService.getPaneIdByIndex(paneIndex);
    if (!paneId) {
      return;
    }
    this.appService.curInitialUiState.set(undefined);
    this.appService.selectNode(paneId, undefined);
    this.appService.curToLocateNodeInfo.set(undefined);
    this.appService.setNodeToReveal(paneId, nodeId);
  }

  /**
   * Adds data for node data provider.
   *
   * @param name the name of the data to add.
   * @param data the data to add.
   * @param paneIndex the index of the pane to add data for.
   * @param clearExisting whether to clear existing data before adding new one.
   */
  addNodeDataProviderData(
    name: string,
    data: NodeDataProviderGraphData,
    paneIndex = 0,
    clearExisting = false,
  ) {
    const modelGraph = this.appService.getModelGraphFromPaneIndex(paneIndex);
    if (!modelGraph) {
      console.warn(`Model graph in pane with index ${paneIndex} doesn't exist`);
      return;
    }
    this.nodeDataProviderExtensionService.addRun(
      genUid(),
      name,
      '',
      modelGraph,
      {[modelGraph.id]: data},
      clearExisting,
    );
  }

  /**
   * Adds data with graph index for node data provider.
   *
   * @param name the name of the data to add.
   * @param data the data to add.
   * @param paneIndex the index of the pane to add data for.
   * @param clearExisting whether to clear existing data before adding new one.
   */
  addNodeDataProviderDataWithGraphIndex(
    name: string,
    data: NodeDataProviderData,
    paneIndex = 0,
    clearExisting = false,
  ) {
    const modelGraph = this.appService.getModelGraphFromPaneIndex(paneIndex);
    if (!modelGraph) {
      console.warn(`Model graph in pane with index ${paneIndex} doesn't exist`);
      return;
    }
    this.nodeDataProviderExtensionService.addRun(
      genUid(),
      name,
      '',
      modelGraph,
      data,
      clearExisting,
    );
  }

  /**
   * Adds attributes for the given node in the graph from the given pane.
   *
   * Note that this method only works when called after the graph has been
   * processed. To ensure this, listen to the `modelGraphProcessed` event and
   * call this method after the event is emitted. The event payload includes
   * the processed graph (from which you can get the graph ID) and the index of
   * the pane where the graph is located. You can use the graph ID to identify
   * the appropriate node attributes to add within your application, and use
   * the pane index to call this method.
   *
   * @param nodeId the id of the node to add attributes for.
   * @param attrs the attributes to add.
   * @param paneIndex the index of the pane to add attributes for. The system
   *   will try to find the node in the processed graph of this pane.
   */
  addNodeAttributes(nodeId: string, attrs: NodeAttributePairs, paneIndex = 0) {
    const modelGraph = this.appService.getModelGraphFromPaneIndex(paneIndex);
    if (!modelGraph) {
      console.warn(`Model graph in pane with index ${paneIndex} doesn't exist`);
      return;
    }
    const node = modelGraph.nodesById[nodeId];
    if (!node) {
      console.warn(`Node with id "${nodeId}" not found`);
      return;
    }
    if (isOpNode(node)) {
      node.attrs = {...node.attrs, ...attrs};
    }

    // Update the model graph cache in the worker so that it includes the
    // updated node attributes.
    this.workerService.worker.postMessage({
      eventType: WorkerEventType.UPDATE_MODEL_GRAPH_CACHE_WITH_NODE_ATTRIBUTES,
      modelGraphId: modelGraph.id,
      nodeId,
      attrs,
      paneId: this.appService.panes()[paneIndex].id,
    });
  }

  /**
   * Expands all layers for the graph in the given pane.
   *
   * @param paneIndex the index of the pane to expand all layers in.
   */
  expandAllLayers(paneIndex = 0) {
    this.appService.expandOrCollapseAllGraphLayersClicked.next({
      expandOrCollapse: true,
      rendererId: this.appService.getPaneIdByIndex(paneIndex),
    });
  }

  /**
   * Collapses all layers for the graph in the given pane.
   *
   * @param paneIndex the index of the pane to collapse all layers in.
   */
  collapseAllLayers(paneIndex = 0) {
    this.appService.expandOrCollapseAllGraphLayersClicked.next({
      expandOrCollapse: false,
      rendererId: this.appService.getPaneIdByIndex(paneIndex),
    });
  }

  /**
   * Collapses the info panel in the given pane.
   *
   * @param paneIndex the index of the pane to collapse the info panel in.
   */
  collapseInfoPanel(paneIndex = 0) {
    this.appService.command.next({
      type: CommandType.COLLAPSE_INFO_PANEL,
      paneIndex,
    });
  }

  /**
   * Shows the info panel in the given pane.
   *
   * @param paneIndex the index of the pane to show the info panel in.
   */
  showInfoPanel(paneIndex = 0) {
    this.appService.command.next({
      type: CommandType.SHOW_INFO_PANEL,
      paneIndex,
    });
  }

  /**
   * Sets the view on edge mode in the given pane.
   *
   * @param mode the view on edge mode to set.
   * @param paneIndex the index of the pane to set the view on edge mode in.
   * @param value the value to set if the mode needs a value to work (e.g. the
   *   metadata key in ViewOnEdgeMode.OUTPUT_METADATA).
   */
  setViewOnEdge(mode: ViewOnEdgeMode, paneIndex = 0, value = '') {
    this.appService.command.next({
      type: CommandType.SET_VIEW_ON_EDGE,
      mode,
      value,
      paneIndex,
    });
  }

  /**
   * Replaces the existing graphs in the visualizer with the given graph,
   * matching by graph id.
   */
  replaceGraph(graph: Graph) {
    this.appService.replaceGraph(graph);
  }

  /**
   * Sets the message to be shown next to the title logo with a loading spinner.
   *
   * Set it to empty string to hide the message.
   */
  setProcessing(msg: string) {
    this.appService.processing.set(msg);
  }

  async loadRemoteNodeDataPaths(paths: string[], modelGraph: ModelGraph) {
    console.warn('[Model Explorer startup] Loading remote node data paths', {
      graphId: modelGraph.id,
      collectionLabel: modelGraph.collectionLabel,
      pathCount: paths.length,
    });

    await Promise.all(
      paths.map((path) =>
        this.nodeDataProviderExtensionService.addRunFromRemoteSource(
          path,
          modelGraph,
        ),
      ),
    );

    console.warn('[Model Explorer startup] Loaded remote node data paths', {
      graphId: modelGraph.id,
      collectionLabel: modelGraph.collectionLabel,
      pathCount: paths.length,
    });
  }

  setVisualizerConfig(config: VisualizerConfig) {
    this.appService.config.set(config);
    if (this.initialized && !this.destroyed) {
      this.syncWindowMessageListener();
    }
  }

  forceRerenderGraphs() {
    this.appService.reRenderTrigger.next({});
  }

  /** Invalidates cached `--me-*` theme tokens and repaints active renderers. */
  refreshTheme(): void {
    this.visualizerThemeService.refreshTheme();
  }

  /** Reads the active viewport state for the given pane index. */
  readPaneViewport(paneIndex = 0): PaneViewport | null {
    return this.paneViewportService.readPaneViewport(paneIndex);
  }

  /** Sets the viewport center and zoom for the given pane index. */
  setPaneViewport(
    viewport: PaneViewportTarget,
    paneIndex = 0,
    options?: SetPaneViewportOptions,
  ): boolean {
    return this.paneViewportService.setPaneViewport(
      viewport,
      paneIndex,
      options,
    );
  }

  /** Zooms and centers the given pane to fit its currently rendered graph. */
  fitPaneGraph(paneIndex = 0, options?: FitPaneGraphOptions): boolean {
    return this.paneViewportService.fitPaneGraph(paneIndex, options);
  }

  /** Frames the given rendered node in the pane using geometry options. */
  focusNodeViewport(
    nodeId: string,
    paneIndex = 0,
    options?: FocusNodeOptions,
  ): boolean {
    return this.paneViewportService.focusNodeViewport(
      nodeId,
      paneIndex,
      options,
    );
  }

  /** Selects or clears (`''`) a node in the given pane without camera pan. */
  setPaneSelection(
    nodeId: string,
    paneIndex = 0,
    options?: SetPaneSelectionOptions,
  ): boolean {
    return this.paneViewportService.setPaneSelection(
      nodeId,
      paneIndex,
      options,
    );
  }

  /** Overrides the pane WebGL background color (`#rrggbb`) or resets (`null`). */
  setPaneBackground(color: string | null, paneIndex = 0): boolean {
    return this.paneViewportService.setPaneBackground(color, paneIndex);
  }

  /**
   * Replaces tensor decorations for paneIndex, or for all panes by
   * tensor.graphId when omitted ([] clears). A non-empty set switches
   * ShowOnEdge to "Tensor badges" unless the user chose an item this session.
   * Emits no tensor events.
   */
  setTensorDecorations(
    decorations: readonly TensorDecoration[],
    paneIndex?: number,
  ): void {
    this.tensorDecorationService.setTensorDecorations(decorations, paneIndex);
  }

  /** Programmatically sets or clears (`null`) the selected tensor without emitting events. */
  setSelectedTensor(tensor: TensorRef | null, paneIndex = 0): boolean {
    return this.tensorDecorationService.setSelectedTensor(tensor, paneIndex);
  }

  get hasNoGraphs(): boolean {
    // Calculate number of graphs in graphCollections and return
    // true if the count is 0.
    return (
      this.appService
        .curGraphCollections()
        .reduce((acc, collection) => acc + collection.graphs.length, 0) === 0
    );
  }

  get showTitleBar(): boolean {
    return !this.config?.hideTitleBar;
  }

  private initInternal() {
    this.appService.onPortal = this.onPortal;
    this.appService.setupWorker();
    this.visualizerThemeService.init(this.el);

    this.appService.config.set(this.config || {});
    this.appService.addGraphCollections(this.graphCollections);
    const curGraphCollections = this.appService.curGraphCollections();
    this.appService.curInitialUiState.set(this.initialUiState);
    if (this.config?.nodeStylerRules) {
      this.nodeStylerService.rules.set(this.config.nodeStylerRules);
    }

    // No initial ui state. Use the graph with the most node counts as the
    // default selected graph.
    if (!this.initialUiState || this.initialUiState.paneStates.length === 0) {
      if (
        curGraphCollections.length > 0 &&
        curGraphCollections[0].graphs.length > 0
      ) {
        // Sort graphs in curGraphCollections[0] by their nodes count in
        // descending order.
        const sortedGraphs = [...curGraphCollections[0].graphs].sort(
          (a, b) => b.nodes.length - a.nodes.length,
        );
        // Select the graph with the most node counts.
        const selectedGraph = sortedGraphs[0];
        this.appService.selectGraphInCurrentPane(selectedGraph);
      }
    }
    // Initial ui state exists.
    else {
      const requestedPaneStates = this.initialUiState.paneStates.slice(
        0,
        MAX_PANES,
      );
      const paneCount = requestedPaneStates.length;
      this.appService.paneLayout.set(this.initialUiState.layout);
      this.uiStateService.setLayout(this.initialUiState.layout);

      const fallbackGraph = curGraphCollections[0]?.graphs[0];
      const resolvePaneGraph = (paneState: {
        selectedCollectionLabel: string;
        selectedGraphId: string;
      }): Graph | undefined =>
        this.findGraphFromCollections(
          paneState.selectedCollectionLabel,
          paneState.selectedGraphId,
        ) ?? fallbackGraph;

      // One pane.
      if (paneCount === 1) {
        const paneState = requestedPaneStates[0];
        const initialLayout =
          paneState.selectedNodeId === '' &&
          paneState.deepestExpandedGroupNodeIds.length === 0;
        const selectedGraph = resolvePaneGraph(paneState);
        const flattenLayers = paneState.flattenLayers === true;
        if (selectedGraph) {
          this.appService.selectGraphInCurrentPane(
            selectedGraph,
            flattenLayers,
            undefined,
            initialLayout,
          );
        }
        this.appService.setFlattenLayersInCurrentPane(flattenLayers);
      }
      // Multi-pane (2..MAX_PANES).
      else {
        const pane0 = requestedPaneStates[0];
        const flattenLayers0 = pane0.flattenLayers === true;
        const selectedGraph0 = resolvePaneGraph(pane0);
        if (selectedGraph0) {
          this.appService.selectGraphInCurrentPane(
            selectedGraph0,
            flattenLayers0,
          );
        }
        this.appService.setFlattenLayersInCurrentPane(flattenLayers0);

        for (let i = 1; i < paneCount; i++) {
          const paneState = requestedPaneStates[i];
          const flattenLayers = paneState.flattenLayers === true;
          const selectedGraph = resolvePaneGraph(paneState);
          if (!selectedGraph) {
            continue;
          }
          if (paneCount === 2) {
            this.appService.openGraphInSplitPane(selectedGraph, flattenLayers);
          } else {
            this.appService.addPaneWithGraph(
              selectedGraph,
              flattenLayers,
              /* initialLayout= */ true,
              paneState.widthFraction,
            );
          }
        }

        // Apply baseline pane index (default 0, clamped to 0..paneCount-1).
        if (this.initialUiState.baselinePaneIndex != null) {
          this.appService.setBaselinePaneIndex(
            this.initialUiState.baselinePaneIndex,
          );
        } else {
          this.appService.setBaselinePaneIndex(0);
        }

        // Select requested pane (scan all panes 0..paneCount-1).
        const selectedIdx = requestedPaneStates.findIndex((p) => p.selected);
        if (selectedIdx >= 0) {
          this.appService.selectPaneByIndex(selectedIdx);
        }

        // Apply pane width fractions.
        if (paneCount === 2) {
          this.appService.setPaneWidthFraction(pane0.widthFraction);
        } else {
          this.appService.setPaneWidthFractions(
            requestedPaneStates.map((p) => p.widthFraction),
          );
        }
      }
    }

    this.el.nativeElement.addEventListener(
      'mousedown',
      this.mouseDownHandler,
      true,
    );
    this.initialized = true;
    this.syncWindowMessageListener();
  }

  private syncWindowMessageListener(): void {
    const shouldListen =
      !this.hostIsolated ||
      this.appService.config()?.enablePostMessageApi === true;
    if (shouldListen && !this.windowMessageListenerAttached) {
      window.addEventListener('message', this.windowMessageHandler);
      this.windowMessageListenerAttached = true;
    } else if (!shouldListen && this.windowMessageListenerAttached) {
      window.removeEventListener('message', this.windowMessageHandler);
      this.windowMessageListenerAttached = false;
    }
  }

  protected findGraphFromCollections(
    collectionLabel: string,
    graphId: string,
  ): Graph | undefined {
    for (const collection of this.appService.curGraphCollections()) {
      for (const graph of collection.graphs) {
        if (
          graph.id === graphId &&
          // The old url has the collectionLabel set to ''.
          (collectionLabel === '' || graph.collectionLabel === collectionLabel)
        ) {
          return graph;
        }
      }
    }
    return undefined;
  }

  protected handleGetNodeDataPathFromPostMessage(path: string) {
    const modelGraph = this.appService.getModelGraphFromPaneIndex(0);
    if (!modelGraph) {
      console.warn(`Model graph in pane with index 0 doesn't exist`);
      return;
    }
    this.loadRemoteNodeDataPaths([path], modelGraph);
  }

  protected handleSelectNodeByOutputTensorNameFromPostMessage(
    tensorName: string,
  ) {
    const modelGraph = this.appService.getModelGraphFromSelectedPane();
    if (!modelGraph) {
      return;
    }

    let foundNode: OpNode | undefined = undefined;
    for (const node of modelGraph.nodes) {
      if (isOpNode(node)) {
        const outputMetadata = node.outputsMetadata || {};
        for (const outputId of Object.keys(outputMetadata)) {
          const curMetadata = outputMetadata[outputId];
          if (tensorName === curMetadata['tensor_name']) {
            foundNode = node;
            break;
          }
        }
        if (foundNode) {
          break;
        }
      }
    }
    if (foundNode) {
      this.selectNode(foundNode.id, modelGraph.id);
    }
  }

  protected handleSelectNodeByNodeIdFromPostMessage(nodeId: string) {
    const modelGraph = this.appService.getModelGraphFromSelectedPane();
    if (!modelGraph) {
      return;
    }

    const node = modelGraph.nodesById[nodeId];
    if (!node) {
      return;
    }

    this.selectNode(node.id, modelGraph.id);
  }

  private async initThreejs() {
    await this.threejsService.depsLoadedPromise;

    // Signal to parent frames that the visualizer is ready to receive
    // graph collections via postMessage.
    if (this.appService.shouldPostMessageToParent()) {
      window.parent.postMessage(
        {
          'cmd': 'model-explorer-ready',
        },
        '*',
      );
    }

    this.ready = true;
    this.changeDetectorRef.markForCheck();
  }

  private cleanUp() {
    this.el.nativeElement.removeEventListener(
      'mousedown',
      this.mouseDownHandler,
      true,
    );
    if (this.windowMessageListenerAttached) {
      window.removeEventListener('message', this.windowMessageHandler);
      this.windowMessageListenerAttached = false;
    }
  }
}
