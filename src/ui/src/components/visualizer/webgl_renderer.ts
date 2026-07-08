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

import {Overlay, OverlayConfig, OverlayRef} from '@angular/cdk/overlay';
import {ComponentPortal} from '@angular/cdk/portal';
import {CommonModule} from '@angular/common';
import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  computed,
  DestroyRef,
  effect,
  ElementRef,
  EventEmitter,
  inject,
  Input,
  NgZone,
  OnChanges,
  OnDestroy,
  OnInit,
  Output,
  signal,
  Signal,
  SimpleChanges,
  untracked,
  ViewChild,
  ViewContainerRef,
} from '@angular/core';
import {takeUntilDestroyed} from '@angular/core/rxjs-interop';
import {MatIconModule} from '@angular/material/icon';
import {MatMenuModule, MatMenuTrigger} from '@angular/material/menu';
import {MatSnackBar} from '@angular/material/snack-bar';
import {MatTooltip, MatTooltipModule} from '@angular/material/tooltip';
import {setAnchorHref} from 'safevalues/dom';
import * as three from 'three';

import {AppService} from './app_service';
import {
  GLOBAL_KEY,
  LAYOUT_MARGIN_X,
  NODE_ANIMATION_DURATION,
  WEBGL_ELEMENT_Y_FACTOR,
} from './common/consts';
import {Graph, GraphNode} from './common/input_graph';
import {
  GroupNode,
  ModelEdge,
  type ModelGraph,
  ModelNode,
  NodeType,
  OpNode,
} from './common/model_graph';
import {SyncNavigationData, SyncNavigationMode} from './common/sync_navigation';
import {
  FontWeight,
  NodeDataProviderResultProcessedData,
  NodeDataProviderRunData,
  NodeStyleId,
  NodeStylerRule,
  Point,
  PopupPanelData,
  ProcessedNodeStylerRule,
  Rect,
  RenderElement,
  RenderElementNode,
  RenderElementType,
  RendererInfo,
  SelectedNodeInfo,
  ShowOnEdgeItemData,
  ShowOnEdgeItemType,
  ShowOnNodeItemData,
  WebglColor,
} from './common/types';
import {
  genUid,
  getDeepestExpandedGroupNodeIds,
  getHighQualityPixelRatio,
  getNodeLabelHeight,
  getNodeLabelLineHeight,
  getNodeLabelYPadding,
  getNodeStyleValue,
  getShowOnEdgeInputOutputMetadataKeys,
  hasNonEmptyQueries,
  IS_MAC,
  isGroupNode,
  isOpNode,
  matchNodeForQueries,
  processNodeStylerRules,
  splitLabel,
  splitNamespace,
  wrapLabel,
} from './common/utils';
import {
  ExpandOrCollapseGroupNodeRequest,
  LocateNodeRequest,
  PreparePopupRequest,
  RelayoutGraphRequest,
  WorkerEvent,
  WorkerEventType,
} from './common/worker_events';
import {DiffStateService} from './diff_state_service';
import {DragArea} from './drag_area';
import {ME_HOST_ISOLATED} from './host_isolation';
import {genIoTreeData, IoTree} from './io_tree';
import {NodeDataProviderExtensionService} from './node_data_provider_extension_service';
import {NodeStylerService} from './node_styler_service';
import {PaneRendererRegistry} from './pane_renderer_registry';
import {SplitPaneService} from './split_pane_service';
import {SubgraphSelectionService} from './subgraph_selection_service';
import {SvgTextRendererService} from './svg_text_renderer_service';
import {SyncNavigationService} from './sync_navigation_service';
import {TensorDecorationService} from './tensor_decoration_service';
import {TensorPicker, TensorPickerRow} from './tensor_picker';
import {ThreejsService} from './threejs_service';
import {UiStateService} from './ui_state_service';
import {
  ColorVariable,
  VisualizerThemeService,
} from './visualizer_theme_service';
import {WebglEdges} from './webgl_edges';
import {WebglRendererAttrsTableService} from './webgl_renderer_attrs_table_service';
import {
  RenderedDiffMarkerInfo,
  WebglRendererDiffMarkersService,
} from './webgl_renderer_diff_markers_service';
import {WebglRendererEdgeOverlaysService} from './webgl_renderer_edge_overlays_service';
import {
  RenderedTensorBadgeEntry,
  WebglRendererEdgeTensorsService,
} from './webgl_renderer_edge_tensors_service';
import {WebglRendererEdgeTextsService} from './webgl_renderer_edge_texts_service';
import {
  DEFAULT_DELETE_NODES_BORDER_COLOR,
  DEFAULT_HIGHLIGHT_NODES_BORDER_COLOR,
  DEFAULT_HIGHLIGHT_NODES_BORDER_WIDTH,
  DEFAULT_NEW_NODES_BORDER_COLOR,
  HighlightInfo,
  WebglRendererHighlightNodesService,
} from './webgl_renderer_highlight_node_service';
import {WebglRendererIdenticalLayerService} from './webgl_renderer_identical_layer_service';
import {
  IO_PICKER_ID_SEP,
  WebglRendererIoHighlightService,
} from './webgl_renderer_io_highlight_service';
import {
  IoTracingData,
  WebglRendererIoTracingService,
} from './webgl_renderer_io_tracing_service';
import {WebglRendererNdpService} from './webgl_renderer_ndp_service';
import {WebglRendererSearchResultsService} from './webgl_renderer_search_results_service';
import {WebglRendererSnapshotService} from './webgl_renderer_snapshot_service';
import {WebglRendererSubgraphSelectionService} from './webgl_renderer_subgraph_selection_service';
import {WebglRendererThreejsService} from './webgl_renderer_threejs_service';
import {
  RoundedRectangleData,
  WebglRoundedRectangles,
} from './webgl_rounded_rectangles';
import {LabelData, WebglTexts} from './webgl_texts';
import {WorkerService} from './worker_service';

const NODE_BORDER_WIDTH = 1.2;
const SELECTED_NODE_BORDER_WIDTH = 2;
const IO_HIGHLIGHT_BORDER_WIDTH = 1.5;
const ZOOM_FIT_ON_NODE_DURATION = 400;
const EDGE_WIDTH = 1.0;
const SUBGRAPH_INDICATOR_SIZE = 14;
const MAX_PNG_SIZE = 5000;
const MAX_SHAKE_DISTANCE = 6;

// The following offsets define the rendering order of the elements on top of
// the node body. They should be between 0 and WEBGL_ELEMENT_Y_FACTOR.
const ARTIFICIAL_GROUP_NODE_BORDER_Y_OFFSET = -WEBGL_ELEMENT_Y_FACTOR * 0.5;
const NODE_LABEL_Y_OFFSET = WEBGL_ELEMENT_Y_FACTOR * 0.4;
const GROUP_NODE_ICON_BG_OFFSET = WEBGL_ELEMENT_Y_FACTOR * 0.3;
const SUBGRAPH_INDICATOR_LABEL_Y_OFFSET = WEBGL_ELEMENT_Y_FACTOR * 0.4;

const NODE_ID_WITHOUT_ZOOMFIT = '______';

const THREE = three;

interface TriggerData {
  top: number;
  left: number;
  width: number;
  height: number;
  tooltip?: string;
}

/** Options for rendering the graph. */
interface RenderGraphOptions {
  skipReRenderEdges?: boolean;
  skipReRenderEdgeTexts?: boolean;
  forceDisableSvgTextRenderer?: boolean;
}

/** A graph renderer that uses threejs/webgl for high-performance rendering */
@Component({
  standalone: true,
  selector: 'webgl-renderer',
  imports: [
    CommonModule,
    DragArea,
    MatIconModule,
    MatMenuModule,
    MatTooltipModule,
    TensorPicker,
  ],
  providers: [
    SvgTextRendererService,
    WebglRendererAttrsTableService,
    WebglRendererEdgeTextsService,
    WebglRendererEdgeOverlaysService,
    WebglRendererEdgeTensorsService,
    WebglRendererIdenticalLayerService,
    WebglRendererIoHighlightService,
    WebglRendererIoTracingService,
    WebglRendererNdpService,
    WebglRendererSearchResultsService,
    WebglRendererSnapshotService,
    WebglRendererSubgraphSelectionService,
    WebglRendererThreejsService,
  ],
  templateUrl: './webgl_renderer.ng.html',
  styleUrls: ['./webgl_renderer.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class WebglRenderer implements OnInit, OnChanges, OnDestroy {
  /**
   * This is the model graph that has been processed from an input graph. The
   * renderer will update this graph in various situations (e.g. when user
   * expands a group node). We use the `curModelGraph` field below to store
   * the latest model graph after each update.
   */
  @Input({required: true}) modelGraph!: ModelGraph;
  @Input({required: true}) rendererId!: string;
  @Input({required: true}) paneId!: string;
  /** The id of the root node to render from. Undefined means all nodes. */
  @Input() rootNodeId?: string;
  /** Whether the renderer is in a popup. */
  @Input() inPopup = false;
  /** Whether to use the model graph to run benchmark or not. */
  @Input() benchmark = false;

  /** Triggered when the "open in popup" button is clickded. */
  @Output() readonly openInPopupClicked = new EventEmitter<PopupPanelData>();

  @ViewChild('container', {static: true}) container!: ElementRef<HTMLElement>;
  @ViewChild('canvas', {static: true}) canvas!: ElementRef<HTMLCanvasElement>;
  @ViewChild('snapshotCanvas', {static: true})
  snapshotCanvas!: ElementRef<HTMLCanvasElement>;
  @ViewChild('pngDownloaderCanvas', {static: true})
  pngDownloaderCanvas!: ElementRef<HTMLCanvasElement>;
  @ViewChild('hoverToolbar', {static: true})
  hoverToolbar!: ElementRef<HTMLCanvasElement>;
  @ViewChild('ioPicker', {static: true})
  ioPicker!: ElementRef<HTMLElement>;
  @ViewChild('subgraphMenuTrigger', {static: true})
  subgraphMenuTrigger!: MatMenuTrigger;
  @ViewChild('groupNodeIconMatTooltip', {static: false})
  groupNodeIconMatTooltip!: MatTooltip;
  @ViewChild('ioPickerMatTooltip', {static: false})
  ioPickerMatTooltip!: MatTooltip;
  @ViewChild('tensorBadgeMatTooltip', {static: false})
  tensorBadgeMatTooltip?: MatTooltip;
  @ViewChild('diffMarkerMatTooltip', {static: false})
  diffMarkerMatTooltip?: MatTooltip;
  @ViewChild('moreActionsMenuTrigger', {static: true})
  moreActionsMenuTrigger!: MatMenuTrigger;
  @ViewChild('rangeZoomDragArea', {static: true})
  rangeZoomDragArea!: DragArea;
  @ViewChild('dragToSelectDragArea', {static: true})
  dragToSelectDragArea!: DragArea;
  @ViewChild('svgZoomTarget', {static: true})
  svgZoomTarget!: ElementRef<SVGAElement>;

  readonly appService: AppService = inject(AppService);
  readonly threejsService: ThreejsService = inject(ThreejsService);
  readonly visualizerThemeService = inject(VisualizerThemeService);
  private readonly hostIsolated = inject(ME_HOST_ISOLATED);
  private readonly paneRendererRegistry = inject(PaneRendererRegistry);
  readonly diffStateService = inject(DiffStateService, {
    optional: true,
  });
  private readonly tensorDecorationService = inject(TensorDecorationService, {
    optional: true,
  });
  readonly webglRendererEdgeTensorsService = inject(
    WebglRendererEdgeTensorsService,
  );
  tensorPickerOpen = false;
  tensorPickerLeft = 0;
  tensorPickerTop = 0;
  tensorPickerHeading = '';
  tensorPickerRows: readonly TensorPickerRow[] = [];
  private tensorPickerBundleSize = 0;
  private lastAppliedTheme?: string;
  private lastAppliedThemeRevision?: number;
  private readonly mouseMoveListener = (e: MouseEvent) => {
    this.handleMouseMove(e);
  };

  readonly GROUP_NODE_BG_COLORS: ColorVariable[] = [
    ColorVariable.GROUP_NODE_BG_COLOR1,
    ColorVariable.GROUP_NODE_BG_COLOR2,
    ColorVariable.GROUP_NODE_BG_COLOR3,
    ColorVariable.GROUP_NODE_BG_COLOR4,
    ColorVariable.GROUP_NODE_BG_COLOR5,
    ColorVariable.GROUP_NODE_BG_COLOR6,
  ];

  graphId = '';
  curModelGraph!: ModelGraph;
  tracing = false;
  showBusySpinner = false;
  selectedNodeId = '';
  flashing = false;
  hoveredNodeIdWhenClickingMoreActions = '';

  // Ranges along x and z axis for the current model graph.
  currentMinX = 0;
  currentMaxX = 0;
  currentMinZ = 0;
  currentMaxZ = 0;

  groupNodeIcon: TriggerData = {
    top: -1000,
    left: -1000,
    width: 0,
    height: 0,
  };

  ioPickerTop = -1000;
  ioPickerLeft = -1000;
  ioPickerWidth = 0;
  ioPickerHeight = 0;
  ioPickerTooltip = '';

  tensorBadgeTop = -1000;
  tensorBadgeLeft = -1000;
  tensorBadgeWidth = 0;
  tensorBadgeHeight = 0;
  tensorBadgeTooltip = '';
  tensorBadgeTooltipPosition: 'above' | 'below' = 'above';

  diffMarkerTop = -1000;
  diffMarkerLeft = -1000;
  diffMarkerWidth = 0;
  diffMarkerHeight = 0;
  diffMarkerTooltip = '';

  private graphAnimationSeq = 0;
  private activeGraphAnimationId = 0;

  subgraphIndicatorTop = -1000;
  subgraphIndicatorLeft = -1000;
  subgraphIndicatorWidth = 0;
  subgraphIndicatorHeight = 0;
  curSubgraphIdsForMenu: string[] = [];

  curShowOnNodeItemTypes: Record<string, ShowOnNodeItemData> = {};
  curShowOnEdgeItem?: ShowOnEdgeItemData;
  nodesToRender: Array<{node: ModelNode; index: number}> = [];
  nodesToRenderMap: Record<string, {node: ModelNode; index: number}> = {};
  edgesToRender: Array<{edge: ModelEdge; index: number}> = [];
  curNodeDataProviderRuns: Record<string, NodeDataProviderRunData> = {};
  curHiddenInputOpNodeIds: Record<string, boolean> = {};
  curHiddenOutputIds: Record<string, boolean> = {};

  elementsToRender: RenderElement[] = [];

  private updateNodesStylesSavedSelectedNodeId = '';
  private updateNodesStylesSavedIoTracingData?: IoTracingData;
  private curSelectedRenderer?: RendererInfo;
  private portal: ComponentPortal<IoTree> | null = null;
  private showBusySpinnerTimeoutRef = -1;
  private nextBusyRequestSeq = 0;
  private readonly pendingBusyRequestIds = new Set<string>();
  private prevNodeDataProviderData:
    | Record<string, NodeDataProviderResultProcessedData>
    | undefined = undefined;
  private prevNodeDataProviderRun: NodeDataProviderRunData | undefined =
    undefined;
  private readonly nodeBodies = new WebglRoundedRectangles(
    6,
    this.visualizerThemeService,
  );
  private readonly groupNodeIcons = new WebglTexts(this.threejsService);
  private readonly groupNodeIconBgs = new WebglRoundedRectangles(
    99,
    this.visualizerThemeService,
  );
  private readonly artificialGroupBorders = new WebglRoundedRectangles(
    6,
    this.visualizerThemeService,
  );
  private readonly subgraphIndicatorBgs = new WebglRoundedRectangles(
    3,
    this.visualizerThemeService,
  );
  private readonly subgraphIndicatorIcons = new WebglTexts(this.threejsService);
  readonly edges = new WebglEdges(EDGE_WIDTH);
  readonly texts = new WebglTexts(this.threejsService);
  private readonly mousePos = new THREE.Vector2();
  private readonly syncNavigationRelatedNodesHighlights!: WebglRendererHighlightNodesService;
  private readonly syncNavigationDiffHighlights!: WebglRendererHighlightNodesService;
  readonly webglRendererDiffMarkersService!: WebglRendererDiffMarkersService;
  private readonly coSelectedSyncNodeIds = new Set<string>();
  private readonly activeSyncedDiffNodeIds = new Set<string>();
  private draggingArea = false;
  hoveredNodeId = '';
  private hoveredGroupNodeIconId = '';
  private nodeIdForHoveredGroupNodeIcon = '';
  private hoveredIoPickerId = '';
  private hoveredSubgraphIndicatorId = '';
  private savedUpdateNodeBgWhenFarProgress = -1;
  private curNodeStylerRules: NodeStylerRule[] = [];
  private curProcessedNodeStylerRules: ProcessedNodeStylerRule[] = [];
  private renderedEdgeIdsToHide: string[] = [];
  private relayoutDoneFn?: () => void;
  private readonly paneIdInternal = signal<string>('');
  private readonly paneIndex = computed(() =>
    this.appService.getPaneIndexById(this.paneIdInternal()),
  );
  private readonly paneGraphTitlesKey: Signal<string> = computed(() => {
    const panes = this.appService.panes();
    return panes
      .map((pane, index) => `${index}:${pane.modelGraph?.id ?? ''}`)
      .join(',');
  });
  private readonly paneCount = computed(() => this.appService.panes().length);
  private savedSyncNavigationMode: SyncNavigationMode | undefined = undefined;
  private savedSyncNavigationData: SyncNavigationData | undefined = undefined;
  private savedShowDiffHighlightsInMatchNodeIdMode: boolean | undefined =
    undefined;

  private readonly selectedNodeInfo = computed(() => {
    const pane = this.appService.getPaneById(this.paneId);
    if (!pane) {
      return;
    }
    return pane.selectedNodeInfo;
  });

  private readonly messageEventListener = (
    event: MessageEvent<WorkerEvent>,
  ) => {
    const workerEvent = event.data;
    switch (workerEvent.eventType) {
      case WorkerEventType.EXPAND_OR_COLLAPSE_GROUP_NODE_RESP:
        this.completeBusyRequest(workerEvent.busyRequestId);
        if (
          this.shouldHandleWorkerModelGraphResponse(
            workerEvent.rendererId,
            workerEvent.modelGraph,
            'EXPAND_OR_COLLAPSE_GROUP_NODE_RESP',
          )
        ) {
          this.handleExpandOrCollapseGroupNodeDone(
            workerEvent.modelGraph,
            workerEvent.rendererId,
            workerEvent.groupNodeId,
            workerEvent.expanded,
            workerEvent.deepestExpandedGroupNodeIds,
          );
        }
        break;
      case WorkerEventType.RELAYOUT_GRAPH_RESP:
        this.completeBusyRequest(workerEvent.busyRequestId);
        if (
          this.shouldHandleWorkerModelGraphResponse(
            workerEvent.rendererId,
            workerEvent.modelGraph,
            'RELAYOUT_GRAPH_RESP',
          )
        ) {
          this.handleReLayoutGraphDone(
            workerEvent.rendererId,
            workerEvent.modelGraph,
            workerEvent.selectedNodeId,
            workerEvent.forRestoringUiState,
            workerEvent.rectToZoomFit,
            workerEvent.forRestoringSnapshotAfterTogglingFlattenLayers,
            workerEvent.targetDeepestGroupNodeIdsToExpand,
            workerEvent.triggerNavigationSync,
          );
        }
        break;
      case WorkerEventType.LOCATE_NODE_RESP:
        this.completeBusyRequest(workerEvent.busyRequestId);
        if (
          this.shouldHandleWorkerModelGraphResponse(
            workerEvent.rendererId,
            workerEvent.modelGraph,
            'LOCATE_NODE_RESP',
          )
        ) {
          this.handleLocateNodeDone(
            workerEvent.rendererId,
            workerEvent.modelGraph,
            workerEvent.nodeId,
            workerEvent.deepestExpandedGroupNodeIds,
            workerEvent.noNodeShake === true,
            workerEvent.select === true,
          );
        }
        break;
      case WorkerEventType.PREPARE_POPUP_RESP:
        if (this.paneId === workerEvent.paneId) {
          this.openInPopupClicked.emit({
            id: workerEvent.rendererId,
            groupNode: workerEvent.modelGraph.nodesById[
              workerEvent.groupNodeId
            ] as GroupNode,
            initialPosition: workerEvent.initialPosition,
            curModelGraph: workerEvent.modelGraph,
          });
        }
        break;
      default:
        break;
    }
  };

  private firstThemeUpdate = true;

  constructor(
    readonly changeDetectorRef: ChangeDetectorRef,
    private readonly destroyRef: DestroyRef,
    private readonly ngZone: NgZone,
    private readonly nodeDataProviderExtensionService: NodeDataProviderExtensionService,
    private readonly nodeStylerService: NodeStylerService,
    private readonly overlay: Overlay,
    private readonly snackBar: MatSnackBar,
    private readonly splitPaneService: SplitPaneService,
    private readonly subgraphSelectionService: SubgraphSelectionService,
    readonly svgTextRendererService: SvgTextRendererService,
    readonly syncNavigationService: SyncNavigationService,
    private readonly uiStateService: UiStateService,
    private readonly viewContainerRef: ViewContainerRef,
    readonly webglRendererAttrsTableService: WebglRendererAttrsTableService,
    readonly webglRendererEdgeTextsService: WebglRendererEdgeTextsService,
    private readonly webglRendererEdgeOverlaysService: WebglRendererEdgeOverlaysService,
    private readonly webglRendererIdenticalLayerService: WebglRendererIdenticalLayerService,
    readonly webglRendererIoHighlightService: WebglRendererIoHighlightService,
    private readonly webglRendererIoTracingService: WebglRendererIoTracingService,
    private readonly webglRendererNdpService: WebglRendererNdpService,
    private readonly webglRendererSearchResultsService: WebglRendererSearchResultsService,
    private readonly webglRendererSnapshotService: WebglRendererSnapshotService,
    readonly webglRendererSubgraphSelectionService: WebglRendererSubgraphSelectionService,
    readonly webglRendererThreejsService: WebglRendererThreejsService,
    private readonly workerService: WorkerService,
  ) {
    this.svgTextRendererService.init(this);
    this.webglRendererAttrsTableService.init(this);
    this.webglRendererEdgeTextsService.init(this);
    this.webglRendererEdgeOverlaysService.init(this);
    this.webglRendererEdgeTensorsService.init(this);
    this.webglRendererIdenticalLayerService.init(this);
    this.webglRendererIoHighlightService.init(this);
    this.webglRendererIoTracingService.init(this);
    this.webglRendererNdpService.init(this);
    this.webglRendererSearchResultsService.init(this);
    this.webglRendererSnapshotService.init(this);
    this.webglRendererSubgraphSelectionService.init(this);
    this.webglRendererThreejsService.init(this, this.appService.config());
    this.syncNavigationRelatedNodesHighlights =
      new WebglRendererHighlightNodesService(
        this,
        -WEBGL_ELEMENT_Y_FACTOR * 0.3,
      );
    this.syncNavigationDiffHighlights = new WebglRendererHighlightNodesService(
      this,
      -WEBGL_ELEMENT_Y_FACTOR * 0.35,
    );
    this.webglRendererDiffMarkersService = new WebglRendererDiffMarkersService(
      this,
    );

    this.workerService.worker.addEventListener(
      'message',
      this.messageEventListener,
    );

    effect(() => {
      this.curSelectedRenderer = this.appService.curSelectedRenderer();
    });

    // Handle zoom to fit shortcut (space key)
    this.appService.spaceKeyToZoomFitClicked
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((unused) => {
        if (this.rendererId === this.curSelectedRenderer?.id) {
          this.webglRendererThreejsService.zoomFitGraph();
        }
      });

    // Handle changes for node to locate.
    effect(() => {
      const nodeInfoToLocate = this.appService.curToLocateNodeInfo();
      if (nodeInfoToLocate?.rendererId !== this.rendererId) {
        return;
      }

      if (nodeInfoToLocate) {
        this.sendLocateNodeRequest(
          nodeInfoToLocate.nodeId,
          nodeInfoToLocate.rendererId,
          nodeInfoToLocate.noNodeShake,
          nodeInfoToLocate.select,
        );
      }
      this.appService.curToLocateNodeInfo.set(undefined);
    });

    // Handle changes for node to reveal
    effect(() => {
      const pane = this.appService.getPaneById(this.paneId);
      if (!pane || !pane.modelGraph) {
        return;
      }

      const nodeIdToReveal = pane.nodeIdToReveal;
      if (!nodeIdToReveal) {
        return;
      }
      const success = this.revealNode(nodeIdToReveal);
      if (success) {
        this.appService.setNodeToReveal(this.paneId, undefined);
      }
    });

    effect(() => {
      const runs = this.nodeDataProviderExtensionService.getRunsForModelGraph(
        this.curModelGraph,
      );
      this.curNodeDataProviderRuns = {};
      for (const run of runs) {
        this.curNodeDataProviderRuns[run.runId] = run;
      }
    });

    effect(() => {
      const results = this.webglRendererNdpService.curNodeDataProviderResults();
      const run = this.webglRendererNdpService.curNodeDataProviderRun();
      if (results !== this.prevNodeDataProviderData) {
        this.handleCurNodeDataProviderResultsChanged(
          this.prevNodeDataProviderRun,
          run,
        );
        this.prevNodeDataProviderData = results;
        this.prevNodeDataProviderRun = run;
      }
    });

    // Handle changes on show on node items.
    effect(() => {
      const pane = this.appService.getPaneById(this.paneId);
      if (!pane) {
        return;
      }
      const showOnNodeItemTypes = this.appService.getShowOnNodeItemTypes(
        this.paneId,
        this.rendererId,
      );
      if (
        JSON.stringify(showOnNodeItemTypes) ===
        JSON.stringify(this.curShowOnNodeItemTypes)
      ) {
        return;
      }
      this.curShowOnNodeItemTypes = showOnNodeItemTypes;

      // Relayout.
      this.sendRelayoutGraphRequest(this.selectedNodeId);
    });

    // Handle clicking on the expand/collpase all graph layers button.
    this.appService.expandOrCollapseAllGraphLayersClicked
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((info) => {
        if (info.rendererId !== this.rendererId) {
          return;
        }
        this.sendExpandOrCollapseGroupNodeRequest(
          undefined,
          true,
          info.expandOrCollapse,
        );
      });

    // Handle selected node changes.
    effect(() => {
      const info = this.selectedNodeInfo();
      if (info?.rendererId !== this.rendererId) {
        return;
      }

      const selectedNodeId = info?.nodeId || '';
      const selectedNodeChanged = this.selectedNodeId !== selectedNodeId;
      this.selectedNodeId = selectedNodeId;

      let clearedActiveSyncMarkers = false;
      if (selectedNodeChanged) {
        if (
          this.coSelectedSyncNodeIds.size > 0 &&
          !this.coSelectedSyncNodeIds.has(this.selectedNodeId)
        ) {
          this.coSelectedSyncNodeIds.clear();
        }
        if (
          this.activeSyncedDiffNodeIds.size > 0 &&
          !this.activeSyncedDiffNodeIds.has(this.selectedNodeId)
        ) {
          this.activeSyncedDiffNodeIds.clear();
          clearedActiveSyncMarkers = true;
        }
      }

      if (this.tracing) {
        if (this.selectedNodeId) {
          this.webglRendererIoTracingService.genTracingData();
        } else {
          this.webglRendererIoTracingService.clearTracingData();
        }
      }

      // This has to be placed before updateNodesStyles because it calculates
      // data needed to update nodes styles correctly.
      this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
      this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
      this.webglRendererEdgeOverlaysService.updateOverlaysData();
      this.updateNodesStyles();
      if (clearedActiveSyncMarkers) {
        this.renderDiffHighlights();
      }
      this.webglRendererEdgeTensorsService.renderEdgeTensors(
        new Set(this.renderedEdgeIdsToHide),
        /* restyleOnly= */ true,
      );
      this.webglRendererThreejsService.render();

      // Trigger a navigation sync request (if enabled).
      if (selectedNodeChanged && info.triggerNavigationSync) {
        this.syncNavigationService.updateNavigationSource({
          paneIndex: this.appService.getPaneIndexById(this.paneId) || 0,
          nodeId: this.selectedNodeId,
        });
      }

      // Automatically reveal all nodes in the edge overlays (if existed).
      if (this.webglRendererEdgeOverlaysService.curOverlays.length > 0) {
        const deepestExpandedGroupNodeIds =
          this.webglRendererEdgeOverlaysService.getDeepestExpandedGroupNodeIds();
        if (deepestExpandedGroupNodeIds.length > 0) {
          this.sendRelayoutGraphRequest(
            this.selectedNodeId,
            deepestExpandedGroupNodeIds,
          );
        } else {
          this.webglRendererEdgeOverlaysService.updateOverlaysEdges();
          this.webglRendererThreejsService.render();
        }
      } else {
        this.webglRendererEdgeOverlaysService.clearOverlaysEdges();
        this.webglRendererThreejsService.render();
      }
    });

    // Handle selected edge overlays changes.
    effect(() => {
      this.webglRendererEdgeOverlaysService.edgeOverlaysService.selectedOverlayIds();
      this.webglRendererEdgeOverlaysService.updateOverlaysData();

      // Automatically reveal all nodes in the edge overlays (if existed).
      if (this.selectedNodeId !== '') {
        if (this.webglRendererEdgeOverlaysService.curOverlays.length > 0) {
          const deepestExpandedGroupNodeIds =
            this.webglRendererEdgeOverlaysService.getDeepestExpandedGroupNodeIds();
          if (deepestExpandedGroupNodeIds.length > 0) {
            this.sendRelayoutGraphRequest(
              this.selectedNodeId,
              deepestExpandedGroupNodeIds,
            );
          } else {
            this.webglRendererEdgeOverlaysService.updateOverlaysEdges();
            this.webglRendererThreejsService.render();
          }
        } else {
          this.webglRendererEdgeOverlaysService.clearOverlaysEdges();
          this.webglRendererThreejsService.render();
        }
      }
    });

    // Handle "download as png".
    this.appService.downloadAsPngClicked
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((data) => {
        if (data.rendererId !== this.rendererId) {
          return;
        }
        this.handleDownloadAsPng(data.fullGraph, data.transparentBackground);
      });

    // Handle node styler changes.
    effect(() => {
      const curNodeStylerRules = this.nodeStylerService
        .rules()
        .filter(
          (rule) =>
            hasNonEmptyQueries(rule.queries) &&
            Object.keys(rule.styles).length > 0,
        );
      const strCurNodeStylerRules = JSON.stringify(curNodeStylerRules);
      if (JSON.stringify(this.curNodeStylerRules) !== strCurNodeStylerRules) {
        this.curNodeStylerRules = JSON.parse(
          strCurNodeStylerRules,
        ) as NodeStylerRule[];
        this.curProcessedNodeStylerRules = processNodeStylerRules(
          this.curNodeStylerRules,
        );
        this.renderGraph({
          skipReRenderEdges: true,
          skipReRenderEdgeTexts: true,
        });
        this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
        this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
        this.updateNodesStyles();
        this.renderDiffHighlights();
        this.webglRendererEdgeTensorsService.renderEdgeTensors(
          new Set(this.renderedEdgeIdsToHide),
        );
        this.webglRendererThreejsService.render();
      }
    });

    // Handle changes on show on edge items.
    effect(() => {
      const pane = this.appService.getPaneById(this.paneId);
      if (!pane) {
        return;
      }
      const showOnEdgeItem = this.appService.getShowOnEdgeItem(
        this.paneId,
        this.rendererId,
      );
      if (
        JSON.stringify(showOnEdgeItem) ===
        JSON.stringify(this.curShowOnEdgeItem)
      ) {
        return;
      }
      const wasEdgeTensorMode = this.isEdgeTensorMode();
      this.curShowOnEdgeItem = showOnEdgeItem;
      const nowEdgeTensorMode = this.isEdgeTensorMode();
      if (!nowEdgeTensorMode) {
        this.closeTensorPicker();
      }
      if (wasEdgeTensorMode !== nowEdgeTensorMode) {
        this.webglRendererEdgeTensorsService.invalidatePlacementCache();
        if (this.curModelGraph) {
          this.sendRelayoutGraphRequest(this.selectedNodeId);
          return;
        }
      }
      this.renderGraph();
      this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
      this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
      this.updateNodesStyles();
      this.renderDiffHighlights();
      this.webglRendererEdgeTensorsService.renderEdgeTensors(
        new Set(this.renderedEdgeIdsToHide),
        /* restyleOnly= */ true,
      );
      this.webglRendererThreejsService.render();
    });

    // Re-render edge tensor badges when decorations or selected tensor change.
    effect(() => {
      if (!this.tensorDecorationService) {
        return;
      }
      const paneIndex = this.appService.getPaneIndexById(this.paneId);
      this.tensorDecorationService.getDecorationsForPane(
        this.paneId,
        paneIndex,
        this.curModelGraph?.id,
      );
      this.tensorDecorationService.getSyncedHighlightTensors(this.paneId);
      this.tensorDecorationService.getSelectedTensor(this.paneId);
      this.syncNavigationService.mode();
      this.syncNavigationService.mappingRevision();

      untracked(() => {
        if (
          !this.curModelGraph ||
          !this.webglRendererThreejsService.camera ||
          !this.isEdgeTensorMode()
        ) {
          return;
        }
        this.webglRendererEdgeTensorsService.renderEdgeTensors(
          new Set(this.renderedEdgeIdsToHide),
          /* restyleOnly= */ true,
        );
        this.webglRendererThreejsService.render();
      });
    });

    this.tensorDecorationService?.selectionDismissed$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((detail) => {
        if (
          detail.paneIndex === this.appService.getPaneIndexById(this.paneId)
        ) {
          this.closeTensorPicker();
        }
      });

    // Handle input/output highlight visibility changes.
    effect(() => {
      // Only update if the hidden input or output IDs have changed.
      const newHiddenInputOpNodeIds =
        this.splitPaneService.hiddenInputOpNodeIds();
      const newHiddenOutputIds = this.splitPaneService.hiddenOutputIds();
      if (
        JSON.stringify(this.curHiddenInputOpNodeIds) !==
          JSON.stringify(newHiddenInputOpNodeIds) ||
        JSON.stringify(this.curHiddenOutputIds) !==
          JSON.stringify(newHiddenOutputIds)
      ) {
        this.curHiddenInputOpNodeIds = {...newHiddenInputOpNodeIds};
        this.curHiddenOutputIds = {...newHiddenOutputIds};
        this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
        this.updateNodesStyles();
        this.webglRendererEdgeTensorsService.renderEdgeTensors(
          new Set(this.renderedEdgeIdsToHide),
          /* restyleOnly= */ true,
        );
        this.webglRendererThreejsService.render();
      }
    });

    // Handle navigation sync source changes.
    this.syncNavigationService.navigationSourceChanged$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((data) => {
        this.syncNavigationRelatedNodesHighlights.clearNodeHighlights();
        const hadCoSelected = this.coSelectedSyncNodeIds.size > 0;
        const hadActiveMarkers = this.activeSyncedDiffNodeIds.size > 0;
        this.coSelectedSyncNodeIds.clear();
        this.activeSyncedDiffNodeIds.clear();

        if (!data) {
          this.flushClearedCoSelectedSyncState(hadCoSelected, hadActiveMarkers);
          return;
        }

        // Handle the case when the current pane is not the source pane, i.e.
        // when a node is selected in the other pane.
        const myPaneIndex = this.appService.getPaneIndexById(this.paneId);
        if (data.paneIndex !== myPaneIndex) {
          // Clicking on the empty space. Hide the no mapped node message.
          if (data.nodeId === '') {
            this.syncNavigationService.setShowNoMappedNodeMessage(false);
            this.flushClearedCoSelectedSyncState(
              hadCoSelected,
              hadActiveMarkers,
            );
          }
          // Clicking on a node.
          else {
            const mappedNodeIds = this.syncNavigationService
              .getMappedNodeIds(data.paneIndex, data.nodeId, myPaneIndex)
              .filter((nodeId) => this.curModelGraph.nodesById[nodeId] != null);
            // Mapped to a single node.
            if (mappedNodeIds.length < 2) {
              const mappedNodeId = mappedNodeIds[0] ?? '';
              const mappedNode = this.curModelGraph.nodesById[mappedNodeId];
              const hideInLayout =
                isOpNode(mappedNode) && mappedNode.hideInLayout;
              const isActiveCounterpart =
                mappedNode != null &&
                !hideInLayout &&
                this.isV2DefaultCoSelectedSync() &&
                this.isTargetNodeInMultiNodeSync(
                  data.paneIndex,
                  data.nodeId,
                  myPaneIndex,
                  mappedNodeId,
                );
              if (isActiveCounterpart) {
                this.activeSyncedDiffNodeIds.add(mappedNodeId);
              }
              if (
                mappedNode &&
                mappedNode.id !== this.selectedNodeId &&
                !hideInLayout
              ) {
                this.revealNode(mappedNodeId, false);
                this.syncNavigationService.reportPaneSyncOutcome(true);
              } else if (!mappedNode || hideInLayout) {
                this.syncNavigationService.reportPaneSyncOutcome(false);
              } else {
                this.syncNavigationService.reportPaneSyncOutcome(true);
              }
              this.flushClearedCoSelectedSyncState(
                hadCoSelected,
                hadActiveMarkers || isActiveCounterpart,
              );
            }
            // Mapped to a list of nodes.
            else {
              this.revealAndHighlightNodes(
                mappedNodeIds,
                mappedNodeIds.length > 0 ? mappedNodeIds[0] : '',
                true,
              );
            }
          }
        }
        // This is the case when the current pane is the source pane, i.e. a
        // node is selected in the current pane that triggers a sync navigation
        // event.
        else {
          const nodeId = data.nodeId;
          const relatedNodeIds =
            nodeId === ''
              ? []
              : this.syncNavigationService
                  .getRelatedNodeIdsFromTheSameSide(data.paneIndex, nodeId)
                  .filter((id) => this.curModelGraph.nodesById[id] != null);
          if (relatedNodeIds.length > 1) {
            this.revealAndHighlightNodes(relatedNodeIds, nodeId, false);
          } else {
            const isActiveSource =
              nodeId !== '' &&
              this.isV2DefaultCoSelectedSync() &&
              this.isSourceNodeInMultiNodeSync(myPaneIndex, nodeId);
            if (isActiveSource) {
              this.activeSyncedDiffNodeIds.add(nodeId);
            }
            this.flushClearedCoSelectedSyncState(
              hadCoSelected,
              hadActiveMarkers || isActiveSource,
            );
          }
        }
      });

    // Handle cross-pane tensor selection sync (Mapping v2 Resolution Step 4).
    this.syncNavigationService.tensorNavigationSourceChanged$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((data) => {
        if (!data || !this.curModelGraph) {
          return;
        }
        const myPaneIndex = this.appService.getPaneIndexById(this.paneId);
        if (myPaneIndex < 0) {
          return;
        }
        // Every tensor transition drops the node co-selection (tonal fills,
        // active markers, or legacy rings) that a previous multi-producer
        // tensor sync revealed; only the multi-producer path re-creates it.
        this.syncNavigationRelatedNodesHighlights.clearNodeHighlights();
        const hadCoSelected = this.coSelectedSyncNodeIds.size > 0;
        const hadActiveMarkers = this.activeSyncedDiffNodeIds.size > 0;
        this.coSelectedSyncNodeIds.clear();
        this.activeSyncedDiffNodeIds.clear();
        if (data.paneIndex === myPaneIndex) {
          this.tensorDecorationService?.setSyncedHighlightTensors(
            this.paneId,
            [],
          );
          this.flushClearedCoSelectedSyncState(hadCoSelected, hadActiveMarkers);
          return;
        }
        if (!data.tensor) {
          this.tensorDecorationService?.setSyncedHighlightTensors(
            this.paneId,
            [],
          );
          this.tensorDecorationService?.setSelectedTensor(null, myPaneIndex);
          this.syncNavigationService.setShowNoMappedNodeMessage(false);
          this.flushClearedCoSelectedSyncState(hadCoSelected, hadActiveMarkers);
          return;
        }

        const endpoints = this.syncNavigationService
          .getMappedTensorEndpoints(data.paneIndex, data.tensor, myPaneIndex)
          .filter((ep) => {
            const node = this.curModelGraph.nodesById[ep.nodeId];
            return node != null && !(isOpNode(node) && node.hideInLayout);
          });
        if (endpoints.length === 0) {
          this.tensorDecorationService?.setSyncedHighlightTensors(
            this.paneId,
            [],
          );
          this.tensorDecorationService?.setSelectedTensor(null, myPaneIndex);
          this.syncNavigationService.reportPaneSyncOutcome(false);
          this.flushClearedCoSelectedSyncState(hadCoSelected, hadActiveMarkers);
          return;
        }

        const tensorEndpoints = endpoints.filter(
          (ep) => ep.outputId != null && ep.outputId !== '',
        );
        const producerNodeIds = [...new Set(endpoints.map((ep) => ep.nodeId))];

        if (tensorEndpoints.length > 0) {
          const mappedRefs = tensorEndpoints.map((ep) => ({
            graphId: this.curModelGraph.id,
            nodeId: ep.nodeId,
            outputId: ep.outputId!,
          }));
          this.tensorDecorationService?.setSyncedHighlightTensors(
            this.paneId,
            mappedRefs,
          );
          this.tensorDecorationService?.setSelectedTensor(
            mappedRefs[0],
            myPaneIndex,
          );
        } else {
          this.tensorDecorationService?.setSyncedHighlightTensors(
            this.paneId,
            [],
          );
          this.tensorDecorationService?.setSelectedTensor(null, myPaneIndex);
        }

        this.syncNavigationService.reportPaneSyncOutcome(true);
        if (producerNodeIds.length <= 1) {
          this.flushClearedCoSelectedSyncState(hadCoSelected, hadActiveMarkers);
        }
        if (producerNodeIds.length === 1) {
          if (producerNodeIds[0] !== this.selectedNodeId) {
            this.revealNode(producerNodeIds[0], false);
          }
        } else if (producerNodeIds.length > 1) {
          this.revealAndHighlightNodes(
            producerNodeIds,
            producerNodeIds[0],
            true,
          );
        }
      });

    effect(() => {
      // Track the changes for the current sync navigation mode and data, and
      // render the diff highlights if there is any change.
      const curMode = this.syncNavigationService.mode();
      const curData =
        this.syncNavigationService.savedProcessedSyncNavigationData()[curMode];
      const curShowDiffHighlightsInMatchNodeIdMode =
        this.syncNavigationService.getShowDiffHighlightsInMatchNodeIdMode();
      if (
        curMode === this.savedSyncNavigationMode &&
        curData === this.savedSyncNavigationData &&
        curShowDiffHighlightsInMatchNodeIdMode ===
          this.savedShowDiffHighlightsInMatchNodeIdMode
      ) {
        return;
      }

      this.savedSyncNavigationMode = curMode;
      this.savedSyncNavigationData = curData;
      this.savedShowDiffHighlightsInMatchNodeIdMode =
        curShowDiffHighlightsInMatchNodeIdMode;

      const useV2CoSelected = this.isV2DefaultCoSelectedSync();
      // Co-selected siblings and active markers were resolved against the
      // previous mode/data, so drop them on every change (v2 → v2 included).
      const hadCoSelected = this.coSelectedSyncNodeIds.size > 0;
      this.coSelectedSyncNodeIds.clear();
      this.activeSyncedDiffNodeIds.clear();
      if (useV2CoSelected || curMode === SyncNavigationMode.DISABLED) {
        this.syncNavigationRelatedNodesHighlights.clearNodeHighlights();
      }
      if (hadCoSelected && this.curModelGraph) {
        this.updateNodesStyles();
      }
      untracked(() => {
        this.clearSyncedTensorState();
      });

      this.renderDiffHighlights();
      if (this.curModelGraph && this.webglRendererThreejsService.camera) {
        this.webglRendererThreejsService.render();
      }
    });

    // Re-render diff highlights when graph changes in panes, active pane
    // switches in N-pane mode, baseline changes, or mapping revision updates.
    effect(() => {
      this.paneGraphTitlesKey();
      this.appService.selectedPaneId();
      this.appService.baselinePaneIndex();
      this.syncNavigationService.mappingRevision();
      untracked(() => {
        this.renderDiffHighlights();
      });
    });

    // Re-render when theme or CSS theme tokens change.
    effect(() => {
      const theme = this.appService.theme();
      const themeRevision = this.visualizerThemeService.themeRevision();

      // Snapshot initial theme and revision on first run; only re-render on
      // subsequent changes once the renderer is initialized.
      if (this.firstThemeUpdate) {
        this.firstThemeUpdate = false;
        this.lastAppliedTheme = theme;
        this.lastAppliedThemeRevision = themeRevision;
        return;
      }
      if (
        theme === this.lastAppliedTheme &&
        themeRevision === this.lastAppliedThemeRevision
      ) {
        return;
      }
      this.lastAppliedTheme = theme;
      this.lastAppliedThemeRevision = themeRevision;

      untracked(() => {
        if (!this.curModelGraph || !this.webglRendererThreejsService.camera) {
          return;
        }
        this.savedUpdateNodeBgWhenFarProgress = -1;
        this.renderAll();
      });
    });

    // Handle re-render trigger.
    this.appService.reRenderTrigger
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((value) => {
        if (value == null) {
          return;
        }

        this.renderAll();
      });
  }

  private shouldHandleWorkerModelGraphResponse(
    rendererId: string,
    modelGraph: ModelGraph,
    eventName: string,
  ): boolean {
    if (this.rendererId !== rendererId) {
      return false;
    }
    // A pane keeps the same renderer id when switching to another graph, while
    // worker requests from the previous graph can still be in flight. Ignore
    // those stale responses so an old graph cannot overwrite the newly selected
    // graph or leave the renderer busy snackbar stuck.
    if (this.curModelGraph?.id !== modelGraph.id) {
      console.warn('[Model Explorer startup] Ignoring stale worker response', {
        eventName,
        rendererId,
        responseModelGraphId: modelGraph.id,
        currentModelGraphId: this.curModelGraph?.id,
        responseCollectionLabel: modelGraph.collectionLabel,
        currentCollectionLabel: this.curModelGraph?.collectionLabel,
      });
      return false;
    }
    return true;
  }

  ngOnInit() {
    this.graphId = this.modelGraph.id;
    this.curModelGraph = this.modelGraph;
    this.appService.updateCurrentModelGraph(this.paneId, this.curModelGraph);

    // Load show on node item types from local storage.
    if (!this.inPopup) {
      this.curShowOnNodeItemTypes =
        this.appService.getSavedShowOnNodeItemTypes();
      this.curShowOnEdgeItem =
        this.appService.getShowOnEdgeItem(this.paneId, this.rendererId) ??
        this.appService.getSavedShowOnEdgeItem();
    }

    this.webglRendererThreejsService.setupZoomAndPan(
      this.container.nativeElement,
      this.svgZoomTarget.nativeElement,
      0.0001,
      20,
    );
    this.webglRendererThreejsService.setupThreeJs();

    // Run outside Angular to not trigger change detection.
    this.ngZone.runOutsideAngular(() => {
      this.canvas.nativeElement.addEventListener(
        'mousemove',
        this.mouseMoveListener,
      );
    });

    const initialUiState = this.appService.curInitialUiState();

    const initGraphFn = (nodeIdToZoomInto?: string) => {
      this.updateNodesAndEdgesToRender();
      this.renderGraph();
      this.renderDiffHighlights();
      this.webglRendererEdgeTensorsService.renderEdgeTensors(
        new Set(this.renderedEdgeIdsToHide),
      );
      this.webglRendererThreejsService.zoomFitGraph(0.9, 0);

      const pane = this.appService.getPaneById(this.paneId);
      // Restore snapshot if set in pane.
      if (pane?.snapshotToRestore != null) {
        const snapshot = pane.snapshotToRestore;
        // See comments in restoreSnapshot for more details why this is needed.
        this.curShowOnNodeItemTypes =
          pane.snapshotToRestore.showOnNodeItemTypes || {};
        this.appService.setShowOnNode(
          this.paneId,
          this.rendererId,
          this.curShowOnNodeItemTypes,
        );
        this.sendRelayoutGraphRequest(
          snapshot.selectedNodeId || '',
          snapshot.deepestExpandedGroupNodeIds || [],
          false,
          snapshot.rect,
          true,
          snapshot.showOnNodeItemTypes,
          true,
          false,
        );
        pane.snapshotToRestore = undefined;
      } else {
        if (nodeIdToZoomInto != null && nodeIdToZoomInto !== '') {
          setTimeout(() => {
            this.appService.curToLocateNodeInfo.set({
              nodeId: nodeIdToZoomInto,
              rendererId: this.rendererId,
              isGroupNode: false,
              noNodeShake: true,
            });
          });
        }
      }

      // Automatically expand the given root node if it is not expanded.
      this.sendExpandGroupNodeRequest(this.rootNodeId || '');
    };

    // No initial UI state to restore.
    if (
      !initialUiState ||
      initialUiState.paneStates.length === 0 ||
      this.inPopup
    ) {
      const selectedNodeId = this.inPopup
        ? undefined
        : this.appService.getPaneById(this.paneId)?.selectedNodeInfo?.nodeId;
      initGraphFn(selectedNodeId);
    }
    // Restore initial UI state.
    else {
      const paneIndex = this.appService.getPaneIndexById(this.paneId);
      const paneState = initialUiState.paneStates[paneIndex];
      if (!paneState) {
        initGraphFn();
      } else {
        // Expand all layers if paneState.deepestExpandedGroupNodeIds has only
        // one elemenet '___all___'.
        let deepestExpandedGroupNodeIds = paneState.deepestExpandedGroupNodeIds;
        if (
          deepestExpandedGroupNodeIds.length === 1 &&
          deepestExpandedGroupNodeIds[0] === '___all___'
        ) {
          const groupNodeIds: string[] = [];
          getDeepestExpandedGroupNodeIds(
            undefined,
            this.curModelGraph,
            groupNodeIds,
            true,
          );
          deepestExpandedGroupNodeIds = groupNodeIds;
        }
        // Add the parent node of the selected node if it is not set in
        // deepestExpandedGroupNodeIds.
        else {
          const selectedNode =
            this.curModelGraph.nodesById[paneState.selectedNodeId];
          const nsParentId = selectedNode?.nsParentId || '';
          if (
            selectedNode &&
            nsParentId &&
            !deepestExpandedGroupNodeIds.includes(nsParentId)
          ) {
            deepestExpandedGroupNodeIds.push(nsParentId);
          }
        }
        if (
          paneState.selectedNodeId !== '' ||
          deepestExpandedGroupNodeIds.length > 0
        ) {
          this.sendRelayoutGraphRequest(
            paneState.selectedNodeId,
            deepestExpandedGroupNodeIds,
            true,
            undefined,
            false,
            undefined,
            false,
            false,
          );
        } else {
          initGraphFn();
        }
        // This is needed for loading old perma-link.
        this.uiStateService.setDeepestExpandedGroupNodeIds(
          paneState.deepestExpandedGroupNodeIds,
          paneIndex,
        );
      }
    }

    if (!this.inPopup) {
      this.paneRendererRegistry.register(this.paneId, this);
    }

    // Store the renderer to global for testing purpose when not host-isolated.
    if (!this.hostIsolated) {
      // tslint:disable-next-line:no-any Allow arbitrary types.
      const windowAny = window as any;
      if (windowAny[GLOBAL_KEY]?.renderers != null) {
        const paneIndex = this.inPopup
          ? -1
          : this.appService.getPaneIndexById(this.paneId);
        windowAny[GLOBAL_KEY].renderers[paneIndex] = this;
      }
    }

    if (this.benchmark) {
      this.startBenchmark();
    }
  }

  ngOnChanges(changes: SimpleChanges) {
    if (changes['paneId']) {
      this.paneIdInternal.set(this.paneId);
    }
  }

  ngOnDestroy() {
    this.cleanupBusyRequests();
    if (!this.inPopup) {
      this.paneRendererRegistry.unregister(this.paneId, this);
    }
    this.canvas?.nativeElement?.removeEventListener(
      'mousemove',
      this.mouseMoveListener,
    );
    if (!this.hostIsolated) {
      // tslint:disable-next-line:no-any Allow arbitrary types.
      const windowAny = window as any;
      const renderers = windowAny[GLOBAL_KEY]?.renderers;
      if (renderers != null) {
        for (const key of Object.keys(renderers)) {
          if (renderers[key] === this) {
            delete renderers[key];
          }
        }
      }
    }
    this.workerService.worker.removeEventListener(
      'message',
      this.messageEventListener,
    );

    this.coSelectedSyncNodeIds.clear();
    this.activeSyncedDiffNodeIds.clear();
    this.webglRendererDiffMarkersService.clear();
    this.webglRendererThreejsService.dispose();

    document.body.style.cursor = 'default';
  }

  getActiveSelectedNodeInfo(): SelectedNodeInfo | undefined {
    if (!this.selectedNodeId) {
      return undefined;
    }

    return {
      nodeId: this.selectedNodeId,
      rendererId: this.rendererId,
      isGroupNode: isGroupNode(
        this.curModelGraph.nodesById[this.selectedNodeId],
      ),
    };
  }

  toggleIoTrace() {
    this.tracing = !this.tracing;

    if (this.tracing) {
      this.webglRendererIoTracingService.genTracingData();
    } else {
      this.webglRendererIoTracingService.clearTracingData();
    }

    this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
    this.updateNodesStyles();
    this.webglRendererEdgeTensorsService.renderEdgeTensors(
      new Set(this.renderedEdgeIdsToHide),
      /* restyleOnly= */ true,
    );
    this.webglRendererThreejsService.render();
  }

  setZoomFactor(factor: number) {
    const container = this.container.nativeElement;
    const start = this.webglRendererThreejsService.convertScreenPosToScene(
      0,
      0,
    );
    const end = this.webglRendererThreejsService.convertScreenPosToScene(
      container.offsetWidth,
      container.offsetHeight,
    );
    const minX = Math.min(start.x, end.x);
    const maxX = Math.max(start.x, end.x);
    const minY = Math.min(start.y, end.y);
    const maxY = Math.max(start.y, end.y);
    const width = maxX - minX;
    const height = maxY - minY;
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;
    const zoomedMinX = centerX - width / 2 / factor;
    const zoomedMaxX = centerX + width / 2 / factor;
    const zoomedMinY = centerY - height / 2 / factor;
    const zoomedMaxY = centerY + height / 2 / factor;
    this.webglRendererThreejsService.zoomFit(
      {
        x: zoomedMinX,
        y: zoomedMinY,
        width: zoomedMaxX - zoomedMinX,
        height: zoomedMaxY - zoomedMinY,
      },
      0.9,
      0,
      false,
      false,
    );
  }

  handleMouseDownCanvas(event: MouseEvent) {
    // Uncomment to show scene position on click for debugging purpose.
    //
    // const scenePos = this.convertScreenPosToScene(event.offsetX, event.offsetY);
    // console.log('screen pos', scenePos);

    // Range zoom.
    if (
      (IS_MAC && (event.metaKey || event.ctrlKey)) ||
      (!IS_MAC && event.ctrlKey)
    ) {
      this.draggingArea = true;
      this.rangeZoomDragArea.start(
        event,
        (isClick, startX, startY, endX, endY) => {
          const start =
            this.webglRendererThreejsService.convertScreenPosToScene(
              startX,
              startY,
            );
          const end = this.webglRendererThreejsService.convertScreenPosToScene(
            endX,
            endY,
          );
          const minX = Math.min(start.x, end.x);
          const maxX = Math.max(start.x, end.x);
          const minY = Math.min(start.y, end.y);
          const maxY = Math.max(start.y, end.y);
          this.webglRendererThreejsService.zoomFit(
            {x: minX, y: minY, width: maxX - minX, height: maxY - minY},
            0.9,
            200,
            false,
            false,
          );
          this.draggingArea = false;
        },
      );
    }
    // Drag to select subgraph.
    else if (
      event.shiftKey &&
      this.webglRendererSubgraphSelectionService.enableSubgraphSelection
    ) {
      this.draggingArea = true;
      this.dragToSelectDragArea.start(
        event,
        (isClick, startX, startY, endX, endY) => {
          this.draggingArea = false;

          // Click.
          if (isClick) {
            if (this.hoveredNodeId) {
              const node = this.curModelGraph.nodesById[this.hoveredNodeId];
              if (node) {
                this.handleShiftSelectNode(this.hoveredNodeId);
              }
            } else {
              this.handleClearSubgraphSelectedNodes();
            }
          }
          // Drag.
          else {
            const start =
              this.webglRendererThreejsService.convertScreenPosToScene(
                startX,
                startY,
              );
            const end =
              this.webglRendererThreejsService.convertScreenPosToScene(
                endX,
                endY,
              );
            const minAx = Math.min(start.x, end.x);
            const maxAx = Math.max(start.x, end.x);
            const minAy = Math.min(start.y, end.y);
            const maxAy = Math.max(start.y, end.y);
            const coveredNodeIds: string[] = [];
            for (const {node} of this.nodesToRender) {
              const x = this.getNodeX(node);
              const y = this.getNodeY(node);
              const w = this.getNodeWidth(node);
              const h = this.getNodeHeight(node);
              const minBx = x;
              const minBy = y;
              const maxBx = x + w;
              const maxBy = y + h;

              // Check if they intersect.
              const aLeftOfB = maxAx < minBx;
              const aRightOfB = minAx > maxBx;
              const aAboveB = minAy > maxBy;
              const aBelowB = maxAy < minBy;
              const intersect = !(aLeftOfB || aRightOfB || aAboveB || aBelowB);

              if (intersect) {
                coveredNodeIds.push(node.id);
              }
            }
            this.subgraphSelectionService.toggleNodes(coveredNodeIds);
          }
        },
      );
    }
  }

  handleMouseLeaveRenderer(event: MouseEvent) {
    // Ignore when a menu is opened.
    const relatedTarget = event.relatedTarget as HTMLElement;
    if (
      relatedTarget != null &&
      relatedTarget.classList.contains('cdk-overlay-backdrop')
    ) {
      return;
    }
    this.setHoveredNodeId('');
    this.updateNodesStyles();
    this.handleHoveredGroupNodeIconChanged();
    this.webglRendererDiffMarkersService.clearHover();
    this.handleHoveredDiffMarkerChanged(undefined);
    this.webglRendererEdgeTensorsService.clearHover();
    this.handleHoveredTensorBadgeChanged(undefined);
    this.webglRendererThreejsService.render();
  }

  handleClickToggleExpandCollapse(all = false) {
    if (!this.hoveredNodeId) {
      return;
    }
    this.handleSelectNode(this.hoveredNodeId);
    const node = this.curModelGraph.nodesById[this.hoveredNodeId] as GroupNode;
    this.handleToggleExpandCollapse(node, all);
  }

  handleClickExpandAll(nodeId?: string) {
    const targetNodeId = nodeId ?? this.hoveredNodeId;
    if (!targetNodeId) {
      return;
    }
    this.handleSelectNode(targetNodeId);
    this.handleToggleExpandCollapse(
      this.curModelGraph.nodesById[targetNodeId],
      true,
      true,
    );
  }

  handleClickCollapseAll(nodeId?: string) {
    const targetNodeId = nodeId ?? this.hoveredNodeId;
    if (!targetNodeId) {
      return;
    }
    this.handleSelectNode(targetNodeId);
    this.handleToggleExpandCollapse(
      this.curModelGraph.nodesById[targetNodeId],
      true,
      false,
    );
  }

  handleClickOpenGroupNodeInPopup(mouseEvent: MouseEvent, nodeId?: string) {
    const targetNodeId = nodeId ?? this.hoveredNodeId;
    const groupNode = this.curModelGraph.nodesById[targetNodeId] as GroupNode;

    // Place the popup next to the target node (if it is collapsed) or its
    // overflow icon (if it is expanded).
    let popupX = 0;
    const x = this.getNodeX(groupNode);
    const width = this.getNodeWidth(groupNode);
    if (groupNode.expanded) {
      const groupNodeLabelSize = getNodeLabelHeight(
        groupNode,
        this.appService.config(),
      );
      const labelSize = this.texts.getLabelSizes(
        this.getNodeLabel(groupNode),
        FontWeight.BOLD,
        groupNodeLabelSize,
      ).sizes;
      const scale = groupNodeLabelSize / this.texts.getFontSize();
      const labelWidth = (labelSize.maxX - labelSize.minX) * scale;
      const labelRight = x + width / 2 + labelWidth / 2;
      popupX = this.webglRendererThreejsService.convertScenePosToScreen(
        labelRight + 22,
        0,
      ).x;
    } else {
      popupX = this.webglRendererThreejsService.convertScenePosToScreen(
        x + width + 1,
        0,
      ).x;
    }

    const req: PreparePopupRequest = {
      eventType: WorkerEventType.PREPARE_POPUP_REQ,
      modelGraphId: this.curModelGraph.id,
      paneId: this.paneId,
      rendererId: genUid(),
      groupNodeId: groupNode.id,
      initialPosition: {
        x: popupX,
        y: this.webglRendererThreejsService.convertScenePosToScreen(
          0,
          this.getNodeY(groupNode),
        ).y,
      },
    };
    this.workerService.worker.postMessage(req);
  }

  handleClickDownloadGroupNode(nodeId?: string) {
    const targetNodeId = nodeId ?? this.hoveredNodeId;
    if (!targetNodeId) {
      return;
    }

    let graph = this.appService.getGraphById(this.curModelGraph.id);
    if (!graph) {
      return;
    }

    // Extract the subgraph containing only the descendant nodes of the target
    // group node.
    const groupNode: GroupNode = this.curModelGraph.nodesById[
      targetNodeId
    ] as GroupNode;
    const normalizedGroupNodeLabel = groupNode.label.replace(
      /[^a-zA-Z0-9]/g,
      '_',
    );
    const groupNodeDescendantNodeIds = new Set<String>(
      groupNode.descendantsOpNodeIds ?? [],
    );
    graph = JSON.parse(JSON.stringify(graph)) as Graph;
    const nodes: GraphNode[] = graph.nodes.filter((node) =>
      groupNodeDescendantNodeIds.has(node.id),
    );

    // Filter incoming edges to only keep those whose source nodes are in the
    // subgraph.
    for (const node of nodes) {
      if (node.incomingEdges) {
        node.incomingEdges = node.incomingEdges.filter((edge) =>
          groupNodeDescendantNodeIds.has(edge.sourceNodeId),
        );
      }
    }

    // Create a new graph with the subgraph.
    const subgraphId = `${graph.id}_${normalizedGroupNodeLabel}`;
    const subgraph: Graph = {
      id: subgraphId,
      collectionLabel: graph.collectionLabel,
      nodes,
    };

    // Download it.
    const link = document.createElement('a');
    link.download = `${subgraphId}.json`;
    const dataUrl = `data:text/json;charset=utf-8, ${encodeURIComponent(
      JSON.stringify([subgraph], null, 2),
    )}`;
    setAnchorHref(link, dataUrl);
    link.click();
  }

  handleClickGroupNodeIcon(event: MouseEvent) {
    event.stopPropagation();

    if (this.hoveredGroupNodeIconId.includes('_left')) {
      this.handleSelectNode(this.nodeIdForHoveredGroupNodeIcon);
      this.handleToggleExpandCollapse(
        this.curModelGraph.nodesById[this.nodeIdForHoveredGroupNodeIcon],
      );
    } else if (this.hoveredGroupNodeIconId.includes('_right')) {
      this.hoveredNodeIdWhenClickingMoreActions =
        this.nodeIdForHoveredGroupNodeIcon;
      this.moreActionsMenuTrigger.openMenu();
    }
  }

  handleClickIoPicker(event: MouseEvent) {
    event.stopPropagation();

    const isInput = this.hoveredIoPickerId.endsWith('input');
    const nodeId = this.hoveredIoPickerId.split(IO_PICKER_ID_SEP)[0];

    this.webglRendererIoHighlightService.handleClickIoPicker(isInput, nodeId);
  }

  handleClickSubgraphIndicator(event: MouseEvent) {
    if (!this.hoveredSubgraphIndicatorId) {
      return;
    }

    // Get the node.
    //
    // hoveredSubgraphIndicatorId is node id.
    const node = this.curModelGraph.nodesById[
      this.hoveredSubgraphIndicatorId
    ] as OpNode;
    if (!isOpNode(node)) {
      return;
    }

    // If there is only a single subgraph linked to the node, jump to it
    // directly.
    const subgraphIds = node.subgraphIds!;
    if (subgraphIds.length === 1) {
      this.clickSubgraph(subgraphIds[0], event);
    }
    // If there are multiple subgraphs linked to the node, open a menu to let
    // users select a subgraph to jump to.
    else if (subgraphIds.length > 1) {
      this.curSubgraphIdsForMenu = subgraphIds;
      this.subgraphMenuTrigger.openMenu();
    }
  }

  handleClickSubgraphId(subgraphId: string, event: MouseEvent) {
    this.clickSubgraph(subgraphId, event);
  }

  handleDoubleClickOnGraph(altDown: boolean, shiftDown: boolean) {
    // Expand/collapse node on double click. Alt key controls whether to do it
    // for all sub layers.
    if (this.selectedNodeId !== '' && !shiftDown) {
      const node = this.curModelGraph.nodesById[
        this.selectedNodeId
      ] as GroupNode;
      this.appService.updateDoubleClickedNode(
        this.selectedNodeId,
        this.curModelGraph.id,
        this.curModelGraph.collectionLabel || '',
        node,
      );
      this.handleToggleExpandCollapse(node, altDown);
    }
  }

  handleClickOnGraph(shiftDown: boolean): void {
    // Badge wins over node on click when edge tensor badges are active.
    const badgeResult =
      this.webglRendererEdgeTensorsService.handleClickOnHoveredBadge();
    if (badgeResult) {
      if (badgeResult.kind === 'disabled') {
        return;
      }
      if (badgeResult.kind === 'single') {
        this.closeTensorPicker();
        this.tensorDecorationService?.emitUserTensorSelected(
          badgeResult.detail,
        );
        return;
      }
      this.handleHoveredTensorBadgeChanged(undefined);
      this.openTensorPicker(
        badgeResult.rows,
        badgeResult.badgeLeftScreenX,
        badgeResult.badgeRightScreenX,
        badgeResult.screenPos.y,
        badgeResult.entry.members.length,
        badgeResult.entry.heading ?? '',
      );
      return;
    }

    this.closeTensorPicker();

    // Click on a node.
    if (this.hoveredNodeId) {
      const node = this.curModelGraph.nodesById[this.hoveredNodeId];
      if (node) {
        if (!shiftDown) {
          this.handleSelectNode(this.hoveredNodeId);
        }
      }
    }
    // Click on empty space (exclude renderer chrome overlays: group-node icon,
    // io-picker, and subgraph indicator).
    else if (
      this.hoveredGroupNodeIconId === '' &&
      this.hoveredIoPickerId === '' &&
      this.hoveredSubgraphIndicatorId === ''
    ) {
      this.handleSelectNode('');
      if (this.isEdgeTensorMode()) {
        this.tensorDecorationService?.emitUserSelectionDismissed({
          paneIndex: this.appService.getPaneIndexById(this.paneId),
          trigger: 'background',
        });
      }
    }
  }

  handleTensorPickerRowSelected(row: TensorPickerRow): void {
    this.closeTensorPicker();
    this.tensorDecorationService?.emitUserTensorSelected({
      tensor: {...row.ref},
      paneIndex: this.appService.getPaneIndexById(this.paneId),
      source: 'picker',
      bundleSize: this.tensorPickerBundleSize,
    });
  }

  handleTensorPickerRowHovered(row: TensorPickerRow | null): void {
    this.webglRendererEdgeTensorsService.setHoveredTensor(row ? row.ref : null);
  }

  handleTensorPickerDismissed(reason: 'escape' | 'outside'): void {
    this.closeTensorPicker();
    if (reason === 'escape') {
      this.tensorDecorationService?.emitUserSelectionDismissed({
        paneIndex: this.appService.getPaneIndexById(this.paneId),
        trigger: 'escape',
      });
    }
  }

  private openTensorPicker(
    rows: readonly TensorPickerRow[],
    badgeLeft: number,
    badgeRight: number,
    top: number,
    bundleSize: number,
    heading: string,
  ): void {
    const pickerWidth = 360;
    const pickerGap = 6;
    const edgeMargin = 8;
    const containerRect = this.container.nativeElement.getBoundingClientRect();

    let finalLeft = badgeRight + pickerGap;
    if (
      containerRect.width > 0 &&
      finalLeft + pickerWidth > containerRect.width
    ) {
      finalLeft = badgeLeft - pickerWidth - pickerGap;
    }
    finalLeft = Math.max(edgeMargin, finalLeft);
    if (containerRect.width > 0) {
      finalLeft = Math.min(
        finalLeft,
        Math.max(edgeMargin, containerRect.width - pickerWidth - edgeMargin),
      );
    }

    const estimatedHeight = Math.min(
      312,
      (heading ? 32 : 8) + rows.length * 46,
    );
    let finalTop = Math.max(edgeMargin, top);
    if (containerRect.height > 0) {
      finalTop = Math.min(
        finalTop,
        Math.max(
          edgeMargin,
          containerRect.height - estimatedHeight - edgeMargin,
        ),
      );
    }

    this.tensorPickerRows = rows;
    this.tensorPickerLeft = finalLeft;
    this.tensorPickerTop = finalTop;
    this.tensorPickerHeading = heading;
    this.tensorPickerBundleSize = bundleSize;
    this.tensorPickerOpen = true;
    this.tensorDecorationService?.setPickerOpen(this.paneId, true);
    this.changeDetectorRef.markForCheck();
  }

  private closeTensorPicker(): void {
    if (!this.tensorPickerOpen) {
      return;
    }
    this.tensorPickerOpen = false;
    this.tensorPickerHeading = '';
    this.tensorPickerRows = [];
    this.tensorDecorationService?.setPickerOpen(this.paneId, false);
    this.webglRendererEdgeTensorsService.setHoveredTensor(null);
    this.changeDetectorRef.markForCheck();
  }

  isEdgeTensorMode(): boolean {
    return (
      !this.inPopup &&
      this.curShowOnEdgeItem?.type === ShowOnEdgeItemType.TENSOR_BADGES
    );
  }

  handleMouseEnterGroupNodeIcon() {
    this.groupNodeIconMatTooltip.show();
  }

  handleMouseLeaveGroupNodeIcon() {
    this.groupNodeIconMatTooltip.hide();
  }

  handleMouseEnterIoPicker() {
    this.ioPickerMatTooltip.show();
  }

  handleMouseLeaveIoPicker() {
    this.ioPickerMatTooltip.hide();
  }

  handleHoveredGroupNodeIconChanged(rectangle?: RoundedRectangleData) {
    this.groupNodeIcon.top = -1000;
    this.groupNodeIcon.left = -1000;
    this.groupNodeIcon.width = 0;
    this.groupNodeIcon.height = 0;
    this.groupNodeIcon.tooltip = undefined;

    if (this.hoveredGroupNodeIconId !== '' && rectangle != null) {
      const {x, y} = this.webglRendererThreejsService.convertScenePosToScreen(
        rectangle.bound.x - rectangle.bound.width / 2,
        rectangle.bound.y - rectangle.bound.height / 2,
      );
      const {x: right, y: bottom} =
        this.webglRendererThreejsService.convertScenePosToScreen(
          rectangle.bound.x + rectangle.bound.width / 2,
          rectangle.bound.y + rectangle.bound.height / 2,
        );
      this.groupNodeIcon.top = y;
      this.groupNodeIcon.left = x;
      this.groupNodeIcon.width = right - x;
      this.groupNodeIcon.height = bottom - y;
      if (rectangle.id.includes('_left')) {
        const node = this.curModelGraph.nodesById[
          rectangle.nodeId!
        ] as GroupNode;
        this.groupNodeIcon.tooltip = node.expanded
          ? 'Collapse layer'
          : 'Expand layer';
      } else if (rectangle.id.includes('_right')) {
        this.groupNodeIcon.tooltip = 'More actions';
      }
    }
    this.changeDetectorRef.detectChanges();
  }

  isNodeRendered(nodeId: string): boolean {
    return this.nodesToRenderMap[nodeId] != null;
  }

  sendLocateNodeRequest(
    nodeId: string,
    rendererId: string,
    noNodeShake = false,
    select = false,
  ) {
    const busyRequestId = this.startBusyRequest();

    if (this.isNodeRendered(nodeId)) {
      this.completeBusyRequest(busyRequestId);
      this.handleLocateNodeDone(
        rendererId,
        this.curModelGraph,
        nodeId,
        [],
        noNodeShake,
        select,
        true,
      );
    } else {
      const req: LocateNodeRequest = {
        eventType: WorkerEventType.LOCATE_NODE_REQ,
        modelGraphId: this.curModelGraph.id,
        showOnNodeItemTypes: this.curShowOnNodeItemTypes,
        nodeDataProviderRuns: this.curNodeDataProviderRuns,
        selectedNodeDataProviderRunId:
          this.nodeDataProviderExtensionService.getSelectedRunForModelGraph(
            this.paneId,
            this.curModelGraph,
          )?.runId,
        nodeId,
        rendererId,
        noNodeShake,
        select,
        busyRequestId,
        config: this.appService.config(),
        edgeTensorMode: this.isEdgeTensorMode(),
      };
      this.workerService.worker.postMessage(req);
    }
  }

  sendRelayoutGraphRequest(
    nodeId: string,
    targetDeepestGroupNodeIdsToExpand?: string[],
    forRestoringUiState = false,
    rectToZoomFit?: Rect,
    clearAllExpandStates = false,
    showOnNodeItemTypes?: Record<string, ShowOnNodeItemData>,
    forRestoringSnapshotAfterTogglingFlattenLayers?: boolean,
    triggerNavigationSync = true,
  ) {
    const busyRequestId = this.startBusyRequest();

    const nodeDataProviderRuns = this.curNodeDataProviderRuns;
    const selectedNodeDataProviderRunId =
      this.nodeDataProviderExtensionService.getSelectedRunForModelGraph(
        this.paneId,
        this.curModelGraph,
      )?.runId;
    console.warn('[Model Explorer startup] Posting RELAYOUT_GRAPH_REQ', {
      paneId: this.paneId,
      rendererId: this.rendererId,
      modelGraphId: this.curModelGraph.id,
      collectionLabel: this.curModelGraph.collectionLabel,
      nodeCount: this.curModelGraph.nodes.length,
      selectedNodeId: nodeId,
      targetDeepestGroupNodeIdsToExpand,
      clearAllExpandStates,
      forRestoringUiState,
      forRestoringSnapshotAfterTogglingFlattenLayers,
      triggerNavigationSync,
      nodeDataProviderRunCount: Object.keys(nodeDataProviderRuns).length,
      selectedNodeDataProviderRunId,
    });
    const req: RelayoutGraphRequest = {
      eventType: WorkerEventType.RELAYOUT_GRAPH_REQ,
      modelGraphId: this.curModelGraph.id,
      showOnNodeItemTypes: showOnNodeItemTypes || this.curShowOnNodeItemTypes,
      nodeDataProviderRuns,
      selectedNodeDataProviderRunId,
      selectedNodeId: nodeId,
      targetDeepestGroupNodeIdsToExpand,
      rendererId: this.rendererId,
      forRestoringUiState,
      rectToZoomFit,
      clearAllExpandStates,
      forRestoringSnapshotAfterTogglingFlattenLayers,
      triggerNavigationSync,
      busyRequestId,
      config: this.appService.config(),
      edgeTensorMode: this.isEdgeTensorMode(),
    };
    this.workerService.worker.postMessage(req);
  }

  animateIntoPositions(
    updateFn: (t: number) => void = (t) => {
      this.updateAnimatinProgress(t);
    },
  ) {
    const startTs = Date.now();
    const animate = () => {
      const elapsed = Date.now() - startTs;
      let t = this.appService.testMode
        ? 1
        : Math.min(1, elapsed / NODE_ANIMATION_DURATION);
      // ease out sine.
      t = Math.sin((t * Math.PI) / 2);

      updateFn(t);
      this.webglRendererThreejsService.render();

      if (t >= 1) {
        updateFn(t);
        this.webglRendererThreejsService.render();
        return;
      }

      requestAnimationFrame(animate);
    };
    animate();
  }

  flash() {
    this.flashing = true;
    this.changeDetectorRef.detectChanges();

    setTimeout(() => {
      this.flashing = false;
      this.changeDetectorRef.detectChanges();
    }, 300);
  }

  updateNodeBgColorWhenFar() {
    const t =
      this.webglRendererThreejsService.convertZFromSceneToScreen(30) *
      this.webglRendererThreejsService.curScale;
    const farStartT = 7.5;
    const farEndT = 7;
    const progress = Math.max(
      0,
      Math.min(1, (farStartT - t) / (farStartT - farEndT)),
    );
    if (Math.abs(progress - this.savedUpdateNodeBgWhenFarProgress) < 1e-5) {
      return;
    }
    this.savedUpdateNodeBgWhenFarProgress = progress;
    this.nodeBodies.setBgColorWhenFar(
      new THREE.Color(
        this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
      ),
      progress / 3,
    );
    if (this.appService.config()?.svgTextRenderer === true) {
      this.setSvgTextsVisible(progress === 0);
    }
    this.webglRendererEdgeTensorsService.setVisible(progress === 0);
    if (progress !== 0 && this.tensorBadgeTooltip !== '') {
      this.handleHoveredTensorBadgeChanged(undefined);
    }
    this.webglRendererDiffMarkersService.setTextsVisible(progress === 0);
    if (progress !== 0 && this.diffMarkerTooltip !== '') {
      this.handleHoveredDiffMarkerChanged(undefined);
    }
  }

  showIoTree(
    root: HTMLElement,
    nodes: ModelNode[],
    ioType: 'incoming' | 'outgoing',
  ) {
    const overlayRef = this.createOverlay(root);
    const ref = overlayRef.attach(this.portal!);
    const data = genIoTreeData(nodes, [], ioType);
    ref.instance.solidBackground = true;
    ref.instance.rendererId = this.rendererId;
    ref.instance.updateData(data);
    ref.instance.onClose.subscribe(() => {
      overlayRef.dispose();
    });
  }

  getNodeX(node: ModelNode, forSvgTextRenderer = false): number {
    const x = (node.x || 0) + (node.globalX || 0);
    if (forSvgTextRenderer) {
      return this.webglRendererThreejsService.convertXFromSceneToScreen(-x);
    }
    return x;
  }

  getNodeY(node: ModelNode, forSvgTextRenderer = false): number {
    const y = (node.y || 0) + (node.globalY || 0);
    if (forSvgTextRenderer) {
      return this.webglRendererThreejsService.convertZFromSceneToScreen(y);
    }
    return y;
  }

  getNodeWidth(node: ModelNode, forSvgTextRenderer = false): number {
    const width = node.width || 0;
    if (forSvgTextRenderer) {
      return Math.abs(
        this.webglRendererThreejsService.convertXFromSceneToScreen(width),
      );
    }
    return width;
  }

  getNodeHeight(node: ModelNode, forSvgTextRenderer = false): number {
    const height = node.height || 0;
    if (forSvgTextRenderer) {
      return Math.abs(
        this.webglRendererThreejsService.convertZFromSceneToScreen(height),
      );
    }
    return height;
  }

  getNodeRect(node: ModelNode): Rect {
    return {
      x: this.getNodeX(node),
      y: this.getNodeY(node),
      width: this.getNodeWidth(node),
      height: this.getNodeHeight(node),
    };
  }

  getNodeLabelRelativeY(node: ModelNode, forSvgTextRenderer = false): number {
    const labelHeight = getNodeLabelHeight(node, this.appService.config());
    const relativeY =
      getNodeLabelYPadding(node, this.appService.config()) +
      labelHeight / 2 +
      1;
    if (forSvgTextRenderer) {
      return this.webglRendererThreejsService.convertZFromSceneToScreen(
        relativeY,
      );
    }
    return relativeY;
  }

  getNodeLabelSizes(node: ModelNode) {
    const nodeLabelHeight = getNodeLabelHeight(node, this.appService.config());
    const scale = nodeLabelHeight / this.texts.getFontSize();
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let firstLineLabelHeight = 0;
    const lines = splitLabel(this.getNodeLabel(node));
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const labelSize = this.texts.getLabelSizes(
        line,
        FontWeight.BOLD,
        nodeLabelHeight,
      ).sizes;
      minX = Math.min(minX, labelSize.minX);
      maxX = Math.max(maxX, labelSize.maxX);
      if (i === 0) {
        firstLineLabelHeight = (labelSize.maxZ - labelSize.minZ) * scale;
      }
    }
    return {minX, maxX, firstLineLabelHeight};
  }

  getNodeLabelColor(node: ModelNode): WebglColor {
    let color = isGroupNode(node)
      ? this.getGroupNodeTextColor(node, ColorVariable.ON_SURFACE_COLOR)
      : new THREE.Color(
          this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
        );
    if (isOpNode(node) && node.style?.textColor) {
      color = new THREE.Color(node.style.textColor);
    }

    // Node styler.
    for (const rule of this.curProcessedNodeStylerRules) {
      if (
        matchNodeForQueries(
          node,
          rule.queries,
          this.curModelGraph,
          this.appService.config(),
        )
      ) {
        const nodeStylerTextColor = getNodeStyleValue(
          rule,
          NodeStyleId.NODE_TEXT_COLOR,
        );
        if (nodeStylerTextColor !== '') {
          color = new THREE.Color(nodeStylerTextColor);
        }
        break;
      }
    }

    return color;
  }

  // Used by tests only.
  getNodeTitleScreenPositionRelativeToCenter(nodeId: string): Point {
    // This is to workaround the issue where nodeId cannot contain '\n' when
    // called from protractor.
    nodeId = nodeId.replaceAll('%%%', '\n');
    const node = this.curModelGraph.nodesById[nodeId];
    const x = this.getNodeX(node) + this.getNodeWidth(node) / 2;
    const y = this.getNodeY(node) + 5;
    const pos = this.webglRendererThreejsService.convertScenePosToScreen(x, y);
    const container = this.container.nativeElement;
    return {
      x: Math.floor(pos.x - container.clientWidth / 2),
      y: Math.floor(pos.y - container.clientHeight / 2),
    };
  }

  // Used by tests only.
  getNodeIoChipScreenPositionRelativeToCenter(nodeId: string): Point {
    const node = this.curModelGraph.nodesById[nodeId];
    const x = this.getNodeX(node) + 5;
    const y = this.getNodeY(node) - 3;
    const pos = this.webglRendererThreejsService.convertScenePosToScreen(x, y);
    const container = this.container.nativeElement;
    return {
      x: Math.floor(pos.x - container.clientWidth / 2),
      y: Math.floor(pos.y - container.clientHeight / 2),
    };
  }

  // Used by tests only.
  getNodeExpandIconPositionRelativeToCenter(nodeId: string): Point {
    const node = this.curModelGraph.nodesById[nodeId] as GroupNode;
    const x = this.getNodeX(node);
    const y = this.getNodeY(node);
    const width = this.getNodeWidth(node);
    const {minX, maxX} = this.getNodeLabelSizes(node);
    const scale =
      getNodeLabelHeight(node, this.appService.config()) /
      this.texts.getFontSize();
    const labelWidth = (maxX - minX) * scale;
    const labelLeft = x + width / 2 - labelWidth / 2;
    const iconX = node.expanded ? labelLeft - 13 : (x + labelLeft + 1) / 2 + 1;
    const iconY = y + this.getNodeLabelRelativeY(node);
    const pos = this.webglRendererThreejsService.convertScenePosToScreen(
      iconX,
      iconY,
    );
    const container = this.container.nativeElement;
    return {
      x: Math.floor(pos.x - container.clientWidth / 2),
      y: Math.floor(pos.y - container.clientHeight / 2),
    };
  }

  // Used by tests only.
  getNodeOverflowIconPositionRelativeToCenter(nodeId: string): Point {
    const node = this.curModelGraph.nodesById[nodeId] as GroupNode;
    const x = this.getNodeX(node);
    const y = this.getNodeY(node);
    const width = this.getNodeWidth(node);
    const {minX, maxX} = this.getNodeLabelSizes(node);
    const scale =
      getNodeLabelHeight(node, this.appService.config()) /
      this.texts.getFontSize();
    const labelWidth = (maxX - minX) * scale;
    const labelRight = x + width / 2 + labelWidth / 2;
    const iconX = node.expanded
      ? labelRight + 12
      : (x + width + labelRight - 1) / 2 - 1;
    const iconY = y + this.getNodeLabelRelativeY(node);
    const pos = this.webglRendererThreejsService.convertScenePosToScreen(
      iconX,
      iconY,
    );
    const container = this.container.nativeElement;
    return {
      x: Math.floor(pos.x - container.clientWidth / 2),
      y: Math.floor(pos.y - container.clientHeight / 2),
    };
  }

  // Used by tests only.
  getSubgraphIndicatorScreenPositionRelativeToCenter(nodeId: string): Point {
    const node = this.curModelGraph.nodesById[nodeId];
    const x = this.getNodeX(node) + this.getNodeWidth(node) + 10;
    const y = this.getNodeY(node) + 5;
    const pos = this.webglRendererThreejsService.convertScenePosToScreen(x, y);
    const container = this.container.nativeElement;
    return {
      x: Math.floor(pos.x - container.clientWidth / 2),
      y: Math.floor(pos.y - container.clientHeight / 2),
    };
  }

  // Used by tests only
  scrollGraphArea(deltaX: number, deltaY: number) {
    this.webglRendererThreejsService.scrollGraphArea(deltaX, deltaY);
  }

  getShowCollapseAllButton(nodeId?: string): boolean {
    const targetNodeId = nodeId ?? this.hoveredNodeId;
    const node = this.curModelGraph.nodesById[targetNodeId];
    if (node != null && isGroupNode(node)) {
      return node.expanded;
    }
    return false;
  }

  get expandCollapseIcon(): string {
    const node = this.curModelGraph.nodesById[this.hoveredNodeId];
    if (node != null && isGroupNode(node)) {
      return node.expanded ? 'unfold_less' : 'unfold_more';
    }
    return 'unfold_more';
  }

  get expandCollapseIconTooltip(): string {
    const node = this.curModelGraph.nodesById[this.hoveredNodeId];
    if (node != null && isGroupNode(node)) {
      return `${
        node.expanded ? 'Collapse layer' : 'Expand layer'
      }\n(shortcut: double click on layer)`;
    }
    return '';
  }

  get showOpenInPopupButton(): boolean {
    return !this.inPopup;
  }

  get fps(): string {
    return this.webglRendererThreejsService.fps;
  }

  get subgraphIndicatorTooltip(): string {
    if (!this.hoveredSubgraphIndicatorId) {
      return '';
    }
    const node = this.curModelGraph.nodesById[
      this.hoveredSubgraphIndicatorId
    ] as OpNode;
    if (!isOpNode(node)) {
      return '';
    }

    const subgraphIds = node.subgraphIds!;
    if (subgraphIds.length === 1) {
      return `Jump to subgraph "${subgraphIds[0]}"\n(alt-click to open in split pane)`;
    } else {
      return 'Jump to subgraph';
    }
  }

  private handleSelectNode(nodeId: string, triggerNavigationSync = true) {
    this.appService.selectNode(this.paneId, {
      nodeId,
      rendererId: this.rendererId,
      isGroupNode:
        nodeId === ''
          ? false
          : isGroupNode(this.curModelGraph.nodesById[nodeId]),
      triggerNavigationSync,
    });
  }

  private handleExpandOrCollapseGroupNodeDone(
    modelGraph: ModelGraph,
    rendererId: string,
    groupNodeId: string | undefined,
    expanded: boolean,
    deepestExpandedGroupNodeIds: string[],
  ) {
    this.updateCurModelGraph(modelGraph);
    this.updateNodesAndEdgesToRender();

    // Deselect node if it is not rendered.
    //
    // This is possible when a op node inside a layer is selected, then user
    // clicks "collapse all" in the toolbar.
    if (this.selectedNodeId && !this.isNodeRendered(this.selectedNodeId)) {
      this.appService.selectNode(this.paneId, {
        nodeId: '',
        rendererId: this.rendererId,
        isGroupNode: false,
      });
    }

    this.renderGraph();
    if (groupNodeId != null) {
      this.webglRendererThreejsService.zoomFitOnNode(
        groupNodeId,
        modelGraph,
        ZOOM_FIT_ON_NODE_DURATION,
      );
    } else {
      this.webglRendererThreejsService.zoomFitGraph();
    }
    // This has to be placed before updateNodesStyles because it calculates data
    // needed to update nodes styles correctly.
    this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
    this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
    this.updateNodesStyles();
    this.renderDiffHighlights();
    this.webglRendererEdgeTensorsService.renderEdgeTensors(
      new Set(this.renderedEdgeIdsToHide),
    );
    this.webglRendererThreejsService.render();

    if (!this.inPopup) {
      this.uiStateService.setDeepestExpandedGroupNodeIds(
        deepestExpandedGroupNodeIds,
        this.appService.getPaneIndexById(this.paneId),
      );
    }
  }

  private handleToggleExpandCollapse(
    node: ModelNode,
    all = false,
    expandOverride?: boolean,
  ) {
    if (
      node.nodeType !== NodeType.GROUP_NODE ||
      (node.nsChildrenIds || []).length === 0
    ) {
      return;
    }

    // Expand or collapse.
    this.sendExpandOrCollapseGroupNodeRequest(node, all, expandOverride);
  }

  private handleReLayoutGraphDone(
    rendererId: string,
    modelGraph: ModelGraph,
    selectedNodeId: string | undefined,
    forRestoringUiState?: boolean,
    rectToZoomFit?: Rect,
    forRestoringSnapshotAfterTogglingFlattenLayers?: boolean,
    targetDeepestGroupNodeIdsToExpand?: string[],
    triggerNavigationSync?: boolean,
  ) {
    console.warn('[Model Explorer startup] Received RELAYOUT_GRAPH_RESP', {
      paneId: this.paneId,
      rendererId,
      modelGraphId: modelGraph.id,
      collectionLabel: modelGraph.collectionLabel,
      nodeCount: modelGraph.nodes.length,
      selectedNodeId,
      targetDeepestGroupNodeIdsToExpand,
      forRestoringUiState,
      forRestoringSnapshotAfterTogglingFlattenLayers,
      triggerNavigationSync,
    });
    this.updateCurModelGraph(modelGraph);
    this.updateNodesAndEdgesToRender();

    this.renderGraph();
    this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
    this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
    this.webglRendererEdgeOverlaysService.updateOverlaysEdges();
    this.updateNodesStyles();
    this.renderDiffHighlights();
    this.webglRendererEdgeTensorsService.renderEdgeTensors(
      new Set(this.renderedEdgeIdsToHide),
    );
    if (rectToZoomFit) {
      const zoomFitFn = () => {
        this.webglRendererThreejsService.zoomFit(
          rectToZoomFit,
          1,
          200,
          false,
          // Don't cap the scale so we can fully zoom to the given rect.
          false,
        );
      };
      if (forRestoringSnapshotAfterTogglingFlattenLayers) {
        setTimeout(() => {
          zoomFitFn();
        });
      } else {
        zoomFitFn();
      }
    } else if (selectedNodeId !== NODE_ID_WITHOUT_ZOOMFIT) {
      this.webglRendererThreejsService.zoomFitOnNode(
        selectedNodeId,
        modelGraph,
        forRestoringUiState ? 0 : ZOOM_FIT_ON_NODE_DURATION,
      );
    }

    // Select node.
    if (this.selectedNodeId !== selectedNodeId) {
      this.handleSelectNode(selectedNodeId || '', triggerNavigationSync);
    }

    if (!this.inPopup) {
      this.uiStateService.setDeepestExpandedGroupNodeIds(
        targetDeepestGroupNodeIdsToExpand || [],
        this.appService.getPaneIndexById(this.paneId),
      );
    }

    if (this.relayoutDoneFn) {
      this.relayoutDoneFn();
      this.relayoutDoneFn = undefined;
    }
  }

  private handleCurNodeDataProviderResultsChanged(
    prevRun: NodeDataProviderRunData | undefined,
    curRun: NodeDataProviderRunData | undefined,
  ) {
    console.warn('[Model Explorer startup] Node data provider results changed', {
      paneId: this.paneId,
      rendererId: this.rendererId,
      modelGraphId: this.curModelGraph.id,
      collectionLabel: this.curModelGraph.collectionLabel,
      previousRunId: prevRun?.runId,
      previousRunName: prevRun?.runName,
      currentRunId: curRun?.runId,
      currentRunName: curRun?.runName,
    });
    const prevShowExpandedSummaryOnGroupNode =
      prevRun?.nodeDataProviderData?.[this.curModelGraph.id]
        ?.showExpandedSummaryOnGroupNode;
    const curShowExpandedSummaryOnGroupNode =
      curRun?.nodeDataProviderData?.[this.curModelGraph.id]
        ?.showExpandedSummaryOnGroupNode;

    // Relayout the graph if `showExpandedSummaryOnGroupNode` is changed
    // between previous run and current run.
    if (
      prevShowExpandedSummaryOnGroupNode !== curShowExpandedSummaryOnGroupNode
    ) {
      this.sendRelayoutGraphRequest(this.selectedNodeId);
    }
    // Re-render the graph without re-laying out if
    // `showExpandedSummaryOnGroupNode` is not changed.do {
    else {
      this.renderGraph();
      this.updateNodesStyles();
      this.renderDiffHighlights();
      this.webglRendererEdgeTensorsService.renderEdgeTensors(
        new Set(this.renderedEdgeIdsToHide),
      );
      this.webglRendererThreejsService.render();
    }
  }

  private handleLocateNodeDone(
    rendererId: string,
    modelGraph: ModelGraph,
    nodeId: string,
    deepestExpandedGroupNodeIds: string[],
    noNodeShake: boolean,
    select: boolean,
    skipRendering = false,
  ) {
    this.updateCurModelGraph(modelGraph);
    this.updateNodesAndEdgesToRender();
    if (select) {
      this.appService.selectNode(this.paneId, {
        nodeId,
        rendererId,
        isGroupNode: isGroupNode(this.curModelGraph.nodesById[nodeId]),
      });
    }

    this.webglRendererThreejsService.zoomFitOnNode(
      nodeId,
      modelGraph,
      ZOOM_FIT_ON_NODE_DURATION,
    );
    if (!skipRendering) {
      this.renderGraph();
      // This has to be placed before updateNodesStyles because it calculates data
      // needed to update nodes styles correctly.
      this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
      this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
      this.updateNodesStyles();
      this.renderDiffHighlights();
      this.webglRendererEdgeTensorsService.renderEdgeTensors(
        new Set(this.renderedEdgeIdsToHide),
      );
      this.webglRendererThreejsService.render();

      if (!this.inPopup) {
        this.uiStateService.setDeepestExpandedGroupNodeIds(
          deepestExpandedGroupNodeIds,
          this.appService.getPaneIndexById(this.paneId),
        );
      }
    }
    if (!noNodeShake) {
      setTimeout(() => {
        this.shakeNode(nodeId);
      }, 250);
    }
  }

  private sendExpandGroupNodeRequest(groupNodeId: string) {
    const groupNode = this.curModelGraph.nodesById[groupNodeId] as GroupNode;
    if (groupNode != null && !groupNode.expanded) {
      this.sendExpandOrCollapseGroupNodeRequest(groupNode, false, true);
    }
  }

  private sendExpandOrCollapseGroupNodeRequest(
    node: GroupNode | undefined,
    all = false,
    expandOverride?: boolean,
  ) {
    const busyRequestId = this.startBusyRequest();

    const req: ExpandOrCollapseGroupNodeRequest = {
      eventType: WorkerEventType.EXPAND_OR_COLLAPSE_GROUP_NODE_REQ,
      modelGraphId: this.curModelGraph.id,
      groupNodeId: node?.id,
      // node.expand will be updated in worker. Here we pass the current
      // state.
      expand: expandOverride == null ? !node?.expanded : expandOverride,
      showOnNodeItemTypes: this.curShowOnNodeItemTypes,
      nodeDataProviderRuns: this.curNodeDataProviderRuns,
      selectedNodeDataProviderRunId:
        this.nodeDataProviderExtensionService.getSelectedRunForModelGraph(
          this.paneId,
          this.curModelGraph,
        )?.runId,
      rendererId: this.rendererId,
      paneId: this.paneId,
      all,
      ts: Date.now(),
      busyRequestId,
      config: this.appService.config(),
      edgeTensorMode: this.isEdgeTensorMode(),
    };
    this.workerService.worker.postMessage(req);
  }

  private renderGraph(options?: RenderGraphOptions) {
    const useSvgTextRenderer =
      this.appService.config()?.svgTextRenderer === true &&
      !options?.forceDisableSvgTextRenderer;
    const extraMeshesToSkip: three.Object3D[] = [];
    if (options?.skipReRenderEdgeTexts) {
      const edgeTextsMesh = this.webglRendererEdgeTextsService.edgeTexts.mesh;
      if (edgeTextsMesh) {
        extraMeshesToSkip.push(edgeTextsMesh);
      }
    }
    if (options?.skipReRenderEdges) {
      const edgesMesh = this.edges.edgesMesh;
      if (edgesMesh) {
        extraMeshesToSkip.push(edgesMesh);
      }
      const arrowHeadsMesh = this.edges.arrowHeadsMesh;
      if (arrowHeadsMesh) {
        extraMeshesToSkip.push(arrowHeadsMesh);
      }
    }
    this.clearScene(extraMeshesToSkip, /* preserveSyncSelection= */ true);

    if (!options?.skipReRenderEdges) {
      this.renderEdges();
    }
    if (useSvgTextRenderer) {
      this.renderSvgTexts();
    } else {
      this.renderTexts();
    }

    const keys = getShowOnEdgeInputOutputMetadataKeys(this.curShowOnEdgeItem);
    if (!options?.skipReRenderEdgeTexts) {
      if (
        keys.outputMetadataKey != null ||
        keys.inputMetadataKey != null ||
        keys.sourceNodeAttrKey != null ||
        keys.targetNodeAttrKey != null
      ) {
        this.webglRendererEdgeTextsService.renderEdgeTexts({
          outputMetadataKey: keys.outputMetadataKey,
          inputMetadataKey: keys.inputMetadataKey,
          sourceNodeAttrKey: keys.sourceNodeAttrKey,
          targetNodeAttrKey: keys.targetNodeAttrKey,
        });
      }
    }

    if (!useSvgTextRenderer) {
      this.webglRendererAttrsTableService.renderAttrsTable();
    }
    this.renderNodes();
    this.webglRendererNdpService.renderNodeDataProviderDistributionBars();
    this.renderArtificialGroupBorders();
    this.webglRendererSearchResultsService.renderSearchResults();
    this.webglRendererSubgraphSelectionService.renderSubgraphSelectedNodeMarkers();
    this.updateNodeBgColorWhenFar();

    const animationId = ++this.graphAnimationSeq;
    this.activeGraphAnimationId = animationId;
    this.animateIntoPositions((t) => {
      this.updateAnimatinProgress(t, options);
      if (t >= 1 && this.activeGraphAnimationId === animationId) {
        this.activeGraphAnimationId = 0;
      }
    });
  }

  /**
   * Whether a `renderGraph()` animation is in progress. While it runs it
   * forwards progress to services such as diff markers, so they must not start
   * a second animation loop.
   */
  isGraphAnimationRunning(): boolean {
    return this.activeGraphAnimationId !== 0;
  }

  renderAll(options?: RenderGraphOptions) {
    this.savedUpdateNodeBgWhenFarProgress = -1;
    this.updateNodesAndEdgesToRender();
    this.webglRendererThreejsService.updateSceneBackground();
    this.renderGraph(options);
    // This has to be placed before updateNodesStyles because it calculates
    // data needed to update nodes styles correctly.
    this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
    this.webglRendererIdenticalLayerService.updateIdenticalLayerIndicators();
    this.updateNodesStyles(options);
    this.renderDiffHighlights();
    this.webglRendererEdgeTensorsService.invalidatePlacementCache();
    this.webglRendererEdgeTensorsService.renderEdgeTensors(
      new Set(this.renderedEdgeIdsToHide),
    );
    this.webglRendererThreejsService.render();
  }

  private renderNodes() {
    this.currentMinX = Number.POSITIVE_INFINITY;
    this.currentMinZ = Number.POSITIVE_INFINITY;
    this.currentMaxX = Number.NEGATIVE_INFINITY;
    this.currentMaxZ = Number.NEGATIVE_INFINITY;

    const numNodes = this.nodesToRender.length;

    const nodeBodyRectangles: RoundedRectangleData[] = [];
    const groupNodeIcons: LabelData[] = [];
    const groupNodeIconBgs: RoundedRectangleData[] = [];
    const subgraphIndicatorRectangles: RoundedRectangleData[] = [];
    const subgraphIndicatorIcons: LabelData[] = [];
    const opNodeBgColorInConfig =
      this.appService.theme() === 'light'
        ? this.appService.config()?.opNodeBgColorLightMode
        : this.appService.config()?.opNodeBgColorDarkMode;
    const opNodeBgColor = new THREE.Color(
      opNodeBgColorInConfig ??
        this.visualizerThemeService.getColor(
          ColorVariable.SURFACE_CONTAINER_LOWEST_COLOR,
        ),
    );
    const groupNodeIconBgColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
    );
    const groupNodePinToTopSeparatorColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.OUTLINE_VARIANT_COLOR),
    );
    const subgraphIndicatorBorderColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.PRIMARY_COLOR),
    );
    const subgraphIndicatorBgColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.SECONDARY_CONTAINER_COLOR,
      ),
    );
    for (let i = 0; i < numNodes; i++) {
      const node = this.nodesToRender[i].node;
      const nodeIndex = this.nodesToRender[i].index;
      const x = this.getNodeX(node);
      const y = this.getNodeY(node);
      const width = this.getNodeWidth(node);
      const height = this.getNodeHeight(node);
      const isGroup = isGroupNode(node);
      let borderWidth = NODE_BORDER_WIDTH;
      let bgColor = isGroup ? this.getGroupNodeBgColor(node) : opNodeBgColor;
      let borderColor = isGroup
        ? this.getGroupNodeBorderColor(node)
        : new THREE.Color(
            this.visualizerThemeService.getColor(ColorVariable.OUTLINE_COLOR),
          );
      if (isOpNode(node) && node.style) {
        if (node.style.backgroundColor) {
          bgColor = new THREE.Color(node.style.backgroundColor);
        }
        if (node.style.borderColor) {
          borderColor = new THREE.Color(node.style.borderColor);
        }
        if (node.style.borderWidth) {
          borderWidth = node.style.borderWidth;
        }
      }
      let groupNodeIconColor = isGroupNode(node)
        ? this.getGroupNodeTextColor(
            node,
            ColorVariable.ON_SURFACE_VARIANT_COLOR,
          )
        : new THREE.Color(
            this.visualizerThemeService.getColor(
              ColorVariable.ON_SURFACE_VARIANT_COLOR,
            ),
          );

      // Node styler.
      for (const rule of this.curProcessedNodeStylerRules) {
        if (
          matchNodeForQueries(
            node,
            rule.queries,
            this.curModelGraph,
            this.appService.config(),
          )
        ) {
          const nodeStylerBgColor = getNodeStyleValue(
            rule,
            NodeStyleId.NODE_BG_COLOR,
          );
          if (nodeStylerBgColor !== '') {
            bgColor = new THREE.Color(nodeStylerBgColor);
          }
          const nodeBorderColor = getNodeStyleValue(
            rule,
            NodeStyleId.NODE_BORDER_COLOR,
          );
          if (nodeBorderColor !== '') {
            borderColor = new THREE.Color(nodeBorderColor);
          }
          const textColor = getNodeStyleValue(
            rule,
            NodeStyleId.NODE_TEXT_COLOR,
          );
          if (textColor !== '') {
            groupNodeIconColor = new THREE.Color(textColor);
          }
          break;
        }
      }

      let isRounded = true;
      if (isGroupNode(node) && node.sectionContainer) {
        isRounded = false;
      }
      nodeBodyRectangles.push({
        id: node.id,
        index: nodeBodyRectangles.length,
        bound: {
          x: x + width / 2,
          y: y + height / 2,
          width,
          height,
        },
        yOffset: WEBGL_ELEMENT_Y_FACTOR * nodeIndex,
        isRounded,
        borderColor,
        bgColor,
        borderWidth,
        opacity: 1,
        changeColorWhenFar:
          (isOpNode(node) || !node.expanded) &&
          // Don't change color when the node has non-original bg color.
          bgColor.r === opNodeBgColor.r &&
          bgColor.g === opNodeBgColor.g &&
          bgColor.b === opNodeBgColor.b,
      });

      // Render separator between the pinned node and the rest of the nodes.
      if (isGroupNode(node) && node.expanded && node.pinToTopOpNode) {
        nodeBodyRectangles.push({
          id: `${node.id}_pin_to_top_separator`,
          index: nodeBodyRectangles.length,
          bound: {
            x: x + width / 2,
            y:
              (node.pinToTopOpNode.globalY || 0) +
              (node.pinToTopOpNode.height || 0) / 2 +
              12.5,
            width: width - LAYOUT_MARGIN_X * 2,
            height: 1,
          },
          yOffset: WEBGL_ELEMENT_Y_FACTOR * nodeIndex + 0.1,
          isRounded: true,
          borderColor: groupNodePinToTopSeparatorColor,
          bgColor: groupNodePinToTopSeparatorColor,
          borderWidth: 1,
          opacity: 1,
        });
      }

      // Render separator between the pinned node and the rest of the nodes.
      if (isGroupNode(node) && node.expanded && node.pinToBottomOpNode) {
        nodeBodyRectangles.push({
          id: `${node.id}_pin_to_bottom_separator`,
          index: nodeBodyRectangles.length,
          bound: {
            x: x + width / 2,
            y:
              (node.pinToBottomOpNode.globalY || 0) -
              (node.pinToBottomOpNode.height || 0) / 2 -
              12.5,
            width: width - LAYOUT_MARGIN_X * 2,
            height: 1,
          },
          yOffset: WEBGL_ELEMENT_Y_FACTOR * nodeIndex + 0.1,
          isRounded: true,
          borderColor: groupNodePinToTopSeparatorColor,
          bgColor: groupNodePinToTopSeparatorColor,
          borderWidth: 1,
          opacity: 1,
        });
      }

      // Subgraph indicators.
      if (isOpNode(node) && node.subgraphIds) {
        const indicatorWidth = SUBGRAPH_INDICATOR_SIZE;
        const indicatorHeight = SUBGRAPH_INDICATOR_SIZE;
        subgraphIndicatorRectangles.push({
          id: `${node.id}`,
          index: subgraphIndicatorRectangles.length,
          bound: {
            x:
              this.getNodeX(node) +
              this.getNodeWidth(node) +
              2 +
              indicatorWidth / 2,
            y: this.getNodeY(node) + indicatorHeight / 2,
            width: indicatorWidth,
            height: indicatorHeight,
          },
          yOffset:
            WEBGL_ELEMENT_Y_FACTOR * this.nodesToRenderMap[node.id].index,
          isRounded: true,
          borderColor: subgraphIndicatorBorderColor,
          bgColor: subgraphIndicatorBgColor,
          borderWidth: 1,
          opacity: 1,
        });
        subgraphIndicatorIcons.push({
          id: node.id,
          nodeId: node.id,
          // subdirectory_arrow_right
          label: '0xe5da',
          height: 28,
          hAlign: 'center',
          vAlign: 'center',
          weight: FontWeight.ICONS,
          color: subgraphIndicatorBorderColor,
          x:
            this.getNodeX(node) +
            this.getNodeWidth(node) +
            2 +
            indicatorWidth / 2 +
            1,
          y:
            this.nodesToRenderMap[node.id].index * WEBGL_ELEMENT_Y_FACTOR +
            SUBGRAPH_INDICATOR_LABEL_Y_OFFSET,
          z: this.getNodeY(node) + indicatorHeight / 2 + 16,
          treatLabelAsAWhole: true,
        });
      }

      // Group node label icons.
      if (isGroupNode(node)) {
        // Get current node label width.
        const scale =
          getNodeLabelHeight(node, this.appService.config()) /
          this.texts.getFontSize();
        const {minX, maxX} = this.getNodeLabelSizes(node);
        const labelWidth = (maxX - minX) * scale;
        const labelLeft = x + width / 2 - labelWidth / 2;
        const labelRight = x + width / 2 + labelWidth / 2;

        // Expand icon.
        const iconZ = y + this.getNodeLabelRelativeY(node) + 18.5;
        let leftIconX = 0;
        let rightIconX = 0;
        if (this.appService.config()?.maxNodeLabelWidth) {
          leftIconX = x + 12;
          rightIconX = x + width - 12;
        } else {
          leftIconX = node.expanded
            ? labelLeft - 13
            : (x + labelLeft + 1) / 2 + 1;
          rightIconX = node.expanded
            ? labelRight + 12
            : (x + width + labelRight - 1) / 2 - 1;
        }
        groupNodeIcons.push({
          id: node.id,
          nodeId: node.id,
          // unfold_more / unfold_less
          label: node.expanded ? '0xe5d6' : '0xe5d7',
          height: 32,
          hAlign: 'center',
          vAlign: 'center',
          weight: FontWeight.ICONS,
          color: groupNodeIconColor,
          x: leftIconX,
          y: WEBGL_ELEMENT_Y_FACTOR * nodeIndex + NODE_LABEL_Y_OFFSET,
          z: iconZ,
          treatLabelAsAWhole: true,
        });
        // Overflow icon.
        groupNodeIcons.push({
          id: node.id,
          nodeId: node.id,
          // more_vert
          label: '0xe5d4',
          height: 32,
          hAlign: 'center',
          vAlign: 'center',
          weight: FontWeight.ICONS,
          color: groupNodeIconColor,
          x: rightIconX,
          y: WEBGL_ELEMENT_Y_FACTOR * nodeIndex + NODE_LABEL_Y_OFFSET,
          z: iconZ,
          treatLabelAsAWhole: true,
        });

        const iconBgY = y + this.getNodeLabelRelativeY(node) - 1;
        groupNodeIconBgs.push({
          id: this.getGroupNodeLabelSeparatorId(node.id, 'left'),
          nodeId: node.id,
          index: groupNodeIconBgs.length,
          bound: {
            x: leftIconX,
            y: iconBgY,
            width: 16,
            height: 16,
          },
          yOffset:
            WEBGL_ELEMENT_Y_FACTOR * nodeIndex + GROUP_NODE_ICON_BG_OFFSET,
          isRounded: true,
          borderColor: {r: 1, g: 1, b: 1},
          bgColor: groupNodeIconBgColor,
          borderWidth: 0,
          opacity: 0,
        });
        groupNodeIconBgs.push({
          id: this.getGroupNodeLabelSeparatorId(node.id, 'right'),
          nodeId: node.id,
          index: groupNodeIconBgs.length,
          bound: {
            x: rightIconX,
            y: iconBgY,
            width: 16,
            height: 16,
          },
          yOffset:
            WEBGL_ELEMENT_Y_FACTOR * nodeIndex + GROUP_NODE_ICON_BG_OFFSET,
          isRounded: true,
          borderColor: {r: 1, g: 1, b: 1},
          bgColor: groupNodeIconBgColor,
          borderWidth: 0,
          opacity: 0,
        });
      }

      // Update graph's range.
      this.currentMinX = Math.min(this.currentMinX, x);
      this.currentMaxX = Math.max(this.currentMaxX, x + width);
      this.currentMinZ = Math.min(this.currentMinZ, y);
      this.currentMaxZ = Math.max(this.currentMaxZ, y + height);
    }
    this.nodeBodies.generateMesh(nodeBodyRectangles, true);
    this.webglRendererThreejsService.addToScene(this.nodeBodies.mesh);
    this.webglRendererThreejsService.addToScene(
      this.nodeBodies.meshForRayCasting,
    );
    this.groupNodeIcons.generateMesh(groupNodeIcons);
    this.webglRendererThreejsService.addToScene(this.groupNodeIcons.mesh);
    this.groupNodeIconBgs.generateMesh(groupNodeIconBgs, true);
    this.webglRendererThreejsService.addToScene(this.groupNodeIconBgs.mesh);
    this.webglRendererThreejsService.addToScene(
      this.groupNodeIconBgs.meshForRayCasting,
    );
    this.subgraphIndicatorBgs.generateMesh(subgraphIndicatorRectangles, true);
    this.webglRendererThreejsService.addToScene(this.subgraphIndicatorBgs.mesh);
    this.subgraphIndicatorIcons.generateMesh(subgraphIndicatorIcons);
    this.webglRendererThreejsService.addToScene(
      this.subgraphIndicatorIcons.mesh,
    );
  }

  private renderEdges() {
    this.renderedEdgeIdsToHide = [];

    if (this.edgesToRender.length > 0) {
      // Add the edges that go out of the layer to the edges to render list
      // if the option is on.
      if (this.appService.config()?.showOpNodeOutOfLayerEdgesWithoutSelecting) {
        for (const {node} of this.nodesToRender) {
          if (isOpNode(node) && node.nsParentId) {
            const {
              overlayEdges: incomingOverlayEdges,
              renderedEdges: incomingRenderedEdges,
            } =
              this.webglRendererIoHighlightService.getHighlightedIncomingNodesAndEdges(
                this.curHiddenInputOpNodeIds,
                node,
                {
                  ignoreEdgesWithinSameNamespace: true,
                  reuseRenderedEdgeCurvePoints: true,
                },
              );
            if (incomingOverlayEdges.length > 0) {
              this.renderedEdgeIdsToHide.push(
                ...incomingRenderedEdges.map((edge) => edge.id),
              );
              for (const edge of incomingOverlayEdges) {
                this.edgesToRender.push({
                  edge,
                  // make sure to pick a number less than 95 which is used for
                  // rendering io highlight edges.
                  index: 92 / WEBGL_ELEMENT_Y_FACTOR,
                });
              }
            }

            const {
              overlayEdges: outgoingOverlayEdges,
              renderedEdges: outgoingRenderedEdges,
            } =
              this.webglRendererIoHighlightService.getHighlightedOutgoingNodesAndEdges(
                this.curHiddenOutputIds,
                node,
                {
                  ignoreEdgesWithinSameNamespace: true,
                  reuseRenderedEdgeCurvePoints: true,
                },
              );
            if (outgoingOverlayEdges.length > 0) {
              this.renderedEdgeIdsToHide.push(
                ...outgoingRenderedEdges.map((edge) => edge.id),
              );
              for (const edge of outgoingOverlayEdges) {
                this.edgesToRender.push({
                  edge,
                  // make sure to pick a number less than 95 which is used for
                  // rendering io highlight edges.
                  index: 92 / WEBGL_ELEMENT_Y_FACTOR,
                });
              }
            }
          }
        }
      }
      const edgeColorInConfig =
        this.appService.theme() === 'light'
          ? this.appService.config()?.edgeColor
          : this.appService.config()?.edgeColorDarkMode;
      this.edges.generateMesh(
        new THREE.Color(
          edgeColorInConfig ??
            this.visualizerThemeService.getColor(ColorVariable.EDGE_COLOR),
        ),
        this.edgesToRender,
        this.curModelGraph,
      );
      this.webglRendererThreejsService.addToScene(this.edges.edgesMesh);
      this.webglRendererThreejsService.addToScene(this.edges.arrowHeadsMesh);
    }
  }

  renderSvgTexts(clearAllFirst = false) {
    this.svgTextRendererService.render(
      this.svgZoomTarget.nativeElement,
      clearAllFirst,
    );
  }

  private setSvgTextsVisible(visible: boolean) {
    this.svgTextRendererService.setTextsVisible(
      this.svgZoomTarget.nativeElement,
      visible,
    );
  }

  private setSvgTextsOpacity(nodeIds: string[], opacity: number) {
    this.svgTextRendererService.setTextsOpacity(
      this.svgZoomTarget.nativeElement,
      nodeIds,
      opacity,
    );
  }

  private restoreSvgTextsOpacity() {
    this.svgTextRendererService.restoreTextsOpacity(
      this.svgZoomTarget.nativeElement,
    );
  }

  private updateSvgTextsColor(nodeIds: string[], color: string) {
    this.svgTextRendererService.updateColorInNode(
      this.svgZoomTarget.nativeElement,
      nodeIds,
      color,
    );
  }

  private restoreSvgTextsColors() {
    this.svgTextRendererService.restoreColors(this.svgZoomTarget.nativeElement);
  }

  private renderTexts() {
    const labels: LabelData[] = [];
    // Node labels.
    for (const {node, index} of this.nodesToRender) {
      // Color.
      const color = this.getNodeLabelColor(node);

      // Font size.
      const labelHeight = getNodeLabelHeight(node, this.appService.config());
      let lines: string[] = [];
      const config = this.appService.config();
      if (config?.maxNodeLabelWidth) {
        lines = wrapLabel(
          this.getNodeLabel(node),
          config.maxNodeLabelWidth,
          labelHeight,
          !isOpNode(node),
        );
      } else {
        lines = splitLabel(this.getNodeLabel(node));
      }

      for (let i = 0; i < lines.length; i++) {
        const curLineLabel = lines[i];
        labels.push({
          id: `${node.id}_label_line${i}`,
          nodeId: node.id,
          label: curLineLabel,
          height: labelHeight,
          hAlign: 'center',
          vAlign: 'center',
          weight: isOpNode(node) ? FontWeight.MEDIUM : FontWeight.BOLD,
          x: this.getNodeX(node) + this.getNodeWidth(node) / 2,
          y: index * WEBGL_ELEMENT_Y_FACTOR + NODE_LABEL_Y_OFFSET,
          z:
            this.getNodeY(node) +
            this.getNodeLabelRelativeY(node) +
            getNodeLabelLineHeight(node, this.appService.config()) * i,
          color,
        });
      }
    }
    this.texts.generateMesh(labels);
    this.webglRendererThreejsService.addToScene(this.texts.mesh);
  }

  private renderArtificialGroupBorders() {
    const rectangles: RoundedRectangleData[] = [];
    const artificialGroupBorderColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.ARTIFICIAL_GROUPS_BORDER_COLOR,
      ),
    );
    for (const nodeId of this.curModelGraph.artificialGroupNodeIds || []) {
      if (!this.isNodeRendered(nodeId)) {
        continue;
      }

      const node = this.curModelGraph.nodesById[nodeId];
      const nodeIndex = this.nodesToRenderMap[nodeId].index;
      const x = this.getNodeX(node) - 1;
      const y = this.getNodeY(node) - 1;
      const width = this.getNodeWidth(node) + 2;
      const height = this.getNodeHeight(node) + 2;
      rectangles.push({
        id: nodeId,
        index: rectangles.length,
        bound: {
          x: x + width / 2,
          y: y + height / 2,
          width,
          height,
        },
        yOffset:
          WEBGL_ELEMENT_Y_FACTOR * nodeIndex +
          ARTIFICIAL_GROUP_NODE_BORDER_Y_OFFSET,
        isRounded: false,
        borderColor: {r: 1, g: 1, b: 1},
        bgColor: artificialGroupBorderColor,
        borderWidth: 0,
        opacity: 1,
      });
    }
    this.artificialGroupBorders.generateMesh(rectangles, false, false, true);
    this.webglRendererThreejsService.addToScene(
      this.artificialGroupBorders.mesh,
    );
  }

  private updateAnimatinProgress(t: number, options?: RenderGraphOptions) {
    this.nodeBodies.updateAnimationProgress(t);
    this.groupNodeIcons.updateAnimationProgress(t);
    this.groupNodeIconBgs.updateAnimationProgress(t);
    this.subgraphIndicatorBgs.updateAnimationProgress(t);
    this.subgraphIndicatorIcons.updateAnimationProgress(t);
    this.texts.updateAnimationProgress(t);
    if (!options?.skipReRenderEdgeTexts) {
      this.webglRendererEdgeTextsService.updateAnimationProgress(t);
    }
    this.webglRendererAttrsTableService.updateAnimationProgress(t);
    this.webglRendererNdpService.updateAnimationProgress(t);
    this.artificialGroupBorders.updateAnimationProgress(t);
    if (!options?.skipReRenderEdges) {
      this.edges.updateAnimationProgress(t);
    }
    this.webglRendererEdgeTensorsService.updateAnimationProgress(t);
    this.webglRendererDiffMarkersService.updateAnimationProgress(t);
  }

  private handleMouseMove(event: MouseEvent) {
    // Ignore when dragging out an area.
    if (this.draggingArea) {
      return;
    }

    const canvas = this.canvas.nativeElement;
    this.mousePos.x = (event.offsetX / canvas.offsetWidth) * 2 - 1;
    this.mousePos.y = -(event.offsetY / canvas.offsetHeight) * 2 + 1;
    this.webglRendererThreejsService.raycaster.setFromCamera(
      this.mousePos,
      this.webglRendererThreejsService.camera,
    );

    // Intersect with node.
    this.nodeBodies.raycast(
      this.webglRendererThreejsService.raycaster,
      (recId) => {
        this.setHoveredNodeId(recId);
        this.updateNodesStyles();
        this.webglRendererThreejsService.render();
      },
    );

    // Intersect with group node icons.
    this.groupNodeIconBgs.raycast(
      this.webglRendererThreejsService.raycaster,
      (recId, rectangle) => {
        this.hoveredGroupNodeIconId = recId;
        this.nodeIdForHoveredGroupNodeIcon = rectangle?.nodeId || '';
        this.updateNodesStyles();
        this.handleHoveredGroupNodeIconChanged(rectangle);
        this.webglRendererThreejsService.render();
      },
      false,
    );

    // Intersect with io picker.
    this.webglRendererIoHighlightService.ioPickerBgs.raycast(
      this.webglRendererThreejsService.raycaster,
      (recId, rectangle) => {
        this.hoveredIoPickerId = recId;
        this.handleHoveredIoPickerChanged(rectangle);
      },
    );

    // Intersect with subgraph indicator.
    this.subgraphIndicatorBgs.raycast(
      this.webglRendererThreejsService.raycaster,
      (recId, rectangle) => {
        this.hoveredSubgraphIndicatorId = recId;
        this.handleHoveredSubgraphIndicatorChanged(rectangle);
      },
    );

    // Intersect with edge tensor badges (5th raycast target; skipped when LOD hidden).
    this.webglRendererEdgeTensorsService.raycast(
      this.webglRendererThreejsService.raycaster,
      (badgeEntry) => {
        this.handleHoveredTensorBadgeChanged(badgeEntry);
      },
    );

    // Intersect with v2 diff corner markers (non-blocking hover tooltip only).
    this.webglRendererDiffMarkersService.raycast(
      this.webglRendererThreejsService.raycaster,
      (markerInfo) => {
        this.handleHoveredDiffMarkerChanged(markerInfo);
      },
    );
  }

  private handleHoveredDiffMarkerChanged(markerInfo?: RenderedDiffMarkerInfo) {
    this.diffMarkerTop = -1000;
    this.diffMarkerLeft = -1000;
    this.diffMarkerWidth = 0;
    this.diffMarkerHeight = 0;
    this.diffMarkerTooltip = '';

    if (markerInfo) {
      const {x, y} = this.webglRendererThreejsService.convertScenePosToScreen(
        markerInfo.bound.x - markerInfo.bound.width / 2,
        markerInfo.bound.y - markerInfo.bound.height / 2,
      );
      const {x: right, y: bottom} =
        this.webglRendererThreejsService.convertScenePosToScreen(
          markerInfo.bound.x + markerInfo.bound.width / 2,
          markerInfo.bound.y + markerInfo.bound.height / 2,
        );
      this.diffMarkerTop = y;
      this.diffMarkerLeft = x;
      this.diffMarkerWidth = right - x;
      this.diffMarkerHeight = bottom - y;
      this.diffMarkerTooltip = markerInfo.tooltip;
      this.changeDetectorRef.detectChanges();
      this.diffMarkerMatTooltip?.show();
      return;
    }
    this.diffMarkerMatTooltip?.hide();
    this.changeDetectorRef.detectChanges();
  }

  private handleHoveredTensorBadgeChanged(
    badgeEntry?: RenderedTensorBadgeEntry,
  ) {
    this.tensorBadgeTop = -1000;
    this.tensorBadgeLeft = -1000;
    this.tensorBadgeWidth = 0;
    this.tensorBadgeHeight = 0;
    this.tensorBadgeTooltip = '';

    if (badgeEntry && badgeEntry.tooltip !== '' && !this.tensorPickerOpen) {
      const {x, y} = this.webglRendererThreejsService.convertScenePosToScreen(
        badgeEntry.center.x - badgeEntry.width / 2,
        badgeEntry.center.y - badgeEntry.height / 2,
      );
      const {x: right, y: bottom} =
        this.webglRendererThreejsService.convertScenePosToScreen(
          badgeEntry.center.x + badgeEntry.width / 2,
          badgeEntry.center.y + badgeEntry.height / 2,
        );
      this.tensorBadgeTop = y;
      this.tensorBadgeLeft = x;
      this.tensorBadgeWidth = right - x;
      this.tensorBadgeHeight = bottom - y;
      this.tensorBadgeTooltip = badgeEntry.tooltip;
      this.tensorBadgeTooltipPosition =
        badgeEntry.source === 'terminal' ? 'below' : 'above';
      this.changeDetectorRef.detectChanges();
      this.tensorBadgeMatTooltip?.show();
      return;
    }
    this.tensorBadgeMatTooltip?.hide();
    this.changeDetectorRef.detectChanges();
  }

  private handleHoveredIoPickerChanged(rectangle: RoundedRectangleData) {
    this.ioPickerTop = -1000;
    this.ioPickerLeft = -1000;
    this.ioPickerTooltip = '';
    const isInput = this.hoveredIoPickerId.endsWith('input');

    if (this.hoveredIoPickerId !== '') {
      const {x, y} = this.webglRendererThreejsService.convertScenePosToScreen(
        rectangle.bound.x - rectangle.bound.width / 2,
        rectangle.bound.y - rectangle.bound.height / 2,
      );
      const {x: right, y: bottom} =
        this.webglRendererThreejsService.convertScenePosToScreen(
          rectangle.bound.x + rectangle.bound.width / 2,
          rectangle.bound.y + rectangle.bound.height / 2,
        );
      this.ioPickerTop = y;
      this.ioPickerLeft = x;
      this.ioPickerWidth = right - x;
      this.ioPickerHeight = bottom - y;
      this.ioPickerTooltip = `Click to reveal ${
        isInput ? 'input' : 'output'
      } node(s)`;
    }
    this.changeDetectorRef.detectChanges();
  }

  private handleHoveredSubgraphIndicatorChanged(
    rectangle: RoundedRectangleData,
  ) {
    this.subgraphIndicatorTop = -1000;
    this.subgraphIndicatorLeft = -1000;

    if (this.hoveredSubgraphIndicatorId !== '') {
      const {x, y} = this.webglRendererThreejsService.convertScenePosToScreen(
        rectangle.bound.x - rectangle.bound.width / 2,
        rectangle.bound.y - rectangle.bound.height / 2,
      );
      const {x: right, y: bottom} =
        this.webglRendererThreejsService.convertScenePosToScreen(
          rectangle.bound.x + rectangle.bound.width / 2,
          rectangle.bound.y + rectangle.bound.height / 2,
        );
      this.subgraphIndicatorTop = y;
      this.subgraphIndicatorLeft = x;
      this.subgraphIndicatorWidth = right - x;
      this.subgraphIndicatorHeight = bottom - y;
    }
    this.changeDetectorRef.detectChanges();
  }

  private updateNodesStyles(options?: RenderGraphOptions) {
    const useSvgTextRenderer =
      this.appService.config()?.svgTextRenderer === true &&
      !options?.forceDisableSvgTextRenderer;
    let selectedNodeIdChanged = false;
    if (this.selectedNodeId !== this.updateNodesStylesSavedSelectedNodeId) {
      this.updateNodesStylesSavedSelectedNodeId = this.selectedNodeId;
      selectedNodeIdChanged = true;
    }

    let ioTracingDataChanged = false;
    if (
      this.webglRendererIoTracingService.curIoTracingData !==
      this.updateNodesStylesSavedIoTracingData
    ) {
      this.updateNodesStylesSavedIoTracingData =
        this.webglRendererIoTracingService.curIoTracingData;
      ioTracingDataChanged = true;
    }

    this.nodeBodies.restoreBorderColors();
    this.nodeBodies.restoreBgColors();
    this.nodeBodies.restoreBorderWidths();
    this.nodeBodies.restoreOpacities();
    this.groupNodeIconBgs.restoreOpacities();
    if (useSvgTextRenderer) {
      this.restoreSvgTextsOpacity();
      this.restoreSvgTextsColors();
    } else {
      this.texts.restoreOpacities();
      this.texts.restoreColors();
    }
    this.webglRendererEdgeTextsService.edgeTexts.restoreOpacities();
    this.groupNodeIcons.restoreOpacities();
    this.webglRendererAttrsTableService.attrsTableTexts.restoreOpacities();
    if (selectedNodeIdChanged || ioTracingDataChanged) {
      this.edges.restoreColors();
      this.webglRendererIdenticalLayerService.restoreOpacity();
    }
    this.edges.restoreYOffsets();

    const node = this.curModelGraph.nodesById[this.selectedNodeId];

    // Identical groups.
    if (node != null && isGroupNode(node)) {
      const selectedIdenticalGroupIndex = node.identicalGroupIndex;
      if (selectedIdenticalGroupIndex != null) {
        const identicalGroupNodeIds: string[] = this.nodesToRender
          .filter(
            ({node: curNode}) =>
              isGroupNode(curNode) &&
              curNode.identicalGroupIndex === selectedIdenticalGroupIndex,
          )
          .map(({node}) => node.id);
        const identicalGroupBgColor = new THREE.Color(
          this.visualizerThemeService.getColor(
            ColorVariable.IDENTICAL_GROUP_BG_COLOR,
          ),
        );
        this.nodeBodies.updateBgColor(
          identicalGroupNodeIds,
          identicalGroupBgColor,
        );
      }
    }

    // Border and bg color for hover/select.
    //
    // Hover.
    const hoveredNode = this.curModelGraph.nodesById[this.hoveredNodeId];
    let hoveredNodeBorderColor = new THREE.Color(
      isGroupNode(hoveredNode)
        ? this.visualizerThemeService.getColor(ColorVariable.OUTLINE_COLOR)
        : this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
    );
    if (isOpNode(hoveredNode) && hoveredNode.style?.hoveredBorderColor) {
      hoveredNodeBorderColor = new THREE.Color(
        hoveredNode.style.hoveredBorderColor,
      );
    }
    this.nodeBodies.updateBorderColor(
      [this.hoveredNodeId],
      hoveredNodeBorderColor,
    );
    // Selected.
    if (this.selectedNodeId && node != null) {
      this.nodeBodies.updateBorderColor(
        [this.selectedNodeId],
        new THREE.Color(
          this.visualizerThemeService.getColor(ColorVariable.PRIMARY_COLOR),
        ),
      );
      this.nodeBodies.updateBorderWidth(
        [this.selectedNodeId],
        SELECTED_NODE_BORDER_WIDTH,
      );
      if (!isOpNode(node)) {
        this.nodeBodies.updateBgColor(
          [this.selectedNodeId],
          new THREE.Color(
            this.visualizerThemeService.getColor(
              ColorVariable.SECONDARY_CONTAINER_COLOR,
            ),
          ),
        );
      } else {
        // For op nodes, only update the ones whose bg color is unchanged (i.e.
        // still the original bg color).
        const opNodeBgColorInConfig =
          this.appService.theme() === 'light'
            ? this.appService.config()?.opNodeBgColorLightMode
            : this.appService.config()?.opNodeBgColorDarkMode;
        this.nodeBodies.updateBgColor(
          [this.selectedNodeId],
          new THREE.Color(
            this.visualizerThemeService.getColor(
              ColorVariable.SECONDARY_CONTAINER_COLOR,
            ),
          ),
          new THREE.Color(
            opNodeBgColorInConfig ??
              this.visualizerThemeService.getColor(
                ColorVariable.SURFACE_CONTAINER_LOWEST_COLOR,
              ),
          ),
        );
      }
    }

    // Group node icon.
    this.groupNodeIconBgs.updateOpacity([this.hoveredGroupNodeIconId], 0.1);

    // IO highlights.
    const highlightedIncomingNodeIds = Object.keys(
      this.webglRendererIoHighlightService.inputsByHighlightedNode,
    );
    if (highlightedIncomingNodeIds.length > 0) {
      this.nodeBodies.updateBorderColor(
        highlightedIncomingNodeIds,
        new THREE.Color(
          this.visualizerThemeService.getColor(
            ColorVariable.INCOMING_EDGE_COLOR,
          ),
        ),
      );
      for (const nodeId of highlightedIncomingNodeIds) {
        this.nodeBodies.updateBorderWidth([nodeId], IO_HIGHLIGHT_BORDER_WIDTH);
      }
    }
    const highlightedOutgoingNodeIds = Object.keys(
      this.webglRendererIoHighlightService.outputsByHighlightedNode,
    );
    if (highlightedOutgoingNodeIds.length > 0) {
      this.nodeBodies.updateBorderColor(
        highlightedOutgoingNodeIds,
        new THREE.Color(
          this.visualizerThemeService.getColor(
            ColorVariable.OUTGOING_EDGE_COLOR,
          ),
        ),
      );
      for (const nodeId of highlightedOutgoingNodeIds) {
        this.nodeBodies.updateBorderWidth([nodeId], IO_HIGHLIGHT_BORDER_WIDTH);
      }
    }
    // Co-selected 1:N / N:1 sync siblings (Mapping v2 default styling, leaving
    // I/O edge arrows, primary selection, NDP fills, and custom op bgs intact).
    this.applyCoSelectedSyncNodeStyles();
    // Hide all rendered edges to better shown highlighted edges.
    const ids = [
      ...this.webglRendererIoHighlightService.inputsRenderedEdges,
      ...this.webglRendererIoHighlightService.outputsRenderedEdges,
    ].map((edge) => edge.id);
    ids.push(...this.renderedEdgeIdsToHide);
    this.edges.updateYOffsets(ids, 1000);

    // Node data provider.
    //
    const nodeDataProviderResults =
      this.webglRendererNdpService.curNodeDataProviderResults() || {};
    // Update op node bg color.
    for (const nodeId of Object.keys(nodeDataProviderResults)) {
      if (!this.isNodeRendered(nodeId)) {
        continue;
      }
      if (!isOpNode(this.curModelGraph.nodesById[nodeId])) {
        continue;
      }
      const bgColor = nodeDataProviderResults[nodeId].bgColor;
      if (bgColor && bgColor !== 'transparent') {
        this.nodeBodies.updateBgColor([nodeId], new THREE.Color(bgColor));
      }
      const textColor = nodeDataProviderResults[nodeId].textColor;
      if (textColor) {
        if (useSvgTextRenderer) {
          this.updateSvgTextsColor([nodeId], textColor);
        } else {
          this.texts.updateColorInNode([nodeId], new THREE.Color(textColor));
        }
      }
    }

    // Tracing.
    if (this.webglRendererIoTracingService.curIoTracingData != null) {
      const nodeIds = Object.keys(this.curModelGraph.nodesById).filter(
        (id) =>
          !this.webglRendererIoTracingService.curIoTracingData!.visibleNodeIds.has(
            id,
          ) && this.isNodeRendered(id),
      );
      this.nodeBodies.updateOpacity(nodeIds, 0.2);
      if (useSvgTextRenderer) {
        this.setSvgTextsOpacity(nodeIds, 0.3);
      } else {
        this.texts.updateOpacityInNode(nodeIds, 0.3);
      }
      this.groupNodeIcons.updateOpacityInNode(nodeIds, 0.3);
      this.webglRendererAttrsTableService.attrsTableTexts.updateOpacityInNode(
        nodeIds,
        0.3,
      );
      this.webglRendererEdgeTextsService.edgeTexts.updateOpacityInNode(
        nodeIds,
        0.3,
      );
      this.webglRendererIdenticalLayerService.updateOpacity(nodeIds, 0.3);

      const edgeIdsToDim = this.edgesToRender
        .filter(
          ({edge}) =>
            !this.webglRendererIoTracingService.curIoTracingData!.visibleNodeIds.has(
              edge.fromNodeId,
            ) ||
            !this.webglRendererIoTracingService.curIoTracingData!.visibleNodeIds.has(
              edge.toNodeId,
            ),
        )
        .map(({edge}) => edge.id);
      this.edges.updateColors(
        edgeIdsToDim,
        new THREE.Color(
          this.visualizerThemeService.getColor(ColorVariable.EDGE_DIMMED_COLOR),
        ),
      );
    }
  }

  private shakeNode(nodeId: string) {
    if (this.appService.testMode) {
      return;
    }

    // Animate
    const startTs = Date.now();
    const node = this.curModelGraph.nodesById[nodeId];
    const animate = () => {
      const elapsed = Date.now() - startTs;
      let t = Math.min(1, elapsed / 1100);

      // ease in out sine.
      t = -(Math.cos(Math.PI * t) - 1) / 2;

      const nodeWidth = this.getNodeWidth(node);
      const angle =
        Math.sin(t * Math.PI * 9 /* Number of shakes */) *
        ((Math.atan((MAX_SHAKE_DISTANCE / nodeWidth) * 2) / Math.PI) *
          180); /* Max shake angle in degree */
      this.nodeBodies.updateAngle(nodeId, angle);
      this.webglRendererSearchResultsService.searchResultsHighlightBorders.updateAngle(
        nodeId,
        angle,
      );
      this.webglRendererThreejsService.render();

      if (t >= 1) {
        this.nodeBodies.updateAngle(nodeId, 0);
        this.webglRendererSearchResultsService.searchResultsHighlightBorders.updateAngle(
          nodeId,
          0,
        );
        this.webglRendererThreejsService.render();
        return;
      }

      requestAnimationFrame(animate);
    };
    animate();
  }

  private clearScene(
    extraMeshesToSkip: three.Object3D[] = [],
    preserveSyncSelection = false,
  ) {
    // Remove all meshes from the scene and dispose their geometries and
    // materials.
    //
    // Self-managed meshes are the ones that are managed in their own functions.
    // For example, searchResultsHighlightBorders.mesh is removed from the scene
    // in clearSearchResults instead of here.
    const selfManagedMeshes = [
      this.webglRendererSearchResultsService.searchResultsHighlightBorders.mesh,
      this.webglRendererSearchResultsService.searchResultsNodeLabelHighlightBg
        .mesh,
      ...extraMeshesToSkip,
    ];
    this.webglRendererThreejsService.clearScene(selfManagedMeshes);
    this.webglRendererDiffMarkersService.clear();
    this.webglRendererEdgeTensorsService.clear();
    if (this.tensorBadgeTooltip != null && this.tensorBadgeTooltip !== '') {
      this.handleHoveredTensorBadgeChanged(undefined);
    }
    if (!preserveSyncSelection) {
      this.coSelectedSyncNodeIds?.clear();
      this.activeSyncedDiffNodeIds?.clear();
      this.syncNavigationRelatedNodesHighlights?.clearNodeHighlights();
    }

    this.updateNodesStylesSavedSelectedNodeId = '';
    this.updateNodesStylesSavedIoTracingData = undefined;
  }

  private async handleDownloadAsPng(
    fullGraph: boolean,
    transparentBackground: boolean,
  ) {
    let modelGraphWidth =
      this.container.nativeElement.offsetWidth / getHighQualityPixelRatio();
    let modelGraphHeight =
      this.container.nativeElement.offsetHeight / getHighQualityPixelRatio();
    let curCamera = this.webglRendererThreejsService.camera;

    if (fullGraph) {
      // Get model graph size with some padding.
      const padding = 20;
      const maxX = this.currentMaxX + padding;
      const minX = this.currentMinX - padding;
      const maxZ = this.currentMaxZ + padding;
      const minZ = this.currentMinZ - padding;
      modelGraphWidth = maxX - minX;
      modelGraphHeight = maxZ - minZ;

      const maxSize = MAX_PNG_SIZE / getHighQualityPixelRatio();
      if (modelGraphWidth > maxSize) {
        modelGraphHeight = (modelGraphHeight * maxSize) / modelGraphWidth;
        modelGraphWidth = maxSize;
      }
      if (modelGraphHeight > maxSize) {
        modelGraphWidth = (modelGraphWidth * maxSize) / modelGraphHeight;
        modelGraphHeight = maxSize;
      }

      // Create a camera used for rendering full graph for downloading.
      const camera = this.webglRendererThreejsService.createOrthographicCamera(
        minX,
        maxX,
        -minZ,
        -maxZ,
      );

      curCamera = camera;
    }

    // Render.
    const canvas = this.pngDownloaderCanvas.nativeElement;
    this.webglRendererThreejsService.setupPngDownloaderRenderer(
      canvas,
      transparentBackground,
      modelGraphWidth,
      modelGraphHeight,
    );
    // Don't render the "color blocks" on nodes when zooming out far.
    this.nodeBodies.setBgColorWhenFar({r: 0, g: 0, b: 0}, 0);
    this.webglRendererThreejsService.renderPngDownloader(curCamera);
    this.nodeBodies.setBgColorWhenFar(
      new THREE.Color(
        this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
      ),
      this.savedUpdateNodeBgWhenFarProgress / 3,
    );

    // Download canvas data as png.
    const link = document.createElement('a');
    link.download = 'model_explorer_graph.png';
    setAnchorHref(link, canvas.toDataURL());
    link.click();
    this.webglRendererThreejsService.updateSceneBackground();
  }

  private async openSubgraph(subgraphId: string) {
    const graph = this.appService.getGraphById(subgraphId);
    if (!graph) {
      const msg = `No graph found for subgraph id: "${subgraphId}"`;
      console.warn(msg);
      this.snackBar.open(msg, 'Dismiss');
      return;
    }

    // Add breadcrumb.
    this.appService.addSubgraphBreadcrumbItem(
      this.paneId,
      this.curModelGraph.id,
      subgraphId,
      await this.webglRendererSnapshotService.takeSnapshot(),
    );

    // Open the subgraph in current pane.
    this.appService.selectNode(this.paneId, undefined);
    this.appService.setFlattenLayersInCurrentPane(false);
    this.appService.curInitialUiState.set(undefined);
    this.appService.curToLocateNodeInfo.set(undefined);
    this.appService.selectGraphInCurrentPane(graph);
  }

  private getGroupNodeLabelSeparatorId(
    nodeId: string,
    side: 'left' | 'right',
  ): string {
    return `${nodeId}_${side}`;
  }

  private getGroupNodeBgColor(groupNode: GroupNode): WebglColor {
    // Get background color from groupNodeConfigs if matched.
    if (this.curModelGraph.groupNodeConfigs != null) {
      const groupNodeId = groupNode.id;
      const namespaceName = groupNodeId.replace('___group___', '');
      const unescapedNamespaceName = namespaceName.replace(/\\\//g, '/');
      for (const config of this.curModelGraph.groupNodeConfigs || []) {
        if (config.backgroundColor == null) {
          continue;
        }
        try {
          const regex = new RegExp(config.namespaceRegex);
          if (regex.test(unescapedNamespaceName)) {
            return new THREE.Color(config.backgroundColor);
          }
        } catch (e) {
          console.warn(
            'Invalid regex in groupNodeConfigs',
            config.namespaceRegex,
            e,
          );
        }
      }
    }

    // Fallback to default color.
    const ns = groupNode.namespace || '';
    const level = splitNamespace(ns).length;
    const colorVariable =
      this.GROUP_NODE_BG_COLORS[
        Math.min(this.GROUP_NODE_BG_COLORS.length - 1, level)
      ];
    return new THREE.Color(this.visualizerThemeService.getColor(colorVariable));
  }

  private getGroupNodeBorderColor(groupNode: GroupNode): WebglColor {
    // Get border color from groupNodeConfigs if matched.
    if (this.curModelGraph.groupNodeConfigs != null) {
      const groupNodeId = groupNode.id;
      const namespaceName = groupNodeId.replace('___group___', '');
      const unescapedNamespaceName = namespaceName.replace(/\\\//g, '/');
      var color: WebglColor | undefined = undefined;
      for (const config of this.curModelGraph.groupNodeConfigs || []) {
        if (config.borderColor == null) {
          continue;
        }
        try {
          const regex = new RegExp(config.namespaceRegex);
          if (regex.test(unescapedNamespaceName)) {
            return new THREE.Color(config.borderColor);
          }
        } catch (e) {
          console.warn(
            'Invalid regex in groupNodeConfigs',
            config.namespaceRegex,
            e,
          );
        }
      }
    }

    // Use the default edge color as the group node border color.
    return new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.EDGE_COLOR),
    );
  }

  private getGroupNodeTextColor(
    groupNode: GroupNode,
    defaultColor: ColorVariable,
  ): WebglColor {
    // Get text color from groupNodeConfigs if matched.
    if (this.curModelGraph.groupNodeConfigs != null) {
      const groupNodeId = groupNode.id;
      const namespaceName = groupNodeId.replace('___group___', '');
      const unescapedNamespaceName = namespaceName.replace(/\\\//g, '/');
      for (const config of this.curModelGraph.groupNodeConfigs || []) {
        if (config.textColor == null) {
          continue;
        }
        try {
          const regex = new RegExp(config.namespaceRegex);
          if (regex.test(unescapedNamespaceName)) {
            return new THREE.Color(config.textColor);
          }
        } catch (e) {
          console.warn(
            'Invalid regex in groupNodeConfigs',
            config.namespaceRegex,
            e,
          );
        }
      }
    }
    return new THREE.Color(this.visualizerThemeService.getColor(defaultColor));
  }

  private startBenchmark() {
    const step = () => {
      this.webglRendererThreejsService.render(true);
      requestAnimationFrame(step);
    };
    step();
  }

  private handleShiftSelectNode(nodeId: string) {
    if (!this.webglRendererSubgraphSelectionService.enableSubgraphSelection) {
      return;
    }

    this.subgraphSelectionService.toggleNode(nodeId);
  }

  private handleClearSubgraphSelectedNodes() {
    if (!this.webglRendererSubgraphSelectionService.enableSubgraphSelection) {
      return;
    }

    this.subgraphSelectionService.clearSelection();
  }

  private createOverlay(ele: HTMLElement): OverlayRef {
    const config = new OverlayConfig({
      positionStrategy: this.overlay
        .position()
        .flexibleConnectedTo(ele)
        .withPositions([
          {
            originX: 'start',
            originY: 'bottom',
            overlayX: 'start',
            overlayY: 'top',
          },
          {
            originX: 'start',
            originY: 'top',
            overlayX: 'start',
            overlayY: 'bottom',
          },
        ])
        .withDefaultOffsetX(ele.clientWidth)
        .withViewportMargin(20),
      hasBackdrop: true,
      backdropClass: 'cdk-overlay-transparent-backdrop',
      maxHeight: '400px',
      panelClass: 'io-tree-popup-container',
    });
    const overlayRef = this.overlay.create(config);
    this.portal = new ComponentPortal(IoTree, this.viewContainerRef);
    overlayRef.backdropClick().subscribe(() => {
      overlayRef.dispose();
    });
    return overlayRef;
  }

  private startBusyRequest(): string {
    const busyRequestId = `${this.rendererId}:${++this.nextBusyRequestSeq}`;
    this.pendingBusyRequestIds.add(busyRequestId);
    this.updateBusySpinner();
    return busyRequestId;
  }

  private completeBusyRequest(busyRequestId: string | undefined) {
    if (!busyRequestId) {
      return;
    }
    this.pendingBusyRequestIds.delete(busyRequestId);
    this.updateBusySpinner();
  }

  private cleanupBusyRequests() {
    this.pendingBusyRequestIds.clear();
    this.updateBusySpinner();
  }

  private updateBusySpinner() {
    if (this.pendingBusyRequestIds.size === 0) {
      if (this.showBusySpinnerTimeoutRef >= 0) {
        clearTimeout(this.showBusySpinnerTimeoutRef);
        this.showBusySpinnerTimeoutRef = -1;
      }
      if (this.showBusySpinner) {
        this.snackBar.dismiss();
        this.showBusySpinner = false;
        this.changeDetectorRef.detectChanges();
      }
      return;
    }

    if (this.showBusySpinner || this.showBusySpinnerTimeoutRef >= 0) {
      return;
    }

    this.showBusySpinnerTimeoutRef = window.setTimeout(() => {
      this.showBusySpinnerTimeoutRef = -1;
      if (this.pendingBusyRequestIds.size === 0) {
        return;
      }
      this.snackBar.open('Processing. Please wait...');
      this.showBusySpinner = true;
      this.changeDetectorRef.detectChanges();
    }, 1000);
  }

  private revealNode(nodeId: string, triggerNavigationSync = true): boolean {
    const node = this.curModelGraph.nodesById[nodeId];
    if (!node) {
      return false;
    }
    if (!this.isNodeRendered(nodeId)) {
      this.sendRelayoutGraphRequest(
        nodeId,
        node.nsParentId ? [node.nsParentId] : [],
        false,
        undefined,
        false,
        undefined,
        false,
        triggerNavigationSync,
      );
    } else {
      this.webglRendererThreejsService.zoomFitOnNode(
        nodeId,
        this.curModelGraph,
        ZOOM_FIT_ON_NODE_DURATION,
      );
      this.handleSelectNode(nodeId, triggerNavigationSync);
    }
    return true;
  }

  private updateCurModelGraph(modelGraph: ModelGraph) {
    const edgesByGroupNodeIds = this.curModelGraph.edgesByGroupNodeIds;
    this.curModelGraph = {
      ...modelGraph,
      edgesByGroupNodeIds: {
        ...edgesByGroupNodeIds,
        ...modelGraph.edgesByGroupNodeIds,
      },
    };
    this.appService.updateCurrentModelGraph(this.paneId, this.curModelGraph);
  }

  private updateNodesAndEdgesToRender() {
    if (!this.curModelGraph) {
      return;
    }

    // Collect node ids.
    this.elementsToRender = [];
    this.nodesToRender = [];
    this.nodesToRenderMap = {};
    this.edgesToRender = [];

    // Add elements to render
    let firstIteration = true;
    let hasArtificialLayers = false;
    const visitNode = (parentNodeId: string | undefined) => {
      const parentNode = this.curModelGraph.nodesById[
        parentNodeId || ''
      ] as GroupNode;

      // Add the root node (the node passed-in in the first iteration) if it
      // exists.
      if (firstIteration && parentNode) {
        this.elementsToRender.push({
          type: RenderElementType.NODE,
          id: parentNode.id,
          node: parentNode,
        });
        const nodeToRender = {
          node: parentNode,
          index: this.elementsToRender.length - 1,
        };
        this.nodesToRender.push(nodeToRender);
        this.nodesToRenderMap[nodeToRender.node.id] = nodeToRender;
        if (isGroupNode(parentNode) && parentNode.sectionContainer) {
          hasArtificialLayers = true;
        }
      }
      firstIteration = false;

      // Add edges in the current layer.
      if (
        (parentNodeId && parentNode && parentNode.expanded) ||
        !parentNodeId
      ) {
        for (const edge of this.curModelGraph.edgesByGroupNodeIds[
          parentNodeId || ''
        ] || []) {
          this.elementsToRender.push({
            type: RenderElementType.EDGE,
            id: edge.id,
            edge,
          });
          this.edgesToRender.push({
            edge,
            index: this.elementsToRender.length - 1,
          });
        }
      }

      // Get its ns children nodes in the current layer.
      let nodes: ModelNode[] = [];
      if (!parentNodeId) {
        nodes = this.curModelGraph.rootNodes;
      } else {
        if (parentNode.expanded) {
          nodes = (parentNode.nsChildrenIds || []).map(
            (nodeId) => this.curModelGraph.nodesById[nodeId],
          );
        }
      }

      // For each ns child, add itself, and recursively add the edges and nodes
      // inside.
      for (const childNode of nodes) {
        const renderElementNode: RenderElementNode = {
          type: RenderElementType.NODE,
          id: childNode.id,
          node: childNode,
        };
        if (
          !hasArtificialLayers &&
          isGroupNode(childNode) &&
          childNode.sectionContainer
        ) {
          hasArtificialLayers = true;
        }
        this.elementsToRender.push(renderElementNode);
        const nodeToRender = {
          node: childNode,
          index: this.elementsToRender.length - 1,
        };
        this.nodesToRender.push(nodeToRender);
        this.nodesToRenderMap[nodeToRender.node.id] = nodeToRender;

        if (isGroupNode(childNode) && childNode.expanded) {
          visitNode(childNode.id);
        }
      }
    };
    visitNode(this.rootNodeId);
    this.appService.setPaneHasArtificialLayers(
      this.paneId,
      hasArtificialLayers,
    );
  }

  getNodeLabel(node: ModelNode): string {
    if (isOpNode(node)) {
      // Special handling for placeholders.
      if (node.label === 'Placeholder') {
        return node.id;
      }
      return node.label;
    } else if (isGroupNode(node)) {
      return node.label;
    }
    return '-';
  }

  private setHoveredNodeId(id: string) {
    this.hoveredNodeId = id;
    this.appService.updateHoveredNode(
      id,
      this.curModelGraph.id,
      this.curModelGraph.collectionLabel || '',
      this.curModelGraph.nodesById[id],
    );
  }

  private revealAndHighlightNodes(
    nodeIds: string[],
    nodeIdToSelect: string,
    processShowNoMappedNodeMessage: boolean,
  ) {
    // Things to do for the nodes.
    const processNodesFn = () => {
      // Zoom the group to fit the nodes.
      this.webglRendererThreejsService.zoomFitOnNodes(
        nodeIds,
        this.curModelGraph,
        ZOOM_FIT_ON_NODE_DURATION,
      );
      if (this.isV2DefaultCoSelectedSync()) {
        this.syncNavigationRelatedNodesHighlights.clearNodeHighlights();
        this.coSelectedSyncNodeIds.clear();
        this.activeSyncedDiffNodeIds.clear();
        for (const id of nodeIds) {
          this.coSelectedSyncNodeIds.add(id);
          this.activeSyncedDiffNodeIds.add(id);
        }
        if (nodeIdToSelect) {
          this.selectedNodeId = nodeIdToSelect;
          this.appService.selectNode(this.paneId, {
            nodeId: nodeIdToSelect,
            rendererId: this.rendererId,
            isGroupNode: isGroupNode(
              this.curModelGraph.nodesById[nodeIdToSelect],
            ),
            triggerNavigationSync: false,
          });
        }
        this.webglRendererIoHighlightService.updateIncomingAndOutgoingHighlights();
        this.updateNodesStyles();
        this.renderDiffHighlights();
        this.webglRendererThreejsService.render();
        return;
      }
      // Select the first node in the list.
      if (nodeIdToSelect) {
        this.appService.selectNode(this.paneId, {
          nodeId: nodeIdToSelect,
          rendererId: this.rendererId,
          isGroupNode: isGroupNode(
            this.curModelGraph.nodesById[nodeIdToSelect],
          ),
          triggerNavigationSync: false,
        });
      }
      // Highlight nodes (legacy v1 or explicit relatedNodesBorderColor).
      this.syncNavigationRelatedNodesHighlights.setNodeHighlights(
        nodeIds.reduce(
          (acc, nodeId) => {
            acc[nodeId] = {
              nodeId,
              borderColor:
                this.syncNavigationService.getSyncNavigationData()
                  ?.relatedNodesBorderColor ??
                DEFAULT_HIGHLIGHT_NODES_BORDER_COLOR,
              borderWidth:
                this.syncNavigationService.getSyncNavigationData()
                  ?.relatedNodesBorderWidth ??
                DEFAULT_HIGHLIGHT_NODES_BORDER_WIDTH,
            };
            return acc;
          },
          {} as {[nodeId: string]: HighlightInfo},
        ),
      );
    };
    // Calculate the deepest expanded group node ids.
    const deepestExpandedGroupNodeIds: string[] =
      this.getDeepestExpandedGroupNodeIdsForNodes(nodeIds);
    // Reveal them if the ids are non-empty.
    if (deepestExpandedGroupNodeIds.length > 0) {
      // Set up the callback function after relayout is done.
      this.relayoutDoneFn = processNodesFn;
      // Reveal them and set the first node in the list as selected.
      this.sendRelayoutGraphRequest('', deepestExpandedGroupNodeIds);
      if (processShowNoMappedNodeMessage) {
        this.syncNavigationService.reportPaneSyncOutcome(true);
      }
    }
    // No need to reveal them if the ids are empty. Just process them
    // directly.
    else if (nodeIds.length > 0 && deepestExpandedGroupNodeIds.length === 0) {
      processNodesFn();
      if (processShowNoMappedNodeMessage) {
        this.syncNavigationService.reportPaneSyncOutcome(true);
      }
    } else {
      if (processShowNoMappedNodeMessage) {
        this.syncNavigationService.reportPaneSyncOutcome(false);
      }
    }
  }

  private getDeepestExpandedGroupNodeIdsForNodes(nodeIds: string[]): string[] {
    const deepestExpandedGroupNodeIdsSet = new Set<string>();
    for (const nodeId of nodeIds) {
      const node = this.curModelGraph.nodesById[nodeId];
      if (isOpNode(node) && node.hideInLayout) {
        continue;
      }
      if (node?.nsParentId) {
        const parentNode = this.curModelGraph.nodesById[
          node.nsParentId
        ] as GroupNode;
        if (!parentNode.expanded || !this.isNodeRendered(parentNode.id)) {
          deepestExpandedGroupNodeIdsSet.add(node.nsParentId);
        }
      }
    }
    return [...deepestExpandedGroupNodeIdsSet];
  }

  private clickSubgraph(subgraphId: string, event: MouseEvent) {
    if (!event.altKey) {
      this.openSubgraph(subgraphId);
    }
    // Alt-clicking opens the subgraph in a split pane.
    else {
      const subgraph = this.appService.getGraphById(subgraphId);
      if (subgraph) {
        const openToLeft = this.appService.getIsGraphInRightPane(
          this.curModelGraph.id,
        );
        this.appService.openGraphInSplitPane(subgraph, false, true, openToLeft);
      }
    }
  }

  /** Re-runs v2 diff corner marker placement when subgraph selection chrome shifts. */
  handleSubgraphSelectionMarkersChanged() {
    if (
      this.curModelGraph &&
      this.syncNavigationService.getSyncNavigationData()?.version === 2 &&
      this.diffStateService?.isActive()
    ) {
      this.renderDiffHighlights();
      this.webglRendererThreejsService.render();
    }
  }

  /**
   * Renders diff highlights on nodes based on the active sync navigation mode.
   *
   * - Mapping v2 (`version === 2` with `showDiffHighlights: true`): uses
   *   `DiffStateService` to paint `added`, `deleted`, `modified`, and
   *   `transformed` op nodes with `--me-diff-*` theme tokens (honoring v1
   *   `deletedNodesBorderColor`/`newNodesBorderColor` overrides).
   * - Pure v1 inputs (`mapping`, `mappingEntries`, or `MATCH_NODE_ID` without
   *   `version: 2`): preserves the exact legacy deleted/added-only presence
   *   rule, colors, and widths for byte-identical compatibility.
   */
  private renderDiffHighlights() {
    const paneIndex = this.paneIndex();
    const curHighlights: Record<string, HighlightInfo> = {};
    const curSyncNavigationData =
      this.syncNavigationService.getSyncNavigationData();
    const showDiffHighlights =
      curSyncNavigationData?.showDiffHighlights ||
      this.syncNavigationService.getShowDiffHighlightsInMatchNodeIdMode();

    if (
      this.paneCount() >= 2 &&
      showDiffHighlights &&
      this.syncNavigationService.mode() !== SyncNavigationMode.DISABLED &&
      this.curModelGraph
    ) {
      const deletedWidth =
        curSyncNavigationData?.deletedNodesBorderWidth ??
        DEFAULT_HIGHLIGHT_NODES_BORDER_WIDTH;
      const addedWidth =
        curSyncNavigationData?.newNodesBorderWidth ??
        DEFAULT_HIGHLIGHT_NODES_BORDER_WIDTH;

      if (curSyncNavigationData?.version === 2) {
        this.syncNavigationDiffHighlights.clearNodeHighlights();
        if (this.diffMarkerTooltip !== '') {
          this.handleHoveredDiffMarkerChanged(undefined);
        }
        if (this.diffStateService?.isActive()) {
          this.webglRendererDiffMarkersService?.renderDiffMarkers(
            paneIndex,
            curSyncNavigationData,
            this.activeSyncedDiffNodeIds,
          );
        } else {
          this.webglRendererDiffMarkersService?.clear();
        }
        return;
      }

      this.webglRendererDiffMarkersService?.clear();
      // Legacy v1 path: deleted/added-only presence rule with v1 colors/widths.
      const baselinePaneIndex = this.appService.getBaselinePaneIndex();
      const otherPaneIndex =
        this.syncNavigationService.getDefaultTargetPaneIndex(
          paneIndex,
          baselinePaneIndex,
        );
      const otherGraph = this.appService.panes()[otherPaneIndex]?.modelGraph;
      if (otherGraph) {
        const isBaseline = paneIndex === baselinePaneIndex;
        for (const node of this.curModelGraph.nodes) {
          if (!this.isNodeRendered(node.id)) {
            continue;
          }
          const mappedNodeIds = this.syncNavigationService.getMappedNodeIds(
            paneIndex,
            node.id,
            otherPaneIndex,
          );
          let allMappedNodesMissing = true;
          for (const mappedNodeId of mappedNodeIds) {
            if (otherGraph.nodesById[mappedNodeId]) {
              allMappedNodesMissing = false;
              break;
            }
          }
          if (allMappedNodesMissing) {
            curHighlights[node.id] = {
              nodeId: node.id,
              borderWidth: isBaseline ? deletedWidth : addedWidth,
              borderColor: isBaseline
                ? (curSyncNavigationData?.deletedNodesBorderColor ??
                  DEFAULT_DELETE_NODES_BORDER_COLOR)
                : (curSyncNavigationData?.newNodesBorderColor ??
                  DEFAULT_NEW_NODES_BORDER_COLOR),
            };
          }
        }
      }
    } else {
      this.webglRendererDiffMarkersService?.clear();
      if (this.diffMarkerTooltip !== '') {
        this.handleHoveredDiffMarkerChanged(undefined);
      }
    }
    this.syncNavigationDiffHighlights.setNodeHighlights(curHighlights, true);
  }

  /**
   * Whether active sync navigation uses Mapping v2 default co-selected tonal
   * styling (legacy v1 and explicit `relatedNodesBorderColor` keep outer rings).
   */
  private isV2DefaultCoSelectedSync(): boolean {
    if (this.syncNavigationService.mode() === SyncNavigationMode.DISABLED) {
      return false;
    }
    const data = this.syncNavigationService.getSyncNavigationData();
    return data?.version === 2 && data.relatedNodesBorderColor == null;
  }

  /**
   * Paints co-selected 1:N / N:1 sibling nodes (`id !== this.selectedNodeId`)
   * with a single 1.5u `DIFF_TRANSFORMED_COLOR` border and soft tonal
   * `DIFF_TRANSFORMED_BG_COLOR` fill, preserving NDP and custom op backgrounds.
   */
  private applyCoSelectedSyncNodeStyles(): void {
    if (
      this.coSelectedSyncNodeIds.size === 0 ||
      !this.curModelGraph ||
      !this.isV2DefaultCoSelectedSync()
    ) {
      return;
    }
    const siblingOpNodeIds: string[] = [];
    const siblingGroupNodeIds: string[] = [];
    for (const coNodeId of this.coSelectedSyncNodeIds) {
      if (coNodeId === this.selectedNodeId || !this.isNodeRendered(coNodeId)) {
        continue;
      }
      const coNode = this.curModelGraph.nodesById[coNodeId];
      if (!coNode) {
        continue;
      }
      if (isOpNode(coNode)) {
        siblingOpNodeIds.push(coNodeId);
      } else {
        siblingGroupNodeIds.push(coNodeId);
      }
    }
    const allSiblingIds = [...siblingOpNodeIds, ...siblingGroupNodeIds];
    if (allSiblingIds.length === 0) {
      return;
    }
    const coBorderColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.DIFF_TRANSFORMED_COLOR,
      ),
    );
    const coBgColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.DIFF_TRANSFORMED_BG_COLOR,
      ),
    );
    this.nodeBodies.updateBorderColor(allSiblingIds, coBorderColor);
    for (const siblingId of allSiblingIds) {
      this.nodeBodies.updateBorderWidth([siblingId], IO_HIGHLIGHT_BORDER_WIDTH);
    }
    if (siblingGroupNodeIds.length > 0) {
      this.nodeBodies.updateBgColor(siblingGroupNodeIds, coBgColor);
    }
    const opNodeBgColorInConfig =
      this.appService.theme() === 'light'
        ? this.appService.config()?.opNodeBgColorLightMode
        : this.appService.config()?.opNodeBgColorDarkMode;
    if (siblingOpNodeIds.length > 0 && opNodeBgColorInConfig == null) {
      this.nodeBodies.updateBgColor(
        siblingOpNodeIds,
        coBgColor,
        new THREE.Color(
          this.visualizerThemeService.getColor(
            ColorVariable.SURFACE_CONTAINER_LOWEST_COLOR,
          ),
        ),
      );
    }
  }

  /**
   * Returns true when selecting `nodeId` on `myPaneIndex` maps to 2+ rendered/
   * valid nodes on at least one other pane (1-side of a 1:N mapping).
   */
  private isSourceNodeInMultiNodeSync(
    myPaneIndex: number,
    nodeId: string,
  ): boolean {
    const panes = this.appService.panes();
    for (let otherIdx = 0; otherIdx < panes.length; otherIdx++) {
      if (otherIdx === myPaneIndex) {
        continue;
      }
      const otherGraph = panes[otherIdx]?.modelGraph;
      if (!otherGraph) {
        continue;
      }
      const mapped = this.syncNavigationService
        .getMappedNodeIds(myPaneIndex, nodeId, otherIdx)
        .filter((id) => otherGraph.nodesById[id] != null);
      if (mapped.length > 1) {
        return true;
      }
    }
    return false;
  }

  /**
   * Returns true when single target `myNodeId` on `myPaneIndex` is the 1-side
   * counterpart of an active N:1 sync initiated from `sourceNodeId` on
   * `sourcePaneIndex` (handling both bidirectional and forward-only mappings).
   */
  private isTargetNodeInMultiNodeSync(
    sourcePaneIndex: number,
    sourceNodeId: string,
    myPaneIndex: number,
    myNodeId: string,
  ): boolean {
    const sourceGraph = this.appService.panes()[sourcePaneIndex]?.modelGraph;
    if (!sourceGraph) {
      return false;
    }
    const reverseMapped = this.syncNavigationService
      .getMappedNodeIds(myPaneIndex, myNodeId, sourcePaneIndex)
      .filter((id) => sourceGraph.nodesById[id] != null);
    if (reverseMapped.length > 1) {
      return true;
    }
    const sourceRelated = this.syncNavigationService
      .getRelatedNodeIdsFromTheSameSide(
        sourcePaneIndex,
        sourceNodeId,
        myPaneIndex,
      )
      .filter((id) => sourceGraph.nodesById[id] != null);
    if (sourceRelated.length > 1) {
      return true;
    }
    // In 3/4-pane star sync, a 1-side target pane (e.g. `int8` synced from
    // `npu` via `fp32`) also maps to 2+ nodes on the Baseline/hub pane.
    return this.isSourceNodeInMultiNodeSync(myPaneIndex, myNodeId);
  }

  /** Repaints node styles and/or v2 diff markers after sync state changes. */
  private flushClearedCoSelectedSyncState(
    restyleNodes: boolean,
    refreshMarkers: boolean,
  ): void {
    if (!this.curModelGraph) {
      return;
    }
    if (restyleNodes) {
      this.updateNodesStyles();
    }
    if (refreshMarkers) {
      this.renderDiffHighlights();
    }
    if (
      (restyleNodes || refreshMarkers) &&
      this.webglRendererThreejsService.camera
    ) {
      this.webglRendererThreejsService.render();
    }
  }

  /**
   * Clears this pane's synced counterpart tensor highlights and, when it came
   * from sync, the programmatically selected tensor.
   */
  private clearSyncedTensorState(): void {
    const service = this.tensorDecorationService;
    if (!service) {
      return;
    }
    const synced = service.getSyncedHighlightTensors(this.paneId);
    if (synced.size === 0) {
      return;
    }
    const selected = service.getSelectedTensor(this.paneId);
    service.setSyncedHighlightTensors(this.paneId, []);
    const selectedFromSync =
      selected != null &&
      [...synced.values()].some(
        (ref) =>
          ref.graphId === selected.graphId &&
          ref.nodeId === selected.nodeId &&
          ref.outputId === selected.outputId,
      );
    if (selectedFromSync) {
      service.setSelectedTensor(
        null,
        this.appService.getPaneIndexById(this.paneId),
      );
    }
  }
}
