/**
 * @license
 * Copyright 2025 The Model Explorer Authors. All Rights Reserved.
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

import {Dialog} from '@angular/cdk/dialog';
import {
  Overlay,
  OverlayContainer,
} from '@angular/cdk/overlay';
import {CommonModule} from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  Input,
  NgZone,
  ViewEncapsulation,
  computed,
  effect,
  input,
  output,
  viewChild,
} from '@angular/core';
import {MatDialog} from '@angular/material/dialog';
import {MatSnackBar} from '@angular/material/snack-bar';
import {GraphCollection} from '../components/visualizer/common/input_graph';
import {
  StartupConfiguration,
  StartupNodeDataInlineEntry,
} from '../components/visualizer/common/startup_configuration';
import {SyncNavigationMode} from '../components/visualizer/common/sync_navigation';
import {
  SelectionDismissedDetail,
  TensorDecoration,
  TensorEventDetail,
  TensorHoveredDetail,
} from '../components/visualizer/common/tensor_decoration';
import {TensorRef} from '../components/visualizer/common/tensor_ref';
import {
  ModelGraphProcessedEvent,
  NodeDataProviderData,
  NodeDataProviderGraphData,
  NodeInfo,
} from '../components/visualizer/common/types';
import {VisualizerConfig} from '../components/visualizer/common/visualizer_config';
import {VisualizerUiState} from '../components/visualizer/common/visualizer_ui_state';
import {
  ME_HOST_ISOLATED,
  nonEmptyString,
  readModelExplorerGlobal,
} from '../components/visualizer/host_isolation';
import {ModelGraphVisualizer} from '../components/visualizer/model_graph_visualizer';
import {
  FitPaneGraphOptions,
  FocusNodeOptions,
  PaneViewport,
  PaneViewportTarget,
  SetPaneSelectionOptions,
  SetPaneViewportOptions,
} from '../components/visualizer/pane_viewport_types';
import {ShadowRootOverlayContainer} from '../components/visualizer/shadow_root_overlay_container';
import type {ModelExplorerGlobal} from './index';

const loadedIconFontSources = new Set<string>();

declare global {
  interface Window {
    modelExplorer: ModelExplorerGlobal;
  }
}

type ResolvedStylesheet =
  | {readonly kind: 'text'; readonly cssText: string}
  | {readonly kind: 'url'; readonly url: string};

/**
 * A host-isolated Shadow DOM wrapper component for `<model-explorer-visualizer>`.
 */
@Component({
  selector: 'custom-element-wrapper',
  standalone: true,
  imports: [CommonModule, ModelGraphVisualizer],
  templateUrl: './wrapper.ng.html',
  styleUrls: ['./wrapper.scss'],
  encapsulation: ViewEncapsulation.ShadowDom,
  host: {
    '[attr.data-metheme]': 'theme()',
  },
  providers: [
    {provide: ME_HOST_ISOLATED, useValue: true},
    {provide: OverlayContainer, useClass: ShadowRootOverlayContainer},
    Overlay,
    Dialog,
    MatDialog,
    MatSnackBar,
  ],
})
export class Wrapper {
  //////////////////////////////////////////////////////////////////////////////
  // Inputs
  //
  // Set them before adding the element to the DOM. Example:
  //
  // const visualizer = document.createElement('model-explorer-visualizer');
  // visualizer.graphCollections = [...];
  // document.body.appendChild(visualizer);

  /**
   * The graph collections to visualize.
   *
   * Each graph collection is a collection of graphs.
   */
  graphCollections = input<GraphCollection[]>([]);

  /** Configs for the visualizer. */
  config = input<VisualizerConfig>();

  /**
   * The UI state (e.g. selected node, expanded layers, etc.) to restore on
   * init.
   */
  initialUiState = input<VisualizerUiState>();

  /**
   * Whether to run in a special benchmark mode.
   *
   * When set to true, the visualizer will run in a special benchmark mode
   * where you can specify number of nodes and edges to render with a FPS
   * counter. All other fields above will be ignored.
   */
  benchmark = input<boolean>(false);

  /** The theme (`'light'` or `'dark'`) applied to this visualizer instance. */
  theme = input<'light' | 'dark'>('light');

  /**
   * Declarative startup configuration (property-only input).
   *
   * Applies `uiState`, `visualizerConfig`, `sync`, inline `nodeData[].data`,
   * and `defaultNodeDataRun`. Explicit element inputs (`config`,
   * `initialUiState`) override fields from `startupConfiguration`.
   * Server-only fields (`models`, `adapterSettings`, remote `nodeData[].source`)
   * are ignored in Custom Element mode.
   */
  readonly startupConfiguration = input<StartupConfiguration>();

  private readonly fallbackStartupSyncData = computed(() => {
    const startup = this.startupConfiguration();
    const explicitConfig = this.config();
    if (
      startup?.sync?.data === undefined ||
      explicitConfig?.syncNavigationData !== undefined ||
      startup.visualizerConfig?.syncNavigationData !== undefined
    ) {
      return undefined;
    }
    return startup.sync.data;
  });

  readonly resolvedConfig = computed<VisualizerConfig | undefined>(() => {
    const startup = this.startupConfiguration();
    const explicitConfig = this.config();
    const fallbackSyncData = this.fallbackStartupSyncData();
    if (
      !startup?.visualizerConfig &&
      fallbackSyncData === undefined &&
      !explicitConfig
    ) {
      return undefined;
    }
    return {
      ...(startup?.visualizerConfig ?? {}),
      ...(fallbackSyncData !== undefined
        ? {syncNavigationData: fallbackSyncData}
        : {}),
      ...(explicitConfig ?? {}),
    };
  });

  readonly resolvedInitialUiState = computed<VisualizerUiState | undefined>(
    () => this.initialUiState() ?? this.startupConfiguration()?.uiState,
  );

  private appliedSyncMode = false;
  private readonly loadedInlineNodeDataCollections = new Set<string>();
  private readonly inlineNodeDataRunIdsByCollection = new Map<
    string,
    Set<string>
  >();
  private readonly defaultRunAppliedPaneKeys = new Set<string>();

  //////////////////////////////////////////////////////////////////////////////
  // Outputs
  //
  // They are emitted as custom events on the element. Example:
  //
  // visualizer.addEventListener('selectedNodeChanged', (e: Event) => {
  //   const customEvent = e as CustomEvent<NodeInfo>;
  //   console.log(customEvent.detail?.nodeId);
  // });

  /** Triggered when the title is clicked. */
  titleClicked = output<void>();

  /**
   * Triggered when UI state (e.g. selected node, expanded layers, etc.)
   * changes.
   *
   * You can use the state emitted here to restore the UI state on init using
   * the `initialUiState` input above.
   */
  uiStateChanged = output<VisualizerUiState>();

  /** Triggered when the default graph has been processed. */
  modelGraphProcessed = output<ModelGraphProcessedEvent>();

  /** Triggered when the selected node is changed. */
  selectedNodeChanged = output<NodeInfo>();

  /** Triggered when the hovered node is changed. */
  hoveredNodeChanged = output<NodeInfo>();

  /** Triggered when the double clicked node is changed. */
  doubleClickedNodeChanged = output<NodeInfo>();

  /** Triggered when a user selects a tensor via badge, picker, or terminal stub. */
  tensorSelected = output<TensorEventDetail>();

  /** Triggered when pointer/keyboard hover enters or leaves a tensor. */
  tensorHovered = output<TensorHoveredDetail>();

  /** Triggered when the user dismisses active selection via background click or Escape. */
  selectionDismissed = output<SelectionDismissedDetail>();

  visualizer = viewChild(ModelGraphVisualizer);

  constructor(
    private readonly el: ElementRef<HTMLElement>,
    private readonly ngZone: NgZone,
  ) {
    // Ignore DOM-clobbered globals and non-string values for options that end
    // up in asset URLs or `nonce` attributes.
    const hostGlobal: Record<string, unknown> = readModelExplorerGlobal() ?? {};
    const globalOptions: ModelExplorerGlobal = {
      ...hostGlobal,
      assetFilesBaseUrl: nonEmptyString(hostGlobal['assetFilesBaseUrl']),
      cspNonce: nonEmptyString(hostGlobal['cspNonce']),
    };
    const assetFilesBaseUrl = globalOptions.assetFilesBaseUrl ?? 'static_files';

    effect(() => {
      this.startupConfiguration();
      this.graphCollections();
      this.appliedSyncMode = false;
      this.loadedInlineNodeDataCollections.clear();
      this.defaultRunAppliedPaneKeys.clear();
    });

    registerMaterialIconsFont(globalOptions, assetFilesBaseUrl);

    const hostEl = this.el.nativeElement;
    const rootNode = hostEl.getRootNode?.();
    const shadowRoot =
      hostEl.shadowRoot ??
      (typeof ShadowRoot !== 'undefined' && rootNode instanceof ShadowRoot
        ? rootNode
        : null);
    if (shadowRoot) {
      const stylesheet = resolveStylesheet(globalOptions, assetFilesBaseUrl);
      if (stylesheet.kind === 'text') {
        const styleEl = document.createElement('style');
        if (globalOptions.cspNonce) {
          styleEl.nonce = globalOptions.cspNonce;
        }
        styleEl.textContent = stylesheet.cssText;
        shadowRoot.appendChild(styleEl);
      } else {
        this.appendStylesheetLink(shadowRoot, stylesheet.url, globalOptions);
      }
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
   * @param paneIndex the index of the pane to select the node in.
   */
  @Input()
  selectNode = (
    nodeId: string,
    graphId: string,
    collectionLabel?: string,
    paneIndex = 0,
  ) => {
    this.ngZone.run(() => {
      this.visualizer()?.selectNode(
        nodeId,
        graphId,
        collectionLabel,
        paneIndex,
      );
    });
  };

  /**
   * Adds data for node data provider.
   *
   * This only works after the model graph is processed. Call it when
   * `modelGraphProcessed` event above is emitted.
   *
   * @param name the name of the data to add.
   * @param data the data to add.
   * @param paneIndex the index of the pane to add data for.
   * @param clearExisting whether to clear existing data before adding new one.
   */
  @Input()
  addNodeDataProviderData = (
    name: string,
    data: NodeDataProviderGraphData,
    paneIndex = 0,
    clearExisting = false,
  ) => {
    this.ngZone.run(() => {
      this.visualizer()?.addNodeDataProviderData(
        name,
        data,
        paneIndex,
        clearExisting,
      );
    });
  };

  /**
   * Adds data with graph index for node data provider.
   *
   * This only works after the model graph is processed. Call it when
   * `modelGraphProcessed` event aboce is emitted.
   *
   * @param name the name of the data to add.
   * @param data the data to add.
   * @param paneIndex the index of the pane to add data for.
   * @param clearExisting whether to clear existing data before adding new one.
   */
  @Input()
  addNodeDataProviderDataWithGraphIndex = (
    name: string,
    data: NodeDataProviderData,
    paneIndex = 0,
    clearExisting = false,
  ) => {
    this.ngZone.run(() => {
      this.visualizer()?.addNodeDataProviderDataWithGraphIndex(
        name,
        data,
        paneIndex,
        clearExisting,
      );
    });
  };

  /** Invalidates cached `--me-*` theme tokens and repaints active WebGL scenes. */
  @Input()
  refreshTheme = (): void => {
    this.ngZone.run(() => {
      this.visualizer()?.refreshTheme();
    });
  };

  /** Reads the active viewport metrics of the given pane, or `null` if unavailable. */
  @Input()
  readPaneViewport = (paneIndex = 0): PaneViewport | null => {
    return this.ngZone.run(
      () => this.visualizer()?.readPaneViewport(paneIndex) ?? null,
    );
  };

  /** Sets the viewport camera center and zoom for the given pane. */
  @Input()
  setPaneViewport = (
    viewport: PaneViewportTarget,
    paneIndex = 0,
    options?: SetPaneViewportOptions,
  ): boolean => {
    return this.ngZone.run(
      () =>
        this.visualizer()?.setPaneViewport(viewport, paneIndex, options) ??
        false,
    );
  };

  /** Zooms and centers the given pane to fit its currently rendered graph. */
  @Input()
  fitPaneGraph = (paneIndex = 0, options?: FitPaneGraphOptions): boolean => {
    return this.ngZone.run(
      () => this.visualizer()?.fitPaneGraph(paneIndex, options) ?? false,
    );
  };

  /** Frames the given rendered node in the pane using clean geometry options. */
  @Input()
  focusNodeViewport = (
    nodeId: string,
    paneIndex = 0,
    options?: FocusNodeOptions,
  ): boolean => {
    return this.ngZone.run(
      () =>
        this.visualizer()?.focusNodeViewport(nodeId, paneIndex, options) ??
        false,
    );
  };

  /** Selects or clears (`''`) a node in the given pane without camera animation. */
  @Input()
  setPaneSelection = (
    nodeId: string,
    paneIndex = 0,
    options?: SetPaneSelectionOptions,
  ): boolean => {
    return this.ngZone.run(
      () =>
        this.visualizer()?.setPaneSelection(nodeId, paneIndex, options) ??
        false,
    );
  };

  /** Overrides the pane background (`#rrggbb`) or resets to theme surface (`null`). */
  @Input()
  setPaneBackground = (color: string | null, paneIndex = 0): boolean => {
    return this.ngZone.run(
      () => this.visualizer()?.setPaneBackground(color, paneIndex) ?? false,
    );
  };

  /**
   * Replaces tensor decorations for paneIndex, or for all panes by
   * tensor.graphId when omitted ([] clears). A non-empty set switches
   * ShowOnEdge to "Tensor badges" unless the user chose an item this session.
   * Emits no tensor events.
   */
  @Input()
  setTensorDecorations = (
    decorations: TensorDecoration[],
    paneIndex?: number,
  ): void => {
    this.ngZone.run(() => {
      this.visualizer()?.setTensorDecorations(decorations, paneIndex);
    });
  };

  /** Sets or clears (`null`) the selected tensor without dispatching tensor events. */
  @Input()
  setSelectedTensor = (tensor: TensorRef | null, paneIndex = 0): boolean => {
    return this.ngZone.run(
      () => this.visualizer()?.setSelectedTensor(tensor, paneIndex) ?? false,
    );
  };

  /** Applies startup sync mode, inline node data, and default run after graph processing. */
  handleModelGraphProcessed(event: ModelGraphProcessedEvent): void {
    this.modelGraphProcessed.emit(event);

    const startup = this.startupConfiguration();
    const vis = this.visualizer();
    if (!startup || !vis) {
      return;
    }

    if (startup.sync && !this.appliedSyncMode) {
      this.appliedSyncMode = true;
      const fallbackSyncData = this.fallbackStartupSyncData();
      if (fallbackSyncData !== undefined) {
        vis.syncNavigationService.updateSyncNavigationData(
          SyncNavigationMode.VISUALIZER_CONFIG,
          fallbackSyncData,
        );
      }
      vis.syncNavigationService.setInitialMode(startup.sync.mode);
    }

    const modelName = event.modelGraph.collectionLabel;
    if (
      startup.nodeData &&
      startup.nodeData.length > 0 &&
      !this.loadedInlineNodeDataCollections.has(modelName)
    ) {
      this.loadedInlineNodeDataCollections.add(modelName);
      // Remove only prior runs added by this wrapper for `modelName` so
      // host-added runs (e.g. from `modelGraphProcessed` listeners) survive.
      const priorRunIds = this.inlineNodeDataRunIdsByCollection.get(modelName);
      if (priorRunIds && priorRunIds.size > 0) {
        vis.nodeDataProviderExtensionService.runs.update((runs) => {
          let changed = false;
          const next = {...runs};
          for (const runId of priorRunIds) {
            if (runId in next) {
              delete next[runId];
              changed = true;
            }
          }
          return changed ? next : runs;
        });
        priorRunIds.clear();
      }
      const ownedRunIds =
        this.inlineNodeDataRunIdsByCollection.get(modelName) ??
        new Set<string>();
      this.inlineNodeDataRunIdsByCollection.set(modelName, ownedRunIds);
      const inlineEntries = startup.nodeData.filter(
        (entry): entry is StartupNodeDataInlineEntry =>
          entry != null &&
          typeof entry === 'object' &&
          'data' in entry &&
          entry.data != null &&
          typeof entry.data === 'object',
      );
      for (let i = 0; i < inlineEntries.length; i++) {
        const entry = inlineEntries[i];
        const targetModel = entry.targetModel || '';
        if (targetModel !== '' && targetModel !== modelName) {
          continue;
        }
        const graphDataName =
          entry.data[event.modelGraph.id]?.name ||
          Object.values(entry.data).find((g) => g?.name)?.name ||
          `Node data ${i + 1}`;
        const runIdsBefore = new Set(
          Object.keys(vis.nodeDataProviderExtensionService.runs()),
        );
        vis.addNodeDataProviderDataWithGraphIndex(
          graphDataName,
          entry.data,
          event.paneIndex,
          /* clearExisting= */ false,
        );
        for (const runId of Object.keys(
          vis.nodeDataProviderExtensionService.runs(),
        )) {
          if (!runIdsBefore.has(runId)) {
            ownedRunIds.add(runId);
          }
        }
      }
    }

    this.applyDefaultNodeDataRun(vis, startup, event);
  }

  private appendStylesheetLink(
    shadowRoot: ShadowRoot,
    url: string,
    globalOptions: ModelExplorerGlobal,
  ): void {
    const linkEl = createStyleElement(url, globalOptions);
    if (globalOptions.cspNonce) {
      linkEl.nonce = globalOptions.cspNonce;
    }
    linkEl.addEventListener(
      'load',
      () => {
        this.ngZone.run(() => {
          this.visualizer()?.refreshTheme();
        });
      },
      {once: true},
    );
    shadowRoot.appendChild(linkEl);
  }

  private applyDefaultNodeDataRun(
    vis: ModelGraphVisualizer,
    startup: StartupConfiguration,
    event: ModelGraphProcessedEvent,
  ): void {
    const defaultRun = startup.defaultNodeDataRun;
    if (!defaultRun) {
      return;
    }
    const modelName = event.modelGraph.collectionLabel;
    if (defaultRun.targetModel && defaultRun.targetModel !== modelName) {
      return;
    }
    const paneId = vis.appService.getPaneIdByIndex(event.paneIndex);
    if (!paneId) {
      return;
    }
    const paneKey = `${paneId}\x00${modelName}`;
    if (this.defaultRunAppliedPaneKeys.has(paneKey)) {
      return;
    }
    const runs = Object.values(vis.nodeDataProviderExtensionService.runs());
    const matchingRun = runs.find(
      (run) =>
        run.collectionId === modelName &&
        (run.runName === defaultRun.runName ||
          run.nodeDataProviderData?.[event.modelGraph.id]?.name ===
            defaultRun.runName),
    );
    if (!matchingRun) {
      return;
    }
    this.defaultRunAppliedPaneKeys.add(paneKey);
    vis.appService.setSelectedNodeDataProviderRunId(paneId, matchingRun.runId);
  }
}

function resolveStylesheet(
  options: ModelExplorerGlobal,
  assetFilesBaseUrl: string,
): ResolvedStylesheet {
  if (
    typeof options.stylesCssText === 'string' &&
    options.stylesCssText !== ''
  ) {
    return {kind: 'text', cssText: options.stylesCssText};
  }
  return {kind: 'url', url: `${assetFilesBaseUrl}/styles.css`};
}

interface FontFaceSetWithAdd {
  add?(font: FontFace): unknown;
}

function registerMaterialIconsFont(
  options: ModelExplorerGlobal,
  assetFilesBaseUrl: string,
): void {
  if (options.iconFontUrl === 'none') {
    return;
  }
  if (typeof FontFace === 'undefined' || !document.fonts) {
    return;
  }
  const fontUrl =
    typeof options.iconFontUrl === 'string' && options.iconFontUrl !== ''
      ? options.iconFontUrl
      : `${assetFilesBaseUrl}/material_icon.woff2`;
  if (loadedIconFontSources.has(fontUrl)) {
    return;
  }
  loadedIconFontSources.add(fontUrl);
  try {
    const fontFace = new FontFace(
      'Model Explorer Material Icons',
      `url(${JSON.stringify(fontUrl)}) format('woff2')`,
    );
    (document.fonts as unknown as FontFaceSetWithAdd).add?.(fontFace);
    void fontFace.load().catch(() => {
      // Ignore offline/missing font asset errors when host supplies its own font.
    });
  } catch {
    // Ignore FontFace construction failures under strict CSP or test environments.
  }
}

function createStyleElement(
  url: string,
  options?: ModelExplorerGlobal,
): HTMLLinkElement {
  const link = document.createElement('link');
  void options;
  link.href = url;
  link.rel = 'stylesheet';
  link.type = 'text/css';
  return link;
}
