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

import {CommonModule} from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  HostListener,
  Inject,
  inject,
  Signal,
  signal,
  untracked,
  ViewChild,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatDialog, MatDialogModule} from '@angular/material/dialog';
import {MatIconModule} from '@angular/material/icon';
import {MatMenuModule} from '@angular/material/menu';
import {MatProgressSpinnerModule} from '@angular/material/progress-spinner';
import {MatSnackBar, MatSnackBarModule} from '@angular/material/snack-bar';
import {MatTooltipModule} from '@angular/material/tooltip';
import {ActivatedRoute, Router} from '@angular/router';

import {registerApiTokenRejectedHandler} from '../../common/api_auth';
import {type ModelLoaderServiceInterface} from '../../common/model_loader_service_interface';
import {ExtensionService} from '../../services/extension_service';
import {GaEventType, GaService} from '../../services/ga_service';
import {ServerDirectorService} from '../../services/server_director_service';
import {
  SETTING_ARTIFACIAL_LAYER_NODE_COUNT_THRESHOLD,
  SETTING_DISALLOW_VERTICAL_EDGE_LABELS,
  SETTING_EDGE_COLOR,
  SETTING_EDGE_COLOR_DARK_MODE,
  SETTING_EDGE_LABEL_FONT_SIZE,
  SETTING_HIDE_EMPTY_NODE_DATA_ENTRIES,
  SETTING_HIDE_OP_NODES_WITH_LABELS,
  SETTING_HIGHLIGHT_LAYER_NODE_INPUTS_OUTPUTS,
  SETTING_INFO_PANEL_FONT_SIZE,
  SETTING_KEEP_LAYERS_WITH_A_SINGLE_CHILD,
  SETTING_LAYER_NODE_LABEL_FONT_SIZE,
  SETTING_MAX_CONST_ELEMENT_COUNT_LIMIT,
  SETTING_MAX_EDGE_LABEL_CHAR_COUNT,
  SETTING_OP_NODE_BG_COLOR_DARK_MODE,
  SETTING_OP_NODE_BG_COLOR_LIGHT_MODE,
  SETTING_OP_NODE_LABEL_FONT_SIZE,
  SETTING_SHOW_OP_NODE_OUT_OF_LAYER_EDGES_WITHOUT_SELECTING,
  SETTING_SHOW_SIDE_PANEL_ON_NODE_SELECTION,
  SETTING_USE_SVG_TEXT_RENDERER,
  SettingKey,
  SettingsService,
} from '../../services/settings_service';
import {ThemePreference, ThemeService} from '../../services/theme_service';
import {UrlService} from '../../services/url_service';
import {
  ApiTokenDialog,
  ApiTokenDialogData,
} from '../api_token_dialog/api_token_dialog';
import {ModelSourceInput} from '../model_source_input/model_source_input';
import {OpenInNewTabButton} from '../open_in_new_tab_button/open_in_new_tab_button';
import {OpenSourceLibsDialog} from '../open_source_libs_dialog/open_source_libs_dialog';
import {
  SettingsDialog,
  SettingsDialogData,
} from '../settings_dialog/settings_dialog';
import {
  ModelGraphProcessedEvent,
  SyncNavigationModeChangedEvent,
} from '../visualizer/common/types';
import {
  CONFIG_KEYS_CAN_RERENDER,
  CONFIG_KEYS_SHOULD_RERUN_ADAPTERS,
  VisualizerConfig,
} from '../visualizer/common/visualizer_config';
import {VisualizerUiState} from '../visualizer/common/visualizer_ui_state';
import {Logo} from '../visualizer/logo';
import {ModelGraphVisualizer} from '../visualizer/model_graph_visualizer';
import {
  NewVersionChip,
  NewVersionService,
} from '../visualizer/new_version_chip';
import {ThreejsService} from '../visualizer/threejs_service';
import {WelcomeCard} from '../welcome_card/welcome_card';

/**
 * The component for the home page.
 */
@Component({
  selector: 'home-page',
  standalone: true,
  imports: [
    CommonModule,
    Logo,
    MatButtonModule,
    MatDialogModule,
    MatIconModule,
    MatMenuModule,
    MatProgressSpinnerModule,
    MatSnackBarModule,
    MatTooltipModule,
    ModelGraphVisualizer,
    ModelSourceInput,
    NewVersionChip,
    OpenInNewTabButton,
    WelcomeCard,
  ],
  templateUrl: './home_page.ng.html',
  styleUrls: ['./home_page.scss'],
})
export class HomePage implements AfterViewInit {
  @ViewChild('modelSourceInput', {static: false})
  modelSourceInput!: ModelSourceInput;
  @ViewChild('modelGraphVisualizer', {static: false})
  modelGraphVisualizer?: ModelGraphVisualizer;

  readonly loadingExtensions;
  readonly loadedGraphCollections;
  runningVersion = computed(() => this.newVersionService.info().runningVersion);

  private readonly themeService = inject(ThemeService);
  readonly curThemePreference = this.themeService.curThemePreference;

  readonly themeIcon = computed(() => {
    const userPreference = this.themeService.curThemePreference();
    switch (userPreference) {
      case ThemePreference.DARK:
        return 'dark_mode';
      case ThemePreference.LIGHT:
        return 'light_mode';
      default:
        return 'brightness_auto';
    }
  });

  readonly themeMenuItems = computed(() => [
    {
      label: `System default (${this.themeService.isDarkMode() ? 'dark' : 'light'})`,
      icon: 'brightness_auto',
      themePreference: ThemePreference.SYSTEM,
    },
    {
      label: 'Light mode',
      icon: 'light_mode',
      themePreference: ThemePreference.LIGHT,
    },
    {
      label: 'Dark mode',
      icon: 'dark_mode',
      themePreference: ThemePreference.DARK,
    },
  ]);

  readonly visualizerTheme = computed(() =>
    this.themeService.isDarkMode() ? 'dark' : 'light',
  );

  initialUiState?: VisualizerUiState;
  curUiState?: VisualizerUiState;
  dismissWelcomeCard = false;
  dragOver = false;
  benchmark = false;
  remoteNodeDataPaths: string[] = [];
  remoteNodeDataTargetModels: string[] = [];
  syncNavigation?: SyncNavigationModeChangedEvent;
  hasUploadedModels = signal<boolean>(false);
  shareButtonTooltip: Signal<string> = signal<string>('');

  private readonly collectionNodeDataLoadPromises = new Map<
    string,
    Promise<void>
  >();
  private readonly defaultRunAppliedPaneKeys = new Set<string>();
  // Whether startup `sync.data` was applied to the current visualizer, so later
  // graph switches do not overwrite mappings the user loaded since.
  private startupSyncDataApplied = false;
  // The visualizer instance the per-visualizer state above belongs to.
  private startupStateVisualizer?: ModelGraphVisualizer;

  constructor(
    private readonly dialog: MatDialog,
    private readonly extensionService: ExtensionService,
    private readonly gaService: GaService,
    @Inject('ModelLoaderService')
    private readonly modelLoaderService: ModelLoaderServiceInterface,
    private readonly newVersionService: NewVersionService,
    private readonly route: ActivatedRoute,
    private readonly router: Router,
    private readonly serverDirectorService: ServerDirectorService,
    private readonly settingsService: SettingsService,
    private readonly snackBar: MatSnackBar,
    readonly threejsService: ThreejsService,
    private readonly urlService: UrlService,
  ) {
    // Explain how to fix it when the server rejects the page's access token
    // (only the external version uses the token).
    registerApiTokenRejectedHandler((reason) => {
      this.dialog.open<ApiTokenDialog, ApiTokenDialogData>(ApiTokenDialog, {
        data: {reason},
      });
    });

    this.serverDirectorService.init();

    this.loadingExtensions = this.extensionService.loading;
    this.loadedGraphCollections =
      this.modelLoaderService.loadedGraphCollections;
    this.initialUiState = this.urlService.getUiState();

    // Start fetching any server-backed startup configuration in parallel with
    // extension loading; handleExtensionLoaded() awaits this promise.
    void this.urlService.loadStartupConfiguration();

    effect(() => {
      const loading = this.extensionService.loading();
      if (!loading) {
        setTimeout(() => {
          void this.handleExtensionLoaded();
        });
      }
    });

    effect(() => {
      // Push a dummy history state so that we can handle user clicking the
      // back button.
      if (this.loadedGraphCollections() != null) {
        window.history.pushState({ts: Date.now()}, '');
      }
    });

    // Tearing down the visualizer (back button, re-running adapters) drops the
    // node data and sync mappings it held, so startup data must apply again.
    let hadLoadedGraphCollections = false;
    effect(() => {
      const hasLoadedGraphCollections = this.loadedGraphCollections() != null;
      if (hadLoadedGraphCollections && !hasLoadedGraphCollections) {
        untracked(() => {
          this.resetStartupVisualizerState();
        });
      }
      hadLoadedGraphCollections = hasLoadedGraphCollections;
    });

    // Check if we are in benchmark mode.
    const params = new URLSearchParams(document.location.search);
    this.benchmark = params.get('benchmark') === '1';

    // Remote node data paths encoded in the url.
    this.remoteNodeDataPaths = this.urlService.getNodeDataSources();
    this.remoteNodeDataTargetModels = this.urlService.getNodeDataTargets();

    // Sync navigation.
    this.syncNavigation = this.urlService.getSyncNavigation();
    console.warn('[Model Explorer startup] HomePage initialized', {
      benchmark: this.benchmark,
      initialUiStatePanes: this.initialUiState?.paneStates?.length ?? 0,
      remoteNodeDataPaths: this.remoteNodeDataPaths.length,
      remoteNodeDataTargetModels: this.remoteNodeDataTargetModels.length,
      syncMode: this.syncNavigation?.mode,
    });
  }

  ngAfterViewInit() {
    if (this.modelSourceInput) {
      this.hasUploadedModels = this.modelSourceInput.hasUploadedModels;
      this.shareButtonTooltip = computed<string>(() =>
        this.hasUploadedModels()
          ? 'Share is not available for uploaded models'
          : 'Share',
      );
    }
  }

  @HostListener('window:popstate', ['$event'])
  handlePopState(event: Event) {
    // Set loaded graph collection to null when user clicks the back button
    // in browser, which will destroy the model graph visualizer component
    // and show the home page.
    this.loadedGraphCollections.set(undefined);

    // Clear ui state.
    this.initialUiState = undefined;

    // Clear query parameters.
    setTimeout(() => {
      this.router.navigate([], {
        queryParams: {},
        // Use '' as the params handling method so that the whole query params
        // string will be replaced by the current content of 'queryParams'.
        queryParamsHandling: '',
        replaceUrl: true,
      });
    });
  }

  handleDragOver(event: Event) {
    if (this.loadedGraphCollections() == null) {
      this.dragOver = true;
    }
    event.preventDefault();
  }

  handleDragLeave() {
    this.dragOver = false;
  }

  handleDrop(event: DragEvent) {
    event.preventDefault();
    this.dragOver = false;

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
    this.modelSourceInput.addFiles(files);
  }

  handleClickTitle(refresh = false) {
    if (refresh) {
      this.router.navigate(['/']).then(() => {
        window.location.reload();
      });
    } else {
      // Back to the home page. See handlePopState above.
      window.history.back();
    }
  }

  handleClickSettings(inVisualizationPage = false) {
    const oldVisualizerConfig = this.curConfig;
    const data: SettingsDialogData = {inVisualizationPage};
    const dialogRef = this.dialog.open(SettingsDialog, {
      data,
    });

    // If the settings dialog is opened from the visualization page, handle
    // the changes after it's closed. This involves updating the visualizer
    // config and potentially re-rendering the graph based on which settings
    // have changed.
    if (inVisualizationPage) {
      dialogRef.afterClosed().subscribe(() => {
        const newVisualizerConfig = this.curConfig;
        let canRerender = true;
        let shouldRerunAdapters = false;
        for (const key in newVisualizerConfig) {
          const oldValue = JSON.stringify(
            // tslint:disable-next-line:no-any Allow arbitrary types.
            (oldVisualizerConfig as any)[key],
          );
          const newValue = JSON.stringify(
            // tslint:disable-next-line:no-any Allow arbitrary types.
            (newVisualizerConfig as any)[key],
          );
          if (oldValue !== newValue) {
            if (!CONFIG_KEYS_CAN_RERENDER.has(key)) {
              canRerender = false;
            }
            if (CONFIG_KEYS_SHOULD_RERUN_ADAPTERS.has(key)) {
              shouldRerunAdapters = true;
            }
          }
        }
        this.modelGraphVisualizer?.setVisualizerConfig(newVisualizerConfig);
        // If the config changes require re-running the adapters, set the loaded
        // graph collections to null and re-trigger the model source input to
        // start processing the model source again.
        if (shouldRerunAdapters) {
          this.loadedGraphCollections.set(undefined);
          this.initialUiState = this.curUiState;
          this.modelSourceInput.handleClickViewSelectedModels();
        } else {
          // If the config changes can be applied by re-rendering, re-render
          // the graphs.
          if (canRerender) {
            this.modelGraphVisualizer?.forceRerenderGraphs();
          }
          // Otherwise, restore the loaded graph collections with the new
          // visualizer config and the current ui state.
          else {
            const savedLoadedGraphCollections = this.loadedGraphCollections();
            this.loadedGraphCollections.set(undefined);
            this.initialUiState = this.curUiState;
            setTimeout(() => {
              this.loadedGraphCollections.set(savedLoadedGraphCollections);
            });
          }
        }
      });
    }
  }

  handleClickDismissWelcomeCard() {
    this.settingsService.saveBooleanValue(false, SettingKey.SHOW_WELCOME_CARD);
  }

  handleUiStateChanged(uiState: VisualizerUiState) {
    this.curUiState = uiState;
    this.urlService.setUiState(uiState);
  }

  async handleModelGraphProcessed(event: ModelGraphProcessedEvent) {
    try {
      if (this.modelGraphVisualizer !== this.startupStateVisualizer) {
        this.resetStartupVisualizerState();
        this.startupStateVisualizer = this.modelGraphVisualizer;
      }

      const modelName = event.modelGraph.collectionLabel;
      console.warn('[Model Explorer startup] Model graph processed', {
        graphId: event.modelGraph.id,
        collectionLabel: modelName,
        remoteNodeDataPaths: this.remoteNodeDataPaths.length,
        syncMode: this.syncNavigation?.mode,
      });
      let loadPromise = this.collectionNodeDataLoadPromises.get(modelName);
      if (!loadPromise) {
        const newLoadPromise = this.loadStartupNodeDataForCollection(
          event,
          modelName,
        );
        this.collectionNodeDataLoadPromises.set(modelName, newLoadPromise);
        // Forget a failed load so the next graph of this collection retries.
        void newLoadPromise.catch(() => {
          if (
            this.collectionNodeDataLoadPromises.get(modelName) ===
            newLoadPromise
          ) {
            this.collectionNodeDataLoadPromises.delete(modelName);
          }
        });
        loadPromise = newLoadPromise;
      }
      await loadPromise;

      this.applyDefaultNodeDataRun(event);

      if (this.syncNavigation) {
        console.warn('[Model Explorer startup] Loading sync navigation data', {
          graphId: event.modelGraph.id,
          collectionLabel: modelName,
          syncMode: this.syncNavigation.mode,
        });

        const startupSyncData = this.urlService.getStartupSyncData();
        const syncNavigationService =
          this.modelGraphVisualizer?.syncNavigationService;
        if (
          startupSyncData !== undefined &&
          syncNavigationService != null &&
          !this.startupSyncDataApplied
        ) {
          this.startupSyncDataApplied = true;
          syncNavigationService.updateSyncNavigationData(
            this.syncNavigation.mode,
            startupSyncData,
          );
        }
        await this.modelGraphVisualizer?.syncNavigationService.loadSyncNavigationDataFromEvent(
          this.syncNavigation,
        );
      }
    } catch (err) {
      console.error('Failed to process model graph startup data:', err);
    }
  }

  private async loadStartupNodeDataForCollection(
    event: ModelGraphProcessedEvent,
    modelName: string,
  ): Promise<void> {
    if (this.remoteNodeDataPaths && this.remoteNodeDataPaths.length > 0) {
      const curNodeDataPaths: string[] = [];
      for (let i = 0; i < this.remoteNodeDataPaths.length; i++) {
        const path = this.remoteNodeDataPaths[i];
        const targetModel = this.remoteNodeDataTargetModels[i] || '';
        if (targetModel === '' || targetModel === modelName) {
          curNodeDataPaths.push(path);
        }
      }
      if (curNodeDataPaths.length > 0) {
        await this.modelGraphVisualizer?.loadRemoteNodeDataPaths(
          curNodeDataPaths,
          event.modelGraph,
        );
      }
    }

    const inlineEntries = this.urlService.getInlineNodeDataEntries();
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
      this.modelGraphVisualizer?.addNodeDataProviderDataWithGraphIndex(
        graphDataName,
        entry.data,
        event.paneIndex,
      );
    }
  }

  private resetStartupVisualizerState() {
    this.collectionNodeDataLoadPromises.clear();
    this.defaultRunAppliedPaneKeys.clear();
    this.startupSyncDataApplied = false;
    this.startupStateVisualizer = undefined;
  }

  private applyDefaultNodeDataRun(event: ModelGraphProcessedEvent) {
    const defaultRun = this.urlService.getDefaultNodeDataRun();
    if (!defaultRun || !this.modelGraphVisualizer) {
      return;
    }
    const modelName = event.modelGraph.collectionLabel;
    if (defaultRun.targetModel && defaultRun.targetModel !== modelName) {
      return;
    }
    const paneId = this.modelGraphVisualizer.appService.getPaneIdByIndex(
      event.paneIndex,
    );
    if (!paneId) {
      return;
    }
    const paneKey = `${paneId}\x00${modelName}`;
    if (this.defaultRunAppliedPaneKeys.has(paneKey)) {
      return;
    }
    const runs = Object.values(
      this.modelGraphVisualizer.nodeDataProviderExtensionService.runs(),
    );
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
    this.modelGraphVisualizer.appService.setSelectedNodeDataProviderRunId(
      paneId,
      matchingRun.runId,
    );
  }

  handleRemoteNodeDataPathsChanged(paths: string[]) {
    this.urlService.setNodeDataSources(paths);
  }

  handleSyncNavigationModeChanged(event: SyncNavigationModeChangedEvent) {
    this.urlService.setSyncNavigation(event);
  }

  handleClickShowThirdPartyLibraries() {
    this.dialog.open(OpenSourceLibsDialog, {});
  }

  handleClickTheme(themePreference: ThemePreference) {
    this.themeService.setThemePreference(themePreference);
  }

  get showWelcomeCard(): boolean {
    const setting = this.settingsService.getSettingByKey(
      SettingKey.SHOW_WELCOME_CARD,
    );
    if (setting) {
      return this.settingsService.getBooleanValue(setting);
    }
    return true;
  }

  get curConfig(): VisualizerConfig {
    const showTfliteConsts =
      this.route.snapshot.queryParams['show_tflite_consts'] === '1';
    const edgeColor = this.settingsService.getStringValue(SETTING_EDGE_COLOR);
    const startupSyncData = this.urlService.getStartupSyncData();
    return {
      nodeLabelsToHide: this.settingsService
        .getStringValue(SETTING_HIDE_OP_NODES_WITH_LABELS)
        .split(',')
        .map((s) => s.trim())
        .filter(
          (s) =>
            s !== '' &&
            (!showTfliteConsts ||
              (showTfliteConsts &&
                s !== 'pseudo_const' &&
                s !== 'pseudo_qconst')),
        ),
      artificialLayerNodeCountThreshold: this.settingsService.getNumberValue(
        SETTING_ARTIFACIAL_LAYER_NODE_COUNT_THRESHOLD,
      ),
      opNodeLabelFontSize: this.settingsService.getNumberValue(
        SETTING_OP_NODE_LABEL_FONT_SIZE,
      ),
      groupNodeLabelFontSize: this.settingsService.getNumberValue(
        SETTING_LAYER_NODE_LABEL_FONT_SIZE,
      ),
      edgeLabelFontSize: this.settingsService.getNumberValue(
        SETTING_EDGE_LABEL_FONT_SIZE,
      ),
      infoPanelFontSize: this.settingsService.getNumberValue(
        SETTING_INFO_PANEL_FONT_SIZE,
      ),
      maxEdgeLabelCharCount: this.settingsService.getNumberValue(
        SETTING_MAX_EDGE_LABEL_CHAR_COUNT,
      ),
      edgeColor: this.settingsService.getStringValue(SETTING_EDGE_COLOR),
      edgeColorDarkMode: this.settingsService.getStringValue(
        SETTING_EDGE_COLOR_DARK_MODE,
      ),
      opNodeBgColorLightMode: this.settingsService.getStringValue(
        SETTING_OP_NODE_BG_COLOR_LIGHT_MODE,
      ),
      opNodeBgColorDarkMode: this.settingsService.getStringValue(
        SETTING_OP_NODE_BG_COLOR_DARK_MODE,
      ),
      maxConstValueCount: this.settingsService.getNumberValue(
        SETTING_MAX_CONST_ELEMENT_COUNT_LIMIT,
      ),
      disallowVerticalEdgeLabels: this.settingsService.getBooleanValue(
        SETTING_DISALLOW_VERTICAL_EDGE_LABELS,
      ),
      enableSubgraphSelection: this.urlService.enableSubgraphSelection,
      enableExportToResource: this.urlService.enableExportToResource,
      enableExportSelectedNodes: this.urlService.enableExportSelectedNodes,
      exportSelectedNodesButtonLabel:
        this.urlService.exportSelectedNodesButtonLabel,
      exportSelectedNodesButtonIcon:
        this.urlService.exportSelectedNodesButtonIcon,
      keepLayersWithASingleChild: this.settingsService.getBooleanValue(
        SETTING_KEEP_LAYERS_WITH_A_SINGLE_CHILD,
      ),
      showOpNodeOutOfLayerEdgesWithoutSelecting:
        this.settingsService.getBooleanValue(
          SETTING_SHOW_OP_NODE_OUT_OF_LAYER_EDGES_WITHOUT_SELECTING,
        ),
      highlightLayerNodeInputsOutputs: this.settingsService.getBooleanValue(
        SETTING_HIGHLIGHT_LAYER_NODE_INPUTS_OUTPUTS,
      ),
      hideEmptyNodeDataEntries: this.settingsService.getBooleanValue(
        SETTING_HIDE_EMPTY_NODE_DATA_ENTRIES,
      ),
      showSidePanelOnNodeSelection:
        this.settingsService.getBooleanValue(
          SETTING_SHOW_SIDE_PANEL_ON_NODE_SELECTION,
        ) || undefined,
      svgTextRenderer: this.settingsService.getBooleanValue(
        SETTING_USE_SVG_TEXT_RENDERER,
      ),
      nodeAttrsToHide: this.urlService.nodeAttributesToHide,
      ...(this.urlService.getVisualizerConfig() ?? {}),
      ...(startupSyncData !== undefined
        ? {syncNavigationData: startupSyncData}
        : {}),
    };
  }

  private async handleExtensionLoaded() {
    try {
      await this.urlService.loadStartupConfiguration();
      this.initialUiState = this.urlService.getUiState();
      this.remoteNodeDataPaths = this.urlService.getNodeDataSources();
      this.remoteNodeDataTargetModels = this.urlService.getNodeDataTargets();
      this.syncNavigation = this.urlService.getSyncNavigation();

      // Load models encoded in url or startup configuration.
      const models = this.urlService.getModels();
      console.warn('[Model Explorer startup] Extensions loaded', {
        modelCount: models?.length ?? 0,
        models: models?.map((model) => model.url) ?? [],
      });
      if (models != null && models.length > 0) {
        console.warn('[Model Explorer startup] Starting URL model processing');
        this.modelSourceInput.startProcessingModelSource(models);
      } else {
        console.warn('[Model Explorer startup] No URL models to process');
        this.initialUiState = undefined;
      }
    } catch (err) {
      console.error('Failed to initialize models on extension load:', err);
    }
  }
}
