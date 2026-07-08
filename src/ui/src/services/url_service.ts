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

import {Injectable} from '@angular/core';
import {Params, Router} from '@angular/router';

import {apiFetch} from '../common/api_auth';
import {SyncNavigationData} from '../components/visualizer/common/sync_navigation';
import {SyncNavigationModeChangedEvent} from '../components/visualizer/common/types';
import {VisualizerConfig} from '../components/visualizer/common/visualizer_config';
import {VisualizerUiState} from '../components/visualizer/common/visualizer_ui_state';

import {
  DefaultNodeDataRun,
  StartupConfiguration,
  StartupNodeDataEntry,
  StartupNodeDataInlineEntry,
  StartupNodeDataSourceEntry,
  resolveModelAdapterSettings,
} from './startup_configuration';

const STARTUP_CONFIG_API_PATH = '/api/v1/startup_config';

/** All URL query parameter keys. */
enum QueryParamKey {
  DATA = 'data',
  // Ephemeral server-side startup config ID (server retains the 32 most recent
  // entries). `updateUrl()` intentionally writes legacy `data=` permalinks and
  // omits `startup=` along with ephemeral startup-only fields
  // (`adapterSettings`, `visualizerConfig`, `defaultNodeDataRun`, and inline
  // sync mapping data) so copied URLs remain self-contained across restarts.
  STARTUP = 'startup',
  RENDERER = 'renderer',
  SHOW_OPEN_IN_NEW_TAB = 'show_open_in_new_tab',
  BENCHMARK = 'benchmark',
  ENABLE_SUBGRAPH_SELECTION = 'ess',
  ENABLE_EXPORT_TO_RESOURCE = 'eetr',
  ENABLE_EXPORT_SELECTED_NODES = 'eesn',
  EXPORT_SELECTED_NODES_BUTTON_LABEL = 'esnbl',
  EXPORT_SELECTED_NODES_BUTTON_ICON = 'esnbi',
  INTERNAL_COLAB = 'internal_colab',
  NODE_ATTRIBUTES_TO_HIDE = 'nath',
}

declare interface OldEncodedUrlData {
  modelUrl: string;
  tfVersion: string;
  deepestExpandedGroupNodeIds?: string[];
  selectedNodeId?: string;
  selectedGraphId?: string;
}

declare interface EncodedUrlData {
  models: ModelSource[];
  nodeData?: string[];
  sync?: SyncNavigationModeChangedEvent;
  // Target model names (e.g. model.tflite) that each of the `nodeData` above
  // is applied to.
  nodeDataTargets?: string[];
  uiState?: VisualizerUiState;
}

/** Model source encoded in url or startup configuration. */
export declare interface ModelSource {
  url: string;
  converterId?: string;
  adapterId?: string;
  adapterSettings?: Record<string, unknown>;
}

function isStartupNodeDataSourceEntry(
  entry: StartupNodeDataEntry,
): entry is StartupNodeDataSourceEntry {
  return (
    entry != null &&
    typeof entry === 'object' &&
    'source' in entry &&
    typeof entry.source === 'string' &&
    entry.source.length > 0
  );
}

function isStartupNodeDataInlineEntry(
  entry: StartupNodeDataEntry,
): entry is StartupNodeDataInlineEntry {
  return (
    entry != null &&
    typeof entry === 'object' &&
    'data' in entry &&
    entry.data != null &&
    typeof entry.data === 'object'
  );
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

/**
 * A service to manage url (permalink) and server-backed startup configurations.
 */
@Injectable({
  providedIn: 'root',
})
export class UrlService {
  private models: ModelSource[] = [];
  private nodeData?: string[] = [];
  private syncNavigation?: SyncNavigationModeChangedEvent;
  private nodeDataTargets?: string[] = [];
  private uiState?: VisualizerUiState;
  private prevQueryParamStr = '';

  private startupConfigId?: string;
  private startupConfiguration?: StartupConfiguration;
  private startupConfigError?: string;
  private startupLoadPromise?: Promise<StartupConfiguration | undefined>;
  private adapterSettings?: Record<string, unknown>;
  private inlineNodeDataEntries: StartupNodeDataInlineEntry[] = [];
  private visualizerConfig?: Partial<VisualizerConfig>;
  private defaultNodeDataRun?: DefaultNodeDataRun;
  private startupSyncData?: SyncNavigationData;

  renderer = 'webgl';
  showOpenInNewTab = false;
  internalColab = false;
  benchmark = false;
  enableSubgraphSelection = false;
  enableExportToResource = false;
  enableExportSelectedNodes = false;
  exportSelectedNodesButtonLabel = '';
  exportSelectedNodesButtonIcon = '';
  nodeAttributesToHide: Record<string, string> = {};

  constructor(private readonly router: Router) {
    this.decodeUrl();
  }

  setModels(models: ModelSource[]) {
    this.models = models;
    this.updateUrl();
  }

  getModels(): ModelSource[] {
    return this.models;
  }

  setUiState(uiState?: VisualizerUiState) {
    this.uiState = uiState;
    this.updateUrl();
  }

  getUiState(): VisualizerUiState | undefined {
    return this.uiState;
  }

  getNodeDataSources(): string[] {
    return this.nodeData || [];
  }

  setNodeDataSources(nodeDataSources: string[]) {
    this.nodeData = nodeDataSources;
    this.updateUrl();
  }

  getSyncNavigation(): SyncNavigationModeChangedEvent | undefined {
    return this.syncNavigation;
  }

  setSyncNavigation(syncNavigation: SyncNavigationModeChangedEvent) {
    this.syncNavigation = syncNavigation;
    this.updateUrl();
  }

  getNodeDataTargets(): string[] {
    return this.nodeDataTargets || [];
  }

  setNodeDataTargets(targets: string[]) {
    this.nodeDataTargets = targets;
    this.updateUrl();
  }

  getStartupConfigId(): string | undefined {
    return this.startupConfigId;
  }

  getStartupConfiguration(): StartupConfiguration | undefined {
    return this.startupConfiguration;
  }

  getStartupConfigError(): string | undefined {
    return this.startupConfigError;
  }

  getAdapterSettings(): Record<string, unknown> | undefined {
    return this.adapterSettings;
  }

  /**
   * Resolves effective startup adapter settings (`{...global, ...perModel}`)
   * only when `modelPath` matches an entry in `startupConfiguration.models`
   * (matched by index + URL first, then by URL). Models added later in the
   * session return `{}` so `SettingsService` values remain authoritative.
   */
  getAdapterSettingsForModel(
    modelPath: string,
    modelIndex?: number,
  ): Record<string, unknown> {
    const startupModels = this.startupConfiguration?.models;
    if (!startupModels || startupModels.length === 0) {
      return {};
    }
    const matchingStartupModel = this.findMatchingStartupModel(
      startupModels,
      modelPath,
      modelIndex,
    );
    if (!matchingStartupModel) {
      return {};
    }
    return resolveModelAdapterSettings(
      this.adapterSettings,
      matchingStartupModel.adapterSettings,
    );
  }

  getInlineNodeDataEntries(): StartupNodeDataInlineEntry[] {
    return this.inlineNodeDataEntries;
  }

  getVisualizerConfig(): Partial<VisualizerConfig> | undefined {
    return this.visualizerConfig;
  }

  getDefaultNodeDataRun(): DefaultNodeDataRun | undefined {
    return this.defaultNodeDataRun;
  }

  getStartupSyncData(): SyncNavigationData | undefined {
    return this.startupSyncData;
  }

  /**
   * Fetches the `StartupConfiguration` referenced by `?startup=<id>`, if
   * present. On success, startup fields take precedence over legacy `?data=`.
   * On 404 or network/parse failure, records the error and preserves any
   * fallback values decoded from `?data=`.
   */
  loadStartupConfiguration(): Promise<StartupConfiguration | undefined> {
    if (!this.startupConfigId) {
      return Promise.resolve(undefined);
    }
    if (!this.startupLoadPromise) {
      this.startupLoadPromise = this.fetchStartupConfiguration(
        this.startupConfigId,
      );
    }
    return this.startupLoadPromise;
  }

  private async fetchStartupConfiguration(
    startupId: string,
  ): Promise<StartupConfiguration | undefined> {
    const url = `${STARTUP_CONFIG_API_PATH}?id=${encodeURIComponent(startupId)}`;
    try {
      const resp = await apiFetch(url);
      if (!resp.ok) {
        const detail = await this.readErrorDetail(resp);
        this.recordStartupError(
          `Failed to load startup configuration (${resp.status})${detail}`,
        );
        return undefined;
      }
      const parsed =
        (await resp.json()) as Partial<StartupConfiguration> | null;
      if (
        parsed == null ||
        typeof parsed !== 'object' ||
        parsed.version !== 1
      ) {
        this.recordStartupError(
          `Unsupported startup configuration version: ${String(parsed?.version)}`,
        );
        return undefined;
      }
      const config = parsed as StartupConfiguration;
      if (!this.applyStartupConfiguration(config)) {
        return undefined;
      }
      return config;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.recordStartupError(
        `Failed to fetch startup configuration: ${message}`,
      );
      return undefined;
    }
  }

  private async readErrorDetail(resp: Response): Promise<string> {
    try {
      const body = (await resp.json()) as {error?: unknown} | null;
      if (body && typeof body.error === 'string' && body.error.length > 0) {
        return `: ${body.error}`;
      }
    } catch {
      // Ignore non-JSON error bodies.
    }
    return '';
  }

  private recordStartupError(message: string) {
    this.startupConfigError = message;
    console.warn(message);
  }

  private applyStartupConfiguration(config: StartupConfiguration): boolean {
    // Validate and derive all fields into locals before mutating any state so
    // malformed payloads leave decoded `?data=` fallbacks completely intact.
    let nextModels: ModelSource[] | undefined;
    if (config.models !== undefined) {
      if (
        !Array.isArray(config.models) ||
        config.models.some(
          (model) => !isPlainRecord(model) || typeof model['url'] !== 'string',
        )
      ) {
        this.recordStartupError(
          'Invalid startup configuration: `models` must be an array of model sources.',
        );
        return false;
      }
      nextModels = config.models;
    }

    let nextAdapterSettings: Record<string, unknown> | undefined;
    if (config.adapterSettings !== undefined) {
      if (!isPlainRecord(config.adapterSettings)) {
        this.recordStartupError(
          'Invalid startup configuration: `adapterSettings` must be an object.',
        );
        return false;
      }
      nextAdapterSettings = config.adapterSettings;
    }

    let nextNodeData: string[] | undefined;
    let nextNodeDataTargets: string[] | undefined;
    let nextInlineNodeDataEntries: StartupNodeDataInlineEntry[] | undefined;
    if (config.nodeData !== undefined) {
      if (!Array.isArray(config.nodeData)) {
        this.recordStartupError(
          'Invalid startup configuration: `nodeData` must be an array.',
        );
        return false;
      }
      const sourceEntries = config.nodeData.filter(
        isStartupNodeDataSourceEntry,
      );
      nextNodeData = sourceEntries.map((entry) => entry.source);
      nextNodeDataTargets = sourceEntries.map(
        (entry) => entry.targetModel ?? '',
      );
      nextInlineNodeDataEntries = config.nodeData.filter(
        isStartupNodeDataInlineEntry,
      );
    }

    let nextSyncNavigation: SyncNavigationModeChangedEvent | undefined;
    let nextStartupSyncData: SyncNavigationData | undefined;
    const hasSync = config.sync !== undefined;
    if (hasSync) {
      if (!isPlainRecord(config.sync)) {
        this.recordStartupError(
          'Invalid startup configuration: `sync` must be an object.',
        );
        return false;
      }
      nextSyncNavigation = {mode: config.sync.mode};
      nextStartupSyncData = config.sync.data;
    }

    this.startupConfiguration = config;
    this.startupConfigError = undefined;
    if (nextModels !== undefined) {
      this.models = nextModels;
    }
    if (nextAdapterSettings !== undefined) {
      this.adapterSettings = nextAdapterSettings;
    }
    if (nextNodeData !== undefined && nextNodeDataTargets !== undefined) {
      this.nodeData = nextNodeData;
      this.nodeDataTargets = nextNodeDataTargets;
      if (nextInlineNodeDataEntries !== undefined) {
        this.inlineNodeDataEntries = nextInlineNodeDataEntries;
      }
    }
    if (config.defaultNodeDataRun !== undefined) {
      this.defaultNodeDataRun = config.defaultNodeDataRun;
    }
    if (config.uiState !== undefined) {
      this.uiState = config.uiState;
    }
    if (config.visualizerConfig !== undefined) {
      this.visualizerConfig = config.visualizerConfig;
    }
    if (hasSync) {
      this.syncNavigation = nextSyncNavigation;
      this.startupSyncData = nextStartupSyncData;
    }
    return true;
  }

  private findMatchingStartupModel(
    sources: ModelSource[],
    modelPath: string,
    modelIndex?: number,
  ): ModelSource | undefined {
    if (
      modelIndex !== undefined &&
      modelIndex >= 0 &&
      modelIndex < sources.length &&
      sources[modelIndex].url === modelPath
    ) {
      return sources[modelIndex];
    }
    return sources.find((source) => source.url === modelPath);
  }

  private updateUrl() {
    const queryParams: Params = {};

    if (!this.benchmark) {
      const legacyModels: ModelSource[] = (this.models ?? []).map(
        ({url, converterId, adapterId}) => ({
          url,
          ...(converterId !== undefined ? {converterId} : {}),
          ...(adapterId !== undefined ? {adapterId} : {}),
        }),
      );
      const data: EncodedUrlData = {
        models: legacyModels,
        nodeData: this.nodeData,
        nodeDataTargets: this.nodeDataTargets,
        uiState: this.uiState,
        sync: this.syncNavigation,
      };
      queryParams[QueryParamKey.DATA] = JSON.stringify(data);
      queryParams[QueryParamKey.RENDERER] = this.renderer;
      queryParams[QueryParamKey.SHOW_OPEN_IN_NEW_TAB] = this.showOpenInNewTab
        ? '1'
        : '0';
      queryParams[QueryParamKey.INTERNAL_COLAB] = this.internalColab
        ? '1'
        : '0';
      queryParams[QueryParamKey.ENABLE_SUBGRAPH_SELECTION] = this
        .enableSubgraphSelection
        ? '1'
        : '0';
      queryParams[QueryParamKey.ENABLE_EXPORT_TO_RESOURCE] = this
        .enableExportToResource
        ? '1'
        : '0';
      queryParams[QueryParamKey.ENABLE_EXPORT_SELECTED_NODES] = this
        .enableExportSelectedNodes
        ? '1'
        : '0';
      if (this.exportSelectedNodesButtonLabel) {
        queryParams[QueryParamKey.EXPORT_SELECTED_NODES_BUTTON_LABEL] =
          this.exportSelectedNodesButtonLabel;
      }
      if (this.exportSelectedNodesButtonIcon) {
        queryParams[QueryParamKey.EXPORT_SELECTED_NODES_BUTTON_ICON] =
          this.exportSelectedNodesButtonIcon;
      }
      if (Object.keys(this.nodeAttributesToHide).length > 0) {
        queryParams[QueryParamKey.NODE_ATTRIBUTES_TO_HIDE] = JSON.stringify(
          this.nodeAttributesToHide,
        );
      }
    } else {
      queryParams[QueryParamKey.BENCHMARK] = '1';
    }

    // Preserve unrecognized parameters.
    const currentParams = new URLSearchParams(document.location.search);
    const recognizedKeys = Object.values(QueryParamKey) as string[];
    currentParams.forEach((value, key) => {
      if (!recognizedKeys.includes(key)) {
        queryParams[key] = value;
      }
    });

    // Dedup url update.
    const curQueryParamsStr = JSON.stringify(queryParams);
    if (curQueryParamsStr === this.prevQueryParamStr) {
      return;
    }
    this.prevQueryParamStr = curQueryParamsStr;

    // Update url.
    this.router.navigate([], {
      queryParams,
      // Use '' as the params handling method so that the whole query params
      // string will be replaced by the current content of 'queryParams'.
      queryParamsHandling: '',
      replaceUrl: false,
    });
  }

  private decodeUrl() {
    console.warn('[Model Explorer startup] Decoding URL', {
      searchLength: document.location.search.length,
    });
    const params = new URLSearchParams(document.location.search);
    const startupId = params.get(QueryParamKey.STARTUP);
    this.startupConfigId =
      startupId != null && startupId !== '' ? startupId : undefined;

    const data = params.get(QueryParamKey.DATA);
    if (data) {
      console.warn('[Model Explorer startup] Found data query param', {
        encodedLength: data.length,
      });
      const json = JSON.parse(data);
      let decodedData = json as EncodedUrlData;

      // Check if the url is from the older version. If so, convert it to the
      // current version.
      const oldDecodedData = json as OldEncodedUrlData;
      if (oldDecodedData.modelUrl != null) {
        decodedData = {
          models: [{url: oldDecodedData.modelUrl}],
          uiState: {
            paneStates: [
              {
                deepestExpandedGroupNodeIds:
                  oldDecodedData.deepestExpandedGroupNodeIds || [],
                selectedNodeId: oldDecodedData.selectedNodeId || '',
                selectedGraphId: oldDecodedData.selectedGraphId || '',
                selectedCollectionLabel: '',
                widthFraction: 1,
              },
            ],
          },
        };
      }

      this.models = Array.isArray(decodedData.models) ? decodedData.models : [];
      this.uiState = decodedData.uiState;
      this.nodeData = decodedData.nodeData;
      this.syncNavigation = decodedData.sync;
      this.nodeDataTargets = decodedData.nodeDataTargets;
      console.warn('[Model Explorer startup] Decoded URL data', {
        models: this.models?.map((model) => model.url),
        nodeDataCount: this.nodeData?.length ?? 0,
        nodeDataTargetCount: this.nodeDataTargets?.length ?? 0,
        hasUiState: this.uiState != null,
        paneStateCount: this.uiState?.paneStates?.length ?? 0,
        syncMode: this.syncNavigation?.mode,
      });
    }

    const renderer = params.get(QueryParamKey.RENDERER);
    this.renderer = renderer || 'webgl';
    this.showOpenInNewTab =
      params.get(QueryParamKey.SHOW_OPEN_IN_NEW_TAB) === '1';
    this.internalColab = params.get(QueryParamKey.INTERNAL_COLAB) === '1';
    this.enableSubgraphSelection =
      params.get(QueryParamKey.ENABLE_SUBGRAPH_SELECTION) === '1';
    this.enableExportToResource =
      params.get(QueryParamKey.ENABLE_EXPORT_TO_RESOURCE) === '1';
    this.enableExportSelectedNodes =
      params.get(QueryParamKey.ENABLE_EXPORT_SELECTED_NODES) === '1';
    this.exportSelectedNodesButtonLabel =
      params.get(QueryParamKey.EXPORT_SELECTED_NODES_BUTTON_LABEL) ?? '';
    this.exportSelectedNodesButtonIcon =
      params.get(QueryParamKey.EXPORT_SELECTED_NODES_BUTTON_ICON) ?? '';
    this.nodeAttributesToHide = JSON.parse(
      params.get(QueryParamKey.NODE_ATTRIBUTES_TO_HIDE) ?? '{}',
    ) as Record<string, string>;
    this.benchmark = params.get(QueryParamKey.BENCHMARK) === '1';
  }
}
