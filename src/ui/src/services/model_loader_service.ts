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

import {Injectable, signal} from '@angular/core';

import {apiFetch} from '../common/api_auth';
import {GRAPHS_MODEL_SOURCE_PREFIX} from '../common/consts';
import {
  AdapterConvertCommand,
  AdapterConvertResponse,
} from '../common/extension_command';
import {ModelLoaderServiceInterface} from '../common/model_loader_service_interface';
import {
  InternalAdapterExtId,
  ModelItem,
  ModelItemStatus,
  ModelItemType,
} from '../common/types';
import {processJson, processUploadedJsonFile} from '../common/utils';
import {
  Graph,
  GraphCollection,
} from '../components/visualizer/common/input_graph';
import {processErrorMessage} from '../components/visualizer/common/utils';

import {ExtensionService} from './extension_service';
import {SettingsService} from './settings_service';
import {resolveModelAdapterSettings} from './startup_configuration';
import {UrlService} from './url_service';

const UPLOAD_API_PATH = '/apipost/v1/upload';
const LOAD_GRAPHS_JSON_API_PATH = '/api/v1/load_graphs_json';
const READ_TEXT_FILE_API_PATH = '/api/v1/read_text_file';
const NOTIFY_USER_PROVIDED_MODEL_PATH =
  '/api/v1/notify_user_provided_model_path';

declare interface UploadResponse {
  path: string;
}

declare interface ReadTextFileResponse {
  content: string;
  error?: string;
}

/**
 * A service to manage model loading related tasks.
 */
@Injectable({
  providedIn: 'root',
})
export class ModelLoaderService implements ModelLoaderServiceInterface {
  // The loaded graph collections
  readonly loadedGraphCollections = signal<GraphCollection[] | undefined>(
    undefined,
  );

  constructor(
    private readonly settingsService: SettingsService,
    readonly extensionService: ExtensionService,
    private readonly urlService: UrlService,
  ) {}

  async loadModels(modelItems: ModelItem[]) {
    console.warn('[Model Explorer startup] loadModels start', {
      itemCount: modelItems.length,
      selectedItems: modelItems
        .filter((item) => item.selected)
        .map((item) => ({path: item.path, type: item.type})),
    });
    // Create tasks for loading models in the given model items.
    const tasks: Array<Promise<GraphCollection[]>> = [];
    for (let i = 0; i < modelItems.length; i++) {
      const modelItem = modelItems[i];
      if (
        modelItem.type === ModelItemType.LOCAL ||
        modelItem.type === ModelItemType.GRAPH_JSONS_FROM_SERVER ||
        modelItem.type === ModelItemType.FILE_PATH
      ) {
        tasks.push(this.loadModel(modelItem, i));
      }
    }

    // Run tasks in parallel and gather results.
    console.warn('[Model Explorer startup] Awaiting model load tasks', {
      taskCount: tasks.length,
    });
    const graphCollectionsList: GraphCollection[][] = await Promise.all(tasks);
    console.warn('[Model Explorer startup] Model load tasks complete', {
      collectionCounts: graphCollectionsList.map((collections) => collections.length),
      graphCounts: graphCollectionsList.map((collections) =>
        collections.reduce((count, collection) => count + collection.graphs.length, 0),
      ),
    });

    // Process error messages.
    for (const modelItem of modelItems) {
      if (modelItem.errorMessage != null) {
        modelItem.errorMessage = processErrorMessage(modelItem.errorMessage);
      }
    }

    // Only set the result if all tasks return non-empty collection list.
    if (
      graphCollectionsList.find((collections) => collections.length === 0) ==
      null
    ) {
      const loadedGraphCollections = graphCollectionsList.flat();
      console.warn('[Model Explorer startup] Setting loaded graph collections', {
        collectionCount: loadedGraphCollections.length,
        collections: loadedGraphCollections.map((collection) => ({
          label: collection.label,
          graphCount: collection.graphs.length,
        })),
      });
      this.loadedGraphCollections.set(loadedGraphCollections);
    }
  }

  async loadModel(
    modelItem: ModelItem,
    modelIndex?: number,
  ): Promise<GraphCollection[]> {
    console.warn('[Model Explorer startup] loadModel start', {
      path: modelItem.path,
      type: modelItem.type,
      adapterId: modelItem.selectedAdapter?.id,
    });
    modelItem.status.set(ModelItemStatus.PROCESSING);
    let result: GraphCollection[] = [];

    // User-entered file path.
    if (modelItem.type === ModelItemType.FILE_PATH) {
      // Send the model path to server for watching its changes if specified.
      try {
        await apiFetch(
          `${NOTIFY_USER_PROVIDED_MODEL_PATH}?path=${encodeURIComponent(modelItem.path)}`,
        );
      } catch (e) {
        // Ignore.
        console.error(e);
      }

      switch (modelItem.selectedAdapter?.id) {
        // Built-in json adapter.
        case InternalAdapterExtId.JSON_LOADER:
          try {
            const fileContent = await this.readTextFile(modelItem.path);
            const fileName = modelItem.path.split('/').pop() || 'untitled';
            const graphs = JSON.parse(fileContent) as Graph[];
            const jsonResult = processJson(fileName, graphs);
            if (jsonResult.error) {
              throw new Error(`Failed to process file: ${jsonResult.error})`);
            }
            if (jsonResult.graphCollections) {
              result = jsonResult.graphCollections;
              if (result.length > 0 && result[0].graphs.length > 0) {
                const graph = result[0].graphs[0];
                graph.modelPath = modelItem.path;
                graph.adapterId = InternalAdapterExtId.JSON_LOADER;
              }
            }
            modelItem.status.set(ModelItemStatus.DONE);
          } catch (e) {
            modelItem.selected = false;
            modelItem.status.set(ModelItemStatus.ERROR);
            modelItem.errorMessage = e as string;
          }
          break;

        // Other adapters. Send request to backend.
        default:
          const filePath = modelItem.path;
          const fileName = filePath.split('/').pop() || 'untitled';
          result = await this.sendConvertRequest(
            modelItem,
            filePath,
            fileName,
            false,
            modelIndex,
          );
          break;
      }
    }
    // Upload or graph jsons from server.
    else {
      const file = modelItem.file!;
      switch (modelItem.selectedAdapter?.id) {
        // This adapter processes json file in browser.
        case InternalAdapterExtId.JSON_LOADER:
          try {
            // Special handling for graphs json specified through backend
            // server.
            if (modelItem.type === ModelItemType.GRAPH_JSONS_FROM_SERVER) {
              // Load the json from backend.
              console.warn('[Model Explorer startup] Loading graphs JSON from server', {
                path: modelItem.path,
              });
              result = await this.loadGraphsFromBackendGraphsJson(
                modelItem.path,
              );
              console.warn('[Model Explorer startup] Loaded graphs JSON from server', {
                path: modelItem.path,
                collectionCount: result.length,
                graphCount: result.reduce(
                  (count, collection) => count + collection.graphs.length,
                  0,
                ),
              });
              modelItem.status.set(ModelItemStatus.DONE);
            }
            // Typical use cases where users pick a json file.
            else {
              result = await processUploadedJsonFile(file);
              if (result.length > 0 && result[0].graphs.length > 0) {
                const graph = result[0].graphs[0];
                graph.modelPath = modelItem.path;
                graph.adapterId = InternalAdapterExtId.JSON_LOADER;
              }
              modelItem.status.set(ModelItemStatus.DONE);
            }
          } catch (e) {
            modelItem.selected = false;
            modelItem.status.set(ModelItemStatus.ERROR);
            modelItem.errorMessage = e as string;
          }
          break;

        // For other adapters
        default:
          // Upload the file
          modelItem.status.set(ModelItemStatus.UPLOADING);
          const {path, error: uploadError} = await this.uploadModelFile(file);
          if (uploadError) {
            modelItem.selected = false;
            modelItem.status.set(ModelItemStatus.ERROR);
            modelItem.errorMessage = uploadError;
            return [];
          }

          // Send request to backend for processing.
          result = await this.sendConvertRequest(
            modelItem,
            path,
            file.name,
            true,
            modelIndex,
          );
          break;
      }
    }

    return result;
  }

  private async readTextFile(path: string): Promise<string> {
    const resp = await apiFetch(`${READ_TEXT_FILE_API_PATH}?path=${path}`);
    const jsonObj = (await resp.json()) as ReadTextFileResponse;
    if (jsonObj.error) {
      throw new Error(`Failed to read file: ${jsonObj.error}`);
    }
    return jsonObj.content;
  }

  private async loadGraphsFromBackendGraphsJson(
    graphPath: string,
  ): Promise<GraphCollection[]> {
    // Get graphs index.
    //
    // graphPath is in the form of graph://{model_name}/{index}. Note that
    // {model_name} might contain "/".
    const partsStr = graphPath.replace(GRAPHS_MODEL_SOURCE_PREFIX, '');
    const lastSlashIndex = partsStr.lastIndexOf('/');
    const name = partsStr.substring(0, lastSlashIndex);
    const index = Number(partsStr.substring(lastSlashIndex + 1));

    console.warn('[Model Explorer startup] Fetching backend graphs JSON', {
      index,
    });

    const resp = await apiFetch(
      `${LOAD_GRAPHS_JSON_API_PATH}?graph_index=${index}`,
    );

    console.warn('[Model Explorer startup] Backend graphs JSON response', {
      index,
      ok: resp.ok,
      status: resp.status,
    });

    const json = (await resp.json()) as AdapterConvertResponse;
    const result = this.processAdapterConvertResponse(
      json,
      name,
      InternalAdapterExtId.JSON_LOADER,
    );

    console.warn('[Model Explorer startup] Processed backend graphs JSON', {
      index,
      collectionCount: result.length,
      graphCount: result.reduce(
        (count, collection) => count + collection.graphs.length,
        0,
      ),
    });

    return result;
  }

  private async uploadModelFile(
    file: File,
  ): Promise<{path: string; error?: string}> {
    const data = new FormData();
    data.append('file', file, file.name);
    const uploadResp = await apiFetch(UPLOAD_API_PATH, {
      method: 'POST',
      body: data,
    });
    if (!uploadResp.ok) {
      console.error(await uploadResp.text());
      return {
        path: '',
        error: 'Failed to upload model. Check console for details',
      };
    } else {
      const path = (JSON.parse(await uploadResp.text()) as UploadResponse).path;
      return {path};
    }
  }

  private async sendConvertRequest(
    modelItem: ModelItem,
    path: string,
    fileName: string,
    deleteAfterConversion: boolean,
    modelIndex?: number,
  ): Promise<GraphCollection[]> {
    let result: GraphCollection[] = [];
    modelItem.status.set(ModelItemStatus.PROCESSING);
    const extensionId = modelItem.selectedAdapter?.id || '';
    const startupAdapterSettings = this.urlService.getAdapterSettingsForModel(
      modelItem.path,
      modelIndex,
    );
    const convertCommand: AdapterConvertCommand = {
      cmdId: 'convert',
      extensionId,
      modelPath: path,
      settings: resolveModelAdapterSettings(
        this.settingsService.getAllSettingsValues(),
        startupAdapterSettings,
      ),
      deleteAfterConversion,
    };
    const {cmdResp, otherError: cmdError} =
      await this.extensionService.sendCommandToExtension<AdapterConvertResponse>(
        convertCommand,
      );
    const error = cmdResp?.error || cmdError;
    if (error) {
      modelItem.selected = false;
      modelItem.status.set(ModelItemStatus.ERROR);
      modelItem.errorMessage = error;
      return [];
    } else if (cmdResp) {
      result = this.processAdapterConvertResponse(
        cmdResp,
        fileName,
        extensionId,
        path,
      );
    }
    modelItem.status.set(ModelItemStatus.DONE);
    return result;
  }

  private processAdapterConvertResponse(
    resp: AdapterConvertResponse,
    fileName: string,
    extensionId: string,
    path = '',
  ): GraphCollection[] {
    if (resp.graphs) {
      for (const graph of resp.graphs) {
        graph.modelPath = path;
        graph.adapterId = extensionId;
      }
      return [{label: fileName, graphs: resp.graphs}];
    } else if (resp.graphCollections) {
      return resp.graphCollections.map((item) => {
        for (const graph of item.graphs) {
          graph.modelPath = path;
          graph.adapterId = extensionId;
        }
        return {
          label: item.label === '' ? fileName : `${fileName} (${item.label})`,
          graphs: item.graphs,
        };
      });
    }
    return [];
  }
}
