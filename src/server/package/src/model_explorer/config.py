# Copyright 2024 The AI Edge Model Explorer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

from collections.abc import Mapping
import copy
import json
import os
from typing import Any, TypedDict, Union
from urllib.parse import quote

import requests
from typing_extensions import NotRequired

try:
  import torch
except ImportError:
  torch = None

from .consts import DEFAULT_HOST, DEFAULT_SETTINGS
from .node_data_builder import NodeData
from .types import ModelExplorerGraphs
from .utils import convert_adapter_response

if torch is not None:
  from .pytorch_exported_program_adapter_impl import PytorchExportedProgramAdapterImpl  # pylint: disable=g-import-not-at-top

ModelSource = TypedDict(
    'ModelSource',
    {
        'url': str,
        'adapterId': NotRequired[str],
        'adapterSettings': NotRequired[dict[str, Any]],
    },
)

EncodedUrlData = TypedDict(
    'EncodedUrlData',
    {
        'models': list[ModelSource],
        'nodeData': NotRequired[list[str]],
        'nodeDataTargets': NotRequired[list[str]],
    },
)

StartupNodeDataSourceEntry = TypedDict(
    'StartupNodeDataSourceEntry',
    {'source': str, 'targetModel': NotRequired[str]},
)

StartupNodeDataInlineEntry = TypedDict(
    'StartupNodeDataInlineEntry',
    {'data': dict[str, Any], 'targetModel': NotRequired[str]},
)

StartupNodeDataEntry = Union[
    StartupNodeDataSourceEntry, StartupNodeDataInlineEntry
]

DefaultNodeDataRun = TypedDict(
    'DefaultNodeDataRun',
    {'runName': str, 'targetModel': NotRequired[str]},
)

StartupSyncConfig = TypedDict(
    'StartupSyncConfig',
    {'mode': str, 'data': NotRequired[dict[str, Any]]},
)

# Valid values of SyncNavigationMode in common/sync_navigation.ts.
VALID_SYNC_NAVIGATION_MODES = frozenset({
    'disabled',
    'match_node_id',
    'visualizer_config',
    'from_computer',
    'from_cns',
})

StartupConfiguration = TypedDict(
    'StartupConfiguration',
    {
        'version': int,
        'models': NotRequired[list[ModelSource]],
        'adapterSettings': NotRequired[dict[str, Any]],
        'nodeData': NotRequired[list[StartupNodeDataEntry]],
        'defaultNodeDataRun': NotRequired[DefaultNodeDataRun],
        'uiState': NotRequired[dict[str, Any]],
        'visualizerConfig': NotRequired[dict[str, Any]],
        'sync': NotRequired[StartupSyncConfig],
    },
)


class ModelExplorerConfig:
  """Stores the data to be visualized in Model Explorer."""

  def __init__(self) -> None:
    self.model_sources: list[ModelSource] = []
    # Array of ModelExplorerGraphs or json string.
    self.graphs_list: list[Union[ModelExplorerGraphs, str]] = []
    self.node_data_sources: list[str] = []
    # List of model names to apply node data to. For the meaning of
    # "model name", see comments in `add_node_data_from_path` method below.
    self.node_data_target_models: list[str] = []
    self.node_data_list: list[Union[NodeData, str]] = []
    self.adapter_settings: dict[str, Any] = {}
    self.default_node_data_run: DefaultNodeDataRun | None = None
    self.ui_state: dict[str, Any] | None = None
    self.visualizer_config: dict[str, Any] | None = None
    self.sync_navigation: StartupSyncConfig | None = None
    self.reuse_server_host = ''
    self.reuse_server_port = -1

  def add_model_from_path(
      self,
      path: str,
      adapterId: str = '',  # pylint: disable=invalid-name
      adapter_settings: Mapping[str, Any] | None = None,
  ) -> ModelExplorerConfig:
    """Adds a model path to the config.

    Args:
      path: the model path to add.
      adapterId: the id of the adapter to use. Default is empty string meaning
        it will use the default adapter.
      adapter_settings: optional per-model adapter settings that shallow-merge
        over global `adapter_settings` (per-model keys win).
    """
    # Get the absolute path (after expanding home dir path "~").
    abs_model_path = os.path.abspath(os.path.expanduser(path))

    # Construct model source and add it.
    model_source: ModelSource = {'url': abs_model_path}
    if adapterId != '':
      model_source['adapterId'] = adapterId
    if adapter_settings:
      model_source['adapterSettings'] = copy.deepcopy(dict(adapter_settings))
    self.model_sources.append(model_source)

    return self

  def add_model_from_pytorch(
      self,
      name: str,
      exported_program: 'torch.export.ExportedProgram',
      settings=DEFAULT_SETTINGS,
  ) -> 'ModelExplorerConfig':
    """Adds the given pytorch model.

    Args:
      name: the name of the model for display purpose.
      exported_program: the ExportedProgram from torch.export.export.
      settings: The settings that config the visualization.
    """

    if torch is None:
      raise ImportError(
          '`torch` not found. Please install it via `pip install torch`, '
          'and restart the Model Explorer server.'
      )

    # Convert the given model to model explorer graphs.
    print('Converting pytorch model to model explorer graphs...')
    adapter = PytorchExportedProgramAdapterImpl(exported_program, settings)
    graphs = adapter.convert()
    graphs_index = len(self.graphs_list)
    self.graphs_list.append(graphs)

    # Construct model source.
    #
    # The model source has a special format, in the form of:
    # graphs://{name}/{graphs_index}
    model_source: ModelSource = {'url': f'graphs://{name}/{graphs_index}'}
    self.model_sources.append(model_source)

    return self

  def add_node_data_from_path(
      self, path: str, model_name: Union[str, None] = None
  ) -> 'ModelExplorerConfig':
    """Adds node data file to the config.

    Args:
      path: the path of the node data json file to add.
      model_name: the name of the model. If not set, the node data will be
        applied to the first model added to the config by default.  To set this
        parameter: For non-pytorch model, this should be the name of the model
          file (e.g. model.tflite). For pytorch model, it should be the `name`
          parameter used to call the `add_model_from_pytorch` api.
    """
    # Get the absolute path (after expanding home dir path "~").
    abs_model_path = os.path.abspath(os.path.expanduser(path))

    self.node_data_sources.append(abs_model_path)
    if model_name is None:
      self.node_data_target_models.append('')
    else:
      self.node_data_target_models.append(model_name)

    return self

  def add_node_data(
      self,
      name: str,
      node_data: Union[NodeData, str],
      model_name: Union[str, None] = None,
  ) -> 'ModelExplorerConfig':
    """Adds the given node data object.

    Args:
      name: the name of the NodeData for display purpose.
      node_data: the NodeData object or node data json string to add.
      model_name: the name of the model. If not set, the node data will be
        applied to the first model added to the config by default.  To set this
        parameter: For non-pytorch model, this should be the name of the model
          file (e.g. model.tflite). For pytorch model, it should be the `name`
          parameter used to call the `add_model_from_pytorch` api.
    """
    node_data_index = len(self.node_data_list)
    self.node_data_list.append(node_data)

    # Construct sources.
    #
    # The node data source has a special format, in the form of:
    # node_data://{name}//{index}
    self.node_data_sources.append(f'node_data://{name}/{node_data_index}')
    if model_name is None:
      self.node_data_target_models.append('')
    else:
      self.node_data_target_models.append(model_name)
    return self

  def set_reuse_server(
      self,
      server_host: str = DEFAULT_HOST,
      server_port: Union[int, None] = None,
  ):
    """Makes it to reuse the existing server instead of starting a new one.

    Args:
      server_host: the host of the server to reuse.
      server_port: the port of the server to reuse. If unspecified, it will try
        to find a running server from port 8080 to 8099.
    """
    # Find the server to reuse.
    self.reuse_server_host = server_host
    if server_port is None or server_port < 0:
      self.reuse_server_port = self._find_running_server_port(host=server_host)
    else:
      if self._check_running_server(host=server_host, port=server_port):
        self.reuse_server_port = server_port

    if self.reuse_server_port > 0:
      print(
          'Re-using running server at'
          f' http://{self.reuse_server_host}:{self.reuse_server_port}'
      )
    else:
      print(f'No running server found. Will start a new server.')

    return self

  def set_adapter_settings(
      self, settings: Mapping[str, Any]
  ) -> ModelExplorerConfig:
    """Sets global default adapter settings applied to all models."""
    self.adapter_settings = copy.deepcopy(dict(settings))
    return self

  def set_ui_state(self, ui_state: Mapping[str, Any]) -> ModelExplorerConfig:
    """Sets the initial VisualizerUiState for startup configuration."""
    self.ui_state = copy.deepcopy(dict(ui_state))
    return self

  def set_visualizer_config(
      self, visualizer_config: Mapping[str, Any]
  ) -> ModelExplorerConfig:
    """Sets partial VisualizerConfig overrides for startup configuration."""
    self.visualizer_config = copy.deepcopy(dict(visualizer_config))
    return self

  def set_sync_navigation(
      self, mode: str, data: Mapping[str, Any] | None = None
  ) -> ModelExplorerConfig:
    """Sets the initial Sync Navigation mode and optional mapping data.

    Args:
      mode: A SyncNavigationMode string value (one of
        `VALID_SYNC_NAVIGATION_MODES`).
      data: Optional SyncNavigationData payload dict.

    Returns:
      This config instance for method chaining.

    Raises:
      ValueError: If `mode` is not a recognized SyncNavigationMode value.
    """
    if mode not in VALID_SYNC_NAVIGATION_MODES:
      allowed = ', '.join(sorted(VALID_SYNC_NAVIGATION_MODES))
      raise ValueError(
          f'Unknown sync navigation mode: {mode!r}. Expected one of: {allowed}'
      )
    sync_config: StartupSyncConfig = {'mode': mode}
    if data is not None:
      sync_config['data'] = copy.deepcopy(dict(data))
    self.sync_navigation = sync_config
    return self

  def set_default_node_data_run(
      self, run_name: str, target_model: str | None = None
  ) -> ModelExplorerConfig:
    """Sets the default node data run to select after graphs finish loading.

    Args:
      run_name: Display name of the node data run to select by default.
      target_model: Optional model name (matching `model_name` in
        `add_node_data_from_path`) to scope the default run to.

    Returns:
      This config instance for method chaining.
    """
    run: DefaultNodeDataRun = {'runName': run_name}
    if target_model:
      run['targetModel'] = target_model
    self.default_node_data_run = run
    return self

  def has_startup_configuration(self) -> bool:
    """Returns True when any StartupConfiguration-only field is configured."""
    return (
        bool(self.adapter_settings)
        or any('adapterSettings' in s for s in self.model_sources)
        or self.default_node_data_run is not None
        or self.ui_state is not None
        or self.visualizer_config is not None
        or self.sync_navigation is not None
    )

  def to_startup_configuration(self) -> StartupConfiguration:
    """Converts the config to a StartupConfiguration v1 payload."""
    startup_config: StartupConfiguration = {'version': 1}
    if self.model_sources:
      startup_config['models'] = copy.deepcopy(self.model_sources)
    if self.adapter_settings:
      startup_config['adapterSettings'] = copy.deepcopy(self.adapter_settings)
    if self.node_data_sources:
      node_data_entries: list[StartupNodeDataEntry] = []
      for i, source in enumerate(self.node_data_sources):
        entry: StartupNodeDataSourceEntry = {'source': source}
        if (
            i < len(self.node_data_target_models)
            and self.node_data_target_models[i]
        ):
          entry['targetModel'] = self.node_data_target_models[i]
        node_data_entries.append(entry)
      startup_config['nodeData'] = node_data_entries
    if self.default_node_data_run is not None:
      startup_config['defaultNodeDataRun'] = copy.deepcopy(
          self.default_node_data_run
      )
    if self.ui_state is not None:
      startup_config['uiState'] = copy.deepcopy(self.ui_state)
    if self.visualizer_config is not None:
      startup_config['visualizerConfig'] = copy.deepcopy(self.visualizer_config)
    if self.sync_navigation is not None:
      startup_config['sync'] = copy.deepcopy(self.sync_navigation)
    return startup_config

  def to_url_param_value(self) -> str:
    """Converts the config to the url param value."""
    # Strip per-model adapterSettings to preserve legacy EncodedUrlData shape.
    legacy_models: list[ModelSource] = []
    for source in self.model_sources:
      legacy_model: ModelSource = {'url': source['url']}
      if 'adapterId' in source:
        legacy_model['adapterId'] = source['adapterId']
      legacy_models.append(legacy_model)
    encoded_url_data: EncodedUrlData = {'models': legacy_models}

    if self.node_data_sources:
      encoded_url_data['nodeData'] = self.node_data_sources
    if self.node_data_target_models:
      encoded_url_data['nodeDataTargets'] = self.node_data_target_models

    # Return its json string.
    return quote(json.dumps(encoded_url_data))

  def get_model_explorer_graphs(
      self, index: int
  ) -> Union[ModelExplorerGraphs, str]:
    return self.graphs_list[index]

  def get_node_data(self, index: int) -> Union[NodeData, str]:
    return self.node_data_list[index]

  def has_legacy_url_data(self) -> bool:
    """Returns whether legacy `?data=` URL fields (models/node data) exist."""
    return len(self.model_sources) > 0 or len(self.node_data_sources) > 0

  def has_data_to_encode_in_url(self) -> bool:
    return self.has_legacy_url_data() or self.has_startup_configuration()

  def get_transferrable_data(self) -> dict[str, Any]:
    """Serializes this config into a JSON-compatible dict for server reuse."""
    # Convert the graphs list to a list of strings.
    graphs_list = []
    for graph in self.graphs_list:
      if isinstance(graph, str):
        graphs_list.append(graph)
      else:
        graphs_list.append(json.dumps(convert_adapter_response(graph)))

    transferrable: dict[str, Any] = {
        'graphs_list': json.dumps(graphs_list),
        'model_sources': copy.deepcopy(self.model_sources),
        'node_data_sources': list(self.node_data_sources),
        'node_data_target_models': list(self.node_data_target_models),
    }
    if self.adapter_settings:
      transferrable['adapter_settings'] = copy.deepcopy(self.adapter_settings)
    if self.default_node_data_run is not None:
      transferrable['default_node_data_run'] = copy.deepcopy(
          self.default_node_data_run
      )
    if self.ui_state is not None:
      transferrable['ui_state'] = copy.deepcopy(self.ui_state)
    if self.visualizer_config is not None:
      transferrable['visualizer_config'] = copy.deepcopy(self.visualizer_config)
    if self.sync_navigation is not None:
      transferrable['sync_navigation'] = copy.deepcopy(self.sync_navigation)
    return transferrable

  def set_transferrable_data(self, data: Mapping[str, Any]) -> None:
    """Restores config fields from a transferrable data dict."""
    self.graphs_list = json.loads(data['graphs_list'])
    self.model_sources = copy.deepcopy(list(data['model_sources']))
    self.node_data_sources = list(data['node_data_sources'])
    self.node_data_target_models = list(data['node_data_target_models'])
    self.adapter_settings = copy.deepcopy(
        dict(data.get('adapter_settings') or {})
    )
    default_run = data.get('default_node_data_run')
    self.default_node_data_run = (
        copy.deepcopy(dict(default_run)) if default_run is not None else None
    )
    ui_state = data.get('ui_state')
    self.ui_state = (
        copy.deepcopy(dict(ui_state)) if ui_state is not None else None
    )
    visualizer_config = data.get('visualizer_config')
    self.visualizer_config = (
        copy.deepcopy(dict(visualizer_config))
        if visualizer_config is not None
        else None
    )
    sync_navigation = data.get('sync_navigation')
    self.sync_navigation = (
        copy.deepcopy(dict(sync_navigation))
        if sync_navigation is not None
        else None
    )

  def _find_running_server_port(self, host: str = DEFAULT_HOST) -> int:
    for port in range(8080, 8100):
      if self._check_running_server(host=host, port=port):
        return port
    return -1

  def _check_running_server(self, host: str, port: int) -> bool:
    try:
      resp = requests.get(f'http://{host}:{port}/check_health')
      return resp.status_code == 200 and resp.text == 'model_explorer_ok'
    except:
      return False
