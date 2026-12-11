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

import atexit
import collections
import copy
import hashlib
import http
from importlib import metadata
import json
import logging
import ntpath
import os
import platform
import queue
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from time import sleep
import traceback
from typing import Any, Union
import webbrowser

import portpicker
import requests

import flask

try:
  from IPython import display
except ImportError:
  display = None

from packaging.version import parse
from termcolor import colored, cprint
from watchdog.observers import Observer

from . import auth
from .config import ModelExplorerConfig
from .config import StartupConfiguration
from .consts import (
    DEFAULT_COLAB_HEIGHT,
    DEFAULT_HOST,
    DEFAULT_PORT,
    PACKAGE_NAME,
)
from .extension_manager import ExtensionManager
from .file_change_handler import FileChangeHandler
from .server_directive_dispatcher import ServerDirectiveDispatcher
from .server_director import ServerDirector
from .utils import convert_adapter_response

OSS_WEB_APP_DIR = os.path.join(os.path.dirname(__file__), 'web_app')

_STRIP_CHARS = '. \t\r\n\v\f'
_DEFAULT_UPLOAD_FILENAME = 'no_name'
_MAX_STARTUP_CONFIGS = 32


class _StartupConfigStore:
  """Thread-safe bounded in-memory store for StartupConfiguration payloads."""

  def __init__(self, max_entries: int = _MAX_STARTUP_CONFIGS) -> None:
    self._max_entries = max_entries
    self._entries: collections.OrderedDict[
        str, tuple[str, StartupConfiguration]
    ] = collections.OrderedDict()
    self._id_by_digest: dict[str, str] = {}
    self._lock = threading.Lock()

  def put(self, payload: StartupConfiguration) -> str:
    """Stores `payload` under a random ID, reusing IDs for identical payloads."""
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    with self._lock:
      existing_id = self._id_by_digest.get(digest)
      if existing_id is not None:
        self._entries.move_to_end(existing_id)
        return existing_id
      startup_id = secrets.token_urlsafe(16)
      while startup_id in self._entries:
        startup_id = secrets.token_urlsafe(16)
      self._entries[startup_id] = (digest, copy.deepcopy(payload))
      self._id_by_digest[digest] = startup_id
      while len(self._entries) > self._max_entries:
        evicted_id, (evicted_digest, _) = self._entries.popitem(last=False)
        self._id_by_digest.pop(evicted_digest, None)
        logging.warning(
            'Evicted startup configuration %s (store limit %d reached); older'
            ' tabs referencing this startup id may receive 404 on reload.',
            evicted_id,
            self._max_entries,
        )
    return startup_id

  def get(self, startup_id: str) -> StartupConfiguration | None:
    """Returns a copy of the stored payload, or None if unknown."""
    with self._lock:
      entry = self._entries.get(startup_id)
      if entry is None:
        return None
      return copy.deepcopy(entry[1])


server_directive_dispatcher = ServerDirectiveDispatcher()

# For watching model file changes.
observer: Union[Any, None] = None
observer_started: bool = False
observed_file_paths: set[str] = set()
observed_dir_paths: set[str] = set()
_observer_lock = threading.Lock()


def _print_loaded_extensions(type: str, label: str, all_extensions: list[dict]):
  filtered_extensions = [ext for ext in all_extensions if ext['type'] == type]
  num_extensions = len(filtered_extensions)
  if num_extensions > 0:
    print(
        '\nLoaded'
        f' {num_extensions} {label}{"" if num_extensions == 1 else "s"}:'
    )
    for extension in filtered_extensions:
      print(f' - {extension["name"]}')


def _make_json_response(obj):
  body = json.dumps(obj)
  resp = flask.make_response(body)
  resp.headers['Content-Type'] = 'application/json'
  return resp


def _get_latest_version_from_repo(package_json_url: str) -> str:
  req = requests.get(package_json_url)
  version = parse('0')
  if req.status_code == http.HTTPStatus.OK:
    j = json.loads(req.text.encode('utf-8'))
    releases = j.get('releases', [])
    for release in releases:
      ver = parse(release)
      if not ver.is_prerelease:
        version = max(version, ver)
  return str(version)


def _get_release_from_github(version: str) -> dict:
  # Get release data through github API.
  api_url_base = 'https://api.github.com/repos'
  repo_name = 'google-ai-edge/model-explorer'
  req = requests.get(
      f'{api_url_base}/{repo_name}/releases/tags/model-explorer-v{version}'
  )
  req_json = json.loads(req.text.encode('utf-8'))

  # Construct the search term from platform and cpu architecture for finding
  # asset download url.
  #
  # darwin, linux, etc.
  cur_platform = sys.platform
  # x64_64, arm64, etc.
  cur_mach = platform.machine()
  if cur_mach == 'x86_64':
    cur_mach = 'x64'

  # Find the download url from assets.
  asset_search_term = f'{cur_platform}-{cur_mach}-{version}'
  asset_url = ''
  assets = req_json.get('assets', [])
  for asset in assets:
    browser_download_url = asset.get('browser_download_url', '')
    if asset_search_term in browser_download_url:
      asset_url = browser_download_url
      break

  return {
      'releaseUrl': req_json.get('html_url', ''),
      'desktopAppUrl': f'{asset_url}',
  }


def _print_yellow(x):
  return cprint(x, 'yellow')


def _check_new_version(print_msg=True):
  check_new_version_resp = {
      'version': '',
      'runningVersion': '',
      'releaseUrl': '',
      'desktopAppUrl': '',
  }
  try:
    # Get version from repo.
    repo_version = _get_latest_version_from_repo(
        f'https://pypi.python.org/pypi/{PACKAGE_NAME}/json'
    )

    if repo_version != '0':
      # Compare with the local installed version.
      installed_version = metadata.version(PACKAGE_NAME)
      check_new_version_resp['runningVersion'] = installed_version
      if parse(installed_version) < parse(repo_version):
        check_new_version_resp['version'] = repo_version
        if print_msg:
          _print_yellow(
              f'\n{PACKAGE_NAME} version {repo_version} is available, and you'
              f' are using version {installed_version}.'
          )
          _print_yellow('Consider upgrading via the following command:')
          _print_yellow(f'$ pip install -U {PACKAGE_NAME}')

        # Get the corresponding release data from github.
        github_release = _get_release_from_github(repo_version)
        releaseUrl = github_release['releaseUrl']
        check_new_version_resp['releaseUrl'] = releaseUrl
        check_new_version_resp['desktopAppUrl'] = github_release[
            'desktopAppUrl'
        ]

        if print_msg:
          _print_yellow(f'\nRelease notes: {releaseUrl}')
  except:
    pass
  return check_new_version_resp


def _is_port_in_use(host: str, port: int) -> bool:
  try:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
      return s.connect_ex((host, port)) == 0
  except socket.gaierror:
    print(
        f'"{host}" cannot be resolved. Try using IP address directly:'
        ' model-explorer --host=127.0.0.1'
    )
    sys.exit(1)


def _js(script: str) -> None:
  if display is None:
    raise NotImplementedError(
        'IPython is not available in the current environment. '
        'In-notebook visualization requires IPython to be installed.'
    )
  display.display(display.Javascript(script))


def _read_file_content(path: str) -> str:
  """Reads file content from the given path."""
  expanded_path = os.path.expanduser(path)
  with open(expanded_path, 'r', encoding='utf-8') as f:
    return f.read()


def _serve_static_asset(rel_path: str) -> flask.Response:
  """Serves web_app static assets from package resources or local directory."""
  # Reject absolute paths or directory traversal sequences.
  if os.path.isabs(rel_path) or '..' in rel_path.replace('\\', '/').split('/'):
    flask.abort(404)

  return flask.send_from_directory(OSS_WEB_APP_DIR, rel_path)


def _get_upload_file_path(upload_dir: str, file_name: Union[str, None]) -> str:
  """Returns the path in `upload_dir` to save an uploaded file to.

  The multipart file name is client-controlled, so only its last component is
  kept: `ntpath.basename` splits on both forward slashes and backslashes and
  drops Windows drive prefixes on every platform. Unlike
  `werkzeug.utils.secure_filename`, this keeps non-ASCII names and their
  extensions, which adapters dispatch on.

  Args:
    upload_dir: The directory to save the uploaded file into.
    file_name: The file name sent by the client, if any.

  Returns:
    A path directly inside `upload_dir`.

  Raises:
    ValueError: If the path still resolves outside of `upload_dir`.
  """
  base_name = ntpath.basename(file_name or '')
  # Names made of only dots and whitespace can refer to `upload_dir` or its
  # parent (Windows strips trailing dots and spaces from file names).
  if not base_name.strip(_STRIP_CHARS):
    base_name = _DEFAULT_UPLOAD_FILENAME
  file_path = os.path.join(upload_dir, base_name)
  # Defense in depth, e.g. against a symlink in `upload_dir`.
  real_upload_dir = os.path.realpath(upload_dir)
  if os.path.dirname(os.path.realpath(file_path)) != real_upload_dir:
    raise ValueError(f'Upload file name {file_name!r} escapes {upload_dir}')
  return file_path


def _is_internal_colab() -> bool:
  return False


def _refresh_app_callback():
  # Ask UI to refresh page (by setting url to empty string).
  server_directive_dispatcher.broadcast(
      json.dumps({
          'name': 'refreshPage',
          'url': '',
      })
  )


def _print_auth_disabled_warning():
  cprint(
      '\nWARNING: The access token is disabled. Any web page you visit, and'
      ' anyone who can reach this server, can read your files and run code on'
      ' this machine through it. Only use --disable_auth in a trusted, isolated'
      ' environment.',
      'red',
  )


def start(
    host=DEFAULT_HOST,
    port=DEFAULT_PORT,
    config: Union[ModelExplorerConfig, None] = None,
    no_open_in_browser: bool = False,
    extensions: list[str] = [],
    colab_height: int = DEFAULT_COLAB_HEIGHT,
    cors_host: Union[str, None] = None,
    skip_health_check: bool = False,
    watch: bool = False,
    disable_auth: bool = False,
    auth_token: Union[str, None] = None,
):
  """Starts the local server that serves the web app.

  Args:
    host: The host of the server. Default to localhost.
    port: The port of the server. Default to 8080.
    config: the object that stores the data to be visualized.
    no_open_in_browser: Don't open the web app in browser after server starts.
    extensions: A list of extension module names. Default to empty.
    colab_height: The height of the embedded iFrame when running in colab.
    cors_host: The value of the Access-Control-Allow-Origin header. The header
      won't be present if it is None.
    skip_health_check: Whether to skip the health check after server starts.
    watch: Whether to watch for changes in model files. If `True`, the page will
      automatically refresh when changes are detected.
    disable_auth: Whether to disable the access token that API requests need.
      INSECURE: without it, any web page the user visits, and anyone who can
      reach the server, can read files and run code through the server.
    auth_token: The access token that API requests need: at least 16 characters
      out of A-Z, a-z, 0-9, "_" and "-". A random one is generated if it is
      None. Ignored if `disable_auth` is True.

  Raises:
    ValueError: If `auth_token` is not a valid access token.
  """

  # Don't start the server if user wants to reuse an existing server.
  if (
      config is not None
      and config.reuse_server_host != ''
      and config.reuse_server_port > 0
  ):
    director = ServerDirector(config=config)
    if not director.update_config():
      print(
          'Failed to update the Model Explorer server at'
          f' {config.reuse_server_host}:{config.reuse_server_port}. Note that'
          ' --reuse_server only works with a server started by the same user'
          ' on the same machine.'
      )
    return

  if not disable_auth and auth_token is not None:
    auth.check_token_format(auth_token)

  # Check whether it is running in colab.
  colab = 'google.colab' in sys.modules or os.getenv('COLAB_RELEASE_TAG')
  internal_colab = _is_internal_colab()

  # Check port in non-colab environment.
  if not colab:
    # If default port (8080) is specified, try to find an available port
    # automatically.
    #
    # - First, find a port from 8080 to 8099.
    # - If no available port from that range, pick a random port.
    if port == 8080:
      found_port = False
      for i in range(0, 20):
        port = port + i
        if not _is_port_in_use(host, port):
          found_port = True
          break
      if not found_port:
        port = portpicker.pick_unused_port()
    # If a non-default port is specified, output an error message when port
    # is used.
    else:
      if _is_port_in_use(host, port):
        print(colored(f'port {port} already in use.', 'red'))
        sys.exit(1)

  app = flask.Flask(__name__)

  # The access token that API requests need (None if disabled). See auth.py.
  if disable_auth:
    auth_token = None
    _print_auth_disabled_warning()
  elif auth_token is None:
    auth_token = auth.generate_token()

  # Disable logging from werkzeug.
  #
  # Without this, flask will show a warning about using dev server (which is OK
  # in our usecase).
  logging.getLogger('werkzeug').disabled = True

  # Disable startup messages.
  cli: Any = sys.modules.get('flask.cli')
  if cli is not None:
    cli.show_server_banner = lambda *x: None

  # Print a info message when used in colab.
  if colab:
    print('ℹ️ Please re-run the cell in each new session')
    print()

  # Load extensions.
  print('Loading extensions...')
  extension_manager = ExtensionManager(extensions)
  extension_manager.load_extensions()
  extension_metadata_list = extension_manager.get_extensions_metadata()

  # Print loaded extensions by type.
  _print_loaded_extensions(
      type='adapter', label='adapter', all_extensions=extension_metadata_list
  )
  _print_loaded_extensions(
      type='node_data_provider',
      label='node data provider',
      all_extensions=extension_metadata_list,
  )

  # The handler when a file change is detected.
  _file_change_event_handler = FileChangeHandler(callback=_refresh_app_callback)
  startup_config_store = _StartupConfigStore()

  def _build_config_query_params(
      cfg: ModelExplorerConfig, include_empty_data: bool = False
  ) -> list[str]:
    """Returns legacy `data=` and optional `startup=<id>` query params."""
    params: list[str] = []
    if cfg.has_legacy_url_data() or include_empty_data:
      params.append(f'data={cfg.to_url_param_value()}')
    if cfg.has_startup_configuration():
      startup_id = startup_config_store.put(cfg.to_startup_configuration())
      params.append(f'startup={startup_id}')
    return params

  @app.before_request
  def check_auth_token():
    """Rejects API requests without a valid access token."""
    if auth_token is None or not auth.is_protected_path(flask.request.path):
      return None
    # CORS preflight requests can't carry the token. Flask answers them without
    # running any handler.
    if flask.request.method == 'OPTIONS':
      return None
    provided_token = flask.request.headers.get(auth.AUTH_TOKEN_HEADER)
    if not provided_token and auth.accepts_query_token(flask.request.path):
      provided_token = flask.request.args.get(auth.AUTH_TOKEN_QUERY_PARAM)
    if auth.is_valid_token(auth_token, provided_token):
      return None
    resp = _make_json_response({
        'error': (
            'Missing or invalid Model Explorer access token. Open the URL'
            ' printed by the Model Explorer server.'
        )
    })
    resp.status_code = http.HTTPStatus.UNAUTHORIZED
    return resp

  @app.route('/api/v1/check_new_version')
  def check_new_version():
    """Checks new version."""
    return _make_json_response(_check_new_version(False))

  @app.route('/api/v1/get_extensions')
  def get_extensions():
    """Loads all adapter extensions."""
    return _make_json_response(extension_manager.get_extensions_metadata())

  # Note: using "/api/..." for POST requests is not allowed when running in
  # colab.
  @app.route('/apipost/v1/upload', methods=['POST'])
  def upload_file():
    f = flask.request.files['file']
    tmp_dir = tempfile.mkdtemp()
    try:
      file_path = _get_upload_file_path(tmp_dir, f.filename)
      f.save(file_path)
    except ValueError:
      shutil.rmtree(tmp_dir, ignore_errors=True)
      flask.abort(400)
    except Exception:
      shutil.rmtree(tmp_dir, ignore_errors=True)
      raise
    extension_manager.register_upload_dir(tmp_dir)
    return _make_json_response({'path': file_path})

  @app.route('/api/v1/send_command')
  def send_command():
    cmd_json = json.loads(flask.request.args.get('json', '{}'))
    try:
      resp = extension_manager.run_cmd(cmd_json)
      return _make_json_response(resp)
    except Exception as err:
      traceback.print_exc()
      return _make_json_response({'error': f'{type(err).__name__}: {str(err)}'})
    finally:
      extension_manager.cleanup(cmd_json)

  @app.route('/apipost/v1/send_command', methods=['POST'])
  def send_command_post():
    try:
      resp = extension_manager.run_cmd(flask.request.json)
      return _make_json_response(resp)
    except Exception as err:
      traceback.print_exc()
      return _make_json_response({'error': f'{type(err).__name__}: {str(err)}'})
    finally:
      extension_manager.cleanup(flask.request.json)

  @app.route('/api/v1/load_graphs_json')
  def load_graphs_json():
    if config is None:
      return {}
    graph_index_str = flask.request.args.get('graph_index')
    if graph_index_str is None:
      return {}
    graph_index = int(graph_index_str)
    graphs = config.get_model_explorer_graphs(graph_index)
    if isinstance(graphs, str):
      return _make_json_response(json.loads(graphs))
    else:
      return _make_json_response(convert_adapter_response(graphs))

  @app.route('/api/v1/load_node_data')
  def load_node_data():
    if config is None:
      return {}
    node_data_index_str = flask.request.args.get('node_data_index')
    if node_data_index_str is None:
      return {}
    node_data_index = int(node_data_index_str)
    node_data = config.get_node_data(node_data_index)
    if isinstance(node_data, str):
      json_str = node_data
    else:
      json_str = node_data.to_json_string()
    return _make_json_response({'content': json_str})

  @app.route('/api/v1/startup_config')
  def get_startup_config():
    """Returns the StartupConfiguration stored under the given `id`."""
    startup_id = flask.request.args.get('id', '')
    payload = startup_config_store.get(startup_id) if startup_id else None
    if payload is None:
      resp = _make_json_response(
          {'error': f'Unknown startup configuration id: {startup_id!r}'}
      )
      resp.status_code = http.HTTPStatus.NOT_FOUND
      return resp
    return _make_json_response(payload)

  @app.route('/api/v1/read_text_file')
  def read_text_file():
    path = flask.request.args.get('path')
    if path is None:
      return _make_json_response({'error': 'no file path provided'})
    try:
      content = _read_file_content(path)
      return _make_json_response({'content': content})
    except Exception as err:
      return _make_json_response({'error': str(err)})

  @app.route('/check_health')
  def check_health():
    """Serves check_health request."""
    return 'model_explorer_ok'

  @app.route('/apipost/v1/update_config', methods=['POST'])
  def update_config():
    nonlocal config
    config_data = flask.request.json
    if config_data:
      if config is None:
        config = ModelExplorerConfig()
      config.set_transferrable_data(config_data)

      config_query = '&'.join(
          _build_config_query_params(config, include_empty_data=True)
      )
      # Ask UI to refresh page with the new url.
      server_directive_dispatcher.broadcast(
          json.dumps({
              'name': 'refreshPage',
              'url': auth.add_token_to_url(f'/?{config_query}', auth_token),
          })
      )

    return ''

  @app.route('/apipost/v1/refresh_page', methods=['POST'])
  def refresh_page():
    # Ask UI to refresh page with the new url.
    server_directive_dispatcher.broadcast(
        json.dumps({
            'name': 'refreshPage',
            'url': '',
        })
    )

    return ''

  @app.route('/api/v1/notify_user_provided_model_path')
  def notify_user_provided_model_path():
    if watch:
      path = flask.request.args.get('path')
      if path:
        abs_path = os.path.abspath(os.path.expanduser(path))
        _watch_file_changes(file_path=abs_path)
    return _make_json_response({'status': 'ok'})

  @app.route('/apistream/server_director')
  def server_director_stream():
    def stream():
      directive_queue = server_directive_dispatcher.listen()
      try:
        while True:
          # Try to get a new message.
          try:
            msg = directive_queue.get(block=False)
            yield f'data: {msg}\n\n'
          except queue.Empty:
            # Ignore if there is no new messages.
            pass

          # Keep the connection alive.
          yield ': heartbeat\n\n'
          time.sleep(1)
      except:
        # The client closes the connection (i.e. close the browser tab)
        server_directive_dispatcher.remove_listener(directive_queue)

    headers = {
        'Cache-Control': 'no-cache',
    }
    return flask.Response(
        stream(),
        headers=headers,
        content_type='text/event-stream',
        mimetype='text/event-stream',
    )

  @app.route('/')
  def send_index_html():
    """Serves index.html."""
    return _serve_static_asset('index.html')

  @app.route('/<path:path>')
  def send_static(path):
    """Serves static files."""
    return _serve_static_asset(path)

  @app.after_request
  def add_header(response):
    """Adds headers to all responses."""
    # Don't cache any files.
    response.headers['Cache-Control'] = 'public, max-age=0'
    # Page URLs carry the access token. Don't leak them to other sites.
    response.headers['Referrer-Policy'] = 'no-referrer'
    if cors_host is not None:
      response.headers['Access-Control-Allow-Origin'] = cors_host
      response.headers['Access-Control-Allow-Credentials'] = 'true'
      response.headers['Access-Control-Allow-Headers'] = (
          f'Content-Type, {auth.AUTH_TOKEN_HEADER}'
      )
    return response

  def _watch_file_changes(file_path: str):
    global observer_started
    global observer

    with _observer_lock:
      if file_path in observed_file_paths:
        return

      print(f'Watching file changes for "{file_path}"...')
      observed_file_paths.add(file_path)
      _file_change_event_handler.add_target_file_path(file_path)
      dir_path = os.path.dirname(file_path)

      if dir_path in observed_dir_paths:
        return
      observed_dir_paths.add(dir_path)

      if observer:
        observer.schedule(_file_change_event_handler, dir_path, recursive=False)
        if not observer_started:
          observer.start()
          observer_started = True

  def start_server():
    """Starts the server in non-colab environment."""

    # Watch changes to model files when `--watch` is specified.
    if config is not None and watch:
      print('\nCreating observer for file changes...')

      global observer
      observer = Observer()
      model_files = [
          x['url'] for x in config.model_sources if x['url'].startswith(os.sep)
      ]

      for model_file in model_files:
        _watch_file_changes(file_path=model_file)

    # Let other Model Explorer processes of this user (`--reuse_server`) find
    # the access token of this server.
    if auth_token is not None:
      auth.write_token_file(port, auth_token)
      atexit.register(auth.remove_token_file, port, auth_token)

    app_thread = threading.Thread(
        target=lambda: app.run(host=host, port=port), daemon=True
    )
    app_thread.start()

    # Wait for server to start
    if not skip_health_check:
      while True:
        try:
          response = requests.get(f'http://{host}:{port}/')
        except:
          continue

        if response.status_code == 200:
          break

    # Server is ready.
    server_address = f'http://{host}:{port}'
    url_params: list[str] = []
    if config is not None and config.has_data_to_encode_in_url():
      url_params.extend(_build_config_query_params(config))
    if auth_token is not None:
      url_params.append(auth.token_query_param(auth_token))

    if len(url_params) > 0:
      server_address = f'{server_address}/?{"&".join(url_params)}'
    # Flush immediately so subprocess clients can detect the ready URL even
    # though the server stays alive and stdout may be block-buffered when piped.
    print(
        f'\nStarting Model Explorer server at:\n{server_address}\n\nPress'
        ' Ctrl+C to stop.',
        flush=True,
    )
    if not no_open_in_browser:
      webbrowser.open_new_tab(f'{server_address}')

    # Check installed version vs published version.
    threading.Thread(target=lambda: _check_new_version()).start()

    # Keep server alive.
    try:
      while app_thread.is_alive():
        sleep(1)
    except KeyboardInterrupt:
      print('Stopping server...')
      extension_manager.delete_uploaded_model_dirs()

  def embed_in_colab():
    """Embeds the UI in a colab cell."""
    # Disable scrollbar in iFrame's parent div.
    _js('google.colab.output.setIframeHeight(0, true, {maxHeight: 5000})')

    colab_port = portpicker.pick_unused_port()
    shell = """
      (async () => {
          let url = await google.colab.kernel.proxyPort(%PORT%);
          if ('%HOSTED_RUNTIME%' !== 'True') {
            url = 'http://localhost:' + %PORT% + '/';
          }
          url += '?show_open_in_new_tab=1';
          if ('%DATA_PARAM%' !== '') {
            url += '&%DATA_PARAM%';
          }
          if ('%TOKEN_PARAM%' !== '') {
            url += '&%TOKEN_PARAM%';
          }
          if ('%INTERNAL%' === 'True') {
            url += '&internal_colab=1';
          }
          const iframe = document.createElement('iframe');
          iframe.src = url;
          iframe.setAttribute('width', '100%');
          iframe.setAttribute('height', '%HEIGHT%');
          iframe.setAttribute('frameborder', 0);
          iframe.setAttribute('style', 'border: 1px solid #ccc; box-sizing: border-box; margin-top: 12px;');
          document.body.appendChild(iframe);
        })();
    """
    data_param = ''
    if config is not None and config.has_data_to_encode_in_url():
      data_param = '&'.join(_build_config_query_params(config))
    token_param = ''
    if auth_token is not None:
      token_param = auth.token_query_param(auth_token)
    replacements = [
        ('%PORT%', f'{colab_port}'),
        ('%HOSTED_RUNTIME%', f'{colab}'),
        ('%INTERNAL%', f'{internal_colab}'),
        ('%HEIGHT%', f'{colab_height}'),
        ('%DATA_PARAM%', f'{data_param}'),
        ('%TOKEN_PARAM%', f'{token_param}'),
    ]
    for k, v in replacements:
      shell = shell.replace(k, v)

    threading.Thread(
        target=app.run, kwargs={'host': '::', 'port': colab_port}
    ).start()

    _js(shell)

  if colab:
    embed_in_colab()
  else:
    start_server()
