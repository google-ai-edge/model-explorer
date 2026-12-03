# Model Explorer Visualizer

This npm package provides the core visualizer UI from
[Model Explorer](https://github.com/google-ai-edge/model-explorer) as a
reusable, Shadow-DOM-isolated custom element `<model-explorer-visualizer>`,
enabling easy integration across web apps, Electron, and IDE webviews (such as
VS Code). It offers:

- A self-contained single-file bundle (`dist/main_browser.js`) that embeds the
  layout Web Worker, Angular Material styles, WebGL font atlases, and Material
  Icons font — requiring zero extra static-file hosting and zero network
  requests by default.
- High-performance WebGL rendering and background Web Worker graph layout from
  JSON `GraphCollection` inputs.
- Host-isolated Shadow DOM styling, light/dark themes via `theme` and `--me-*`
  CSS custom properties, and strict Content Security Policy (CSP) support
  (`connect-src 'none'`, `cspNonce`).
- Programmatic APIs for node selection, viewport synchronization, node data
  overlays, and UI events.

<img width="890" alt="screenshot" src="https://raw.githubusercontent.com/google-ai-edge/model-explorer/refs/heads/main/screenshots/main_ui.png">

See how it works in our
[demos](https://github.com/google-ai-edge/model-explorer/tree/main/src/custom_element_demos),
implemented in vanilla JS, vanilla TS, Next.js/React, and Angular.

## Usage

### 1. Install and import

- **Option 1: via `<script>` tag**

  ```html
  <script src="https://unpkg.com/ai-edge-model-explorer-visualizer@latest"></script>
  ```

- **Option 2: via npm**

  ```bash
  npm install ai-edge-model-explorer-visualizer
  ```

  ```typescript
  import 'ai-edge-model-explorer-visualizer';
  ```

### 2. Mount `<model-explorer-visualizer>`

The default `dist/main_browser.js` bundle is self-contained (the worker runs
from an embedded `blob:` URL, styles and font atlases are bundled inline, and
no external `worker.js` or `static_files/` directory needs to be served):

```javascript
const visualizer = document.createElement('model-explorer-visualizer');
visualizer.graphCollections = [...];
visualizer.theme = 'dark'; // 'light' (default) or 'dark'
document.body.appendChild(visualizer);
```

### 3. Content Security Policy (CSP)

The single-file bundle makes **zero network requests** (`fetch()` / XHR) and
works under strict offline CSPs such as VS Code webviews
(`connect-src 'none'`).

Set `window.modelExplorer.cspNonce` **before** loading the bundle so every
injected `<style>` tag carries your page's nonce:

```html
<meta
  http-equiv="Content-Security-Policy"
  content="default-src 'none';
           script-src 'nonce-YOUR_NONCE';
           style-src 'nonce-YOUR_NONCE';
           worker-src blob:;
           img-src data:;
           font-src data:;
           connect-src 'none';"
/>
<script nonce="YOUR_NONCE">
  window.modelExplorer = {cspNonce: 'YOUR_NONCE'};
</script>
<script nonce="YOUR_NONCE" src=".../dist/main_browser.js"></script>
```

**VS Code webview notes:**

- If your CSP disallows `font-src data:`, host
  `dist/static_files/material_icon.woff2` via `webview.asWebviewUri(...)`, add
  `${webview.cspSource}` to `font-src`, and set
  `window.modelExplorer.iconFontUrl = iconFontUri.toString()` (or `'none'` if
  the host page already provides Material Icons).
- Keep `acquireVsCodeApi()` hoisted at top level (called once per webview), and
  pass large graph or startup payloads via `postMessage` instead of
  interpolating raw JSON into inline `<script>` tags.

### 4. Theming & CSS Custom Properties

`<model-explorer-visualizer>` renders inside a Shadow Root and scopes all theme
tokens to `:host` without modifying `document.body` or `document.head`.

- Switch between built-in palettes with `visualizer.theme = 'light' | 'dark'`
  (or `<model-explorer-visualizer theme="dark">`).
- Override individual `--me-*` custom properties directly on the host element,
  then call `visualizer.refreshTheme()` so WebGL re-reads the updated computed
  colors:

```css
model-explorer-visualizer {
  --me-surface-color: #1e1e1e;
  --me-on-surface-color: #e0e0e0;
  --me-primary-color: #8ab4f8;
}
```

```javascript
visualizer.style.setProperty('--me-surface-color', '#181a1f');
visualizer.refreshTheme();
```

**Shadow DOM overlay caveat:** If an ancestor element applies a CSS
`transform`, `filter`, or `perspective`, it creates a new containing block and
fixed-position overlays inside the Shadow Root (menus, dialogs, tooltips,
snackbars) position relative to that ancestor rather than the viewport. Keep
such properties off ancestor containers when viewport-anchored overlays are
needed.

### 5. Customizing Asset Locations (Optional Opt-Out)

For hosts whose CSP forbids `blob:` workers or `data:` assets, `dist/worker.js`
and `dist/static_files/` are still included in the package. Configure
`window.modelExplorer` before loading the bundle — or mutate individual
properties on `window.modelExplorer` afterward — to override any embedded asset
(never reassign `window.modelExplorer = {...}` after the bundle loads, as doing
so replaces the bundle's default embedded asset getters):

```javascript
window.modelExplorer = {
  // Nonce applied to every injected <style> or <link> tag.
  cspNonce: 'YOUR_NONCE',

  // Serve `styles.css`, font atlases, and `material_icon.woff2` from a URL
  // instead of the embedded single-file assets.
  assetFilesBaseUrl: 'https://example.com/model-explorer/static_files',

  // Serve `worker.js` from an explicit same-origin path instead of a `blob:`
  // URL.
  workerScriptPath: '/assets/worker.js',

  // Override Material Icons font URL, or set to 'none' if the host provides it.
  iconFontUrl: 'none',

  // Optional custom CSS text injected into the Shadow Root instead of
  // `styles.css`.
  stylesCssText: undefined,
};
```

## API

### Properties

Set initial properties before adding the element to the DOM (or update reactive
inputs such as `theme` at runtime):

- **`graphCollections`**:
  [`GraphCollection`](https://github.com/google-ai-edge/model-explorer/blob/main/src/ui/src/components/visualizer/common/input_graph.ts)[]

  An array of graph collections to visualize. Each collection represents a
  group of related graphs.

- **`config`**:
  [`VisualizerConfig`](https://github.com/google-ai-edge/model-explorer/blob/main/src/ui/src/components/visualizer/common/visualizer_config.ts)

  Configuration object for customizing visualizer behavior and appearance.

- **`initialUiState`**:
  [`VisualizerUiState`](https://github.com/google-ai-edge/model-explorer/blob/main/src/ui/src/components/visualizer/common/visualizer_ui_state.ts)

  Initial UI state to restore on initialization (selected node, expanded
  layers, pane layout).

- **`theme`**: `'light' | 'dark'` (default: `'light'`)

  Applies the light or dark palette to this element instance.

- **`benchmark`**: `boolean`

  Enables benchmark mode for synthetic performance testing.

### Events

Events are emitted as
[Custom Events](https://developer.mozilla.org/en-US/docs/Web/API/CustomEvent)
on `<model-explorer-visualizer>`:

```typescript
visualizer.addEventListener('selectedNodeChanged', (e) => {
  const customEvent = e as CustomEvent<NodeInfo>;
  console.log(customEvent.detail?.nodeId);
});
```

- **`titleClicked`**: `CustomEvent<void>` — Triggered when the visualizer's
  title is clicked.
- **`uiStateChanged`**: `CustomEvent<VisualizerUiState>` — Triggered when UI
  state (selected node, expanded layers) changes.
- **`modelGraphProcessed`**: `CustomEvent<ModelGraphProcessedEvent>` —
  Triggered when the default graph finishes processing.
- **`selectedNodeChanged`**: `CustomEvent<NodeInfo>` — Triggered when the
  selected node changes.
- **`hoveredNodeChanged`**: `CustomEvent<NodeInfo>` — Triggered when the
  hovered node changes.
- **`doubleClickedNodeChanged`**: `CustomEvent<NodeInfo>` — Triggered when a
  node is double-clicked.

### Methods

- **`refreshTheme`**`()`

  Re-reads computed `--me-*` custom properties and redraws WebGL scenes.

- **`selectNode`**`(nodeId, graphId, collectionLabel?, paneIndex?)`

  Selects the specified node, expanding all its parent layers.

  - `nodeId` (string): The ID of the node to select.
  - `graphId` (string): The ID of the graph containing the node.
  - `collectionLabel` (string, optional): The label of the collection containing
    the node. If omitted, the method searches all collections in the input
    `graphCollections`.
  - `paneIndex` (number, optional): The index of the pane (`0..N-1`) in which to
    select the node. Defaults to 0.

- **`addNodeDataProviderData`**`(name, data, paneIndex?, clearExisting?)`

  Adds node data overlays after `modelGraphProcessed` fires.

  - `name` (string): The name of the data to add.
  - `data`
    ([`NodeDataProviderGraphData`](https://github.com/google-ai-edge/model-explorer/blob/ba82c5ee212d24291962236cea94cc87e65b9a4b/src/ui/src/components/visualizer/common/types.ts#L243)):
    The data to add.
  - `paneIndex` (number, optional): The index of the pane to add data for.
    Defaults to 0.
  - `clearExisting` (boolean, optional): Whether to clear existing data before
    adding new data. Defaults to false.

- **`addNodeDataProviderDataWithGraphIndex`**`(name, data, paneIndex?, clearExisting?)`

  Adds node data overlays indexed by graph index after `modelGraphProcessed`
  fires.

  - `name` (string): The name of the data to add.
  - `data`
    ([`NodeDataProviderData`](https://github.com/google-ai-edge/model-explorer/blob/ba82c5ee212d24291962236cea94cc87e65b9a4b/src/ui/src/components/visualizer/common/types.ts#L347)):
    The data to add.
  - `paneIndex` (number, optional): The index of the pane to add data for.
    Defaults to 0.
  - `clearExisting` (boolean, optional): Whether to clear existing data before
    adding new data. Defaults to false.
