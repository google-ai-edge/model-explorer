#!/bin/bash

# @license
# Copyright 2024 The Model Explorer Authors. All Rights Reserved.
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

set -euo pipefail

# Build the custom element code and the model explorer code (for worker chunk).
ng build custom_element
ng build model_explorer

shopt -s nullglob
WORKER_FILES=(dist/model_explorer/browser/worker*.js)
shopt -u nullglob
if [[ ${#WORKER_FILES[@]} -eq 0 || ! -f "${WORKER_FILES[0]}" ]]; then
  echo "Error: expected worker bundle under dist/model_explorer/browser/worker*.js" >&2
  exit 1
fi
WORKER_FILE="${WORKER_FILES[0]}"

# Stage embedded assets for the canonical single-file Embeddable Bundle
# (`dist/main_browser.js`). Host opt-outs (`workerScriptPath`,
# `assetFilesBaseUrl`, `iconFontUrl`, `stylesCssText`) continue to take
# precedence whether set before or after loading the script.
STAGE_DIR="dist/custom_element/browser/.embeddable_stage"
cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"
cp -f "${WORKER_FILE}" "${STAGE_DIR}/worker.txt"
cp -f public/static_files/material_icon.woff2 "${STAGE_DIR}/material_icon.woff2"

cat <<'EOF' > "${STAGE_DIR}/embedded_assets_init.mjs"
import workerSource from './worker.txt';
import stylesCssText from '../styles.css';
import iconFontDataUrl from './material_icon.woff2';
import fontRegularPng from '../static_files/FontRegular.png';
import fontMediumPng from '../static_files/FontMedium.png';
import fontBoldPng from '../static_files/FontBold.png';
import iconsPng from '../static_files/icons_20240521.png';
import fontRegularJson from '../static_files/FontRegular.json';
import fontMediumJson from '../static_files/FontMedium.json';
import fontBoldJson from '../static_files/FontBold.json';
import iconsJson from '../static_files/icons_20240521.json';

// Bundle-internal store kept under a well-known Symbol (intentionally absent
// from custom_element/index.d.ts) so internal atlas data never pollutes the
// host-owned `window.modelExplorer` options object.
const EMBEDDED_ASSETS_SYMBOL = Symbol.for(
  'ai-edge-model-explorer.embedded-assets',
);
const embeddedStore = (globalThis[EMBEDDED_ASSETS_SYMBOL] ??= {});

if (!embeddedStore.initialized) {
  embeddedStore.initialized = true;
  embeddedStore.atlases = {
    textures: {
      'FontRegular.png': fontRegularPng,
      'FontMedium.png': fontMediumPng,
      'FontBold.png': fontBoldPng,
      'icons_20240521.png': iconsPng,
    },
    fontInfos: {
      'FontRegular.json': fontRegularJson,
      'FontMedium.json': fontMediumJson,
      'FontBold.json': fontBoldJson,
      'icons_20240521.json': iconsJson,
    },
  };

  const isPlainObject = (value) => {
    if (typeof value !== 'object' || value === null) {
      return false;
    }
    const proto = Object.getPrototypeOf(value);
    return proto === Object.prototype || proto === null;
  };
  const isNonEmptyString = (value) =>
    typeof value === 'string' && value !== '';

  const existing = globalThis.modelExplorer;
  const g = isPlainObject(existing) ? existing : {};
  if (g !== existing) {
    globalThis.modelExplorer = g;
  }
  const hasExplicitAssetBaseUrl = () => isNonEmptyString(g.assetFilesBaseUrl);

  // Keep `workerScriptPath` on `window.modelExplorer` because
  // `src/custom_element/worker_service.ts` reads it directly from there.
  let customWorkerScriptPath = g.workerScriptPath;
  let embeddedWorkerBlobUrl;
  Object.defineProperty(g, 'workerScriptPath', {
    configurable: true,
    enumerable: true,
    get() {
      if (isNonEmptyString(customWorkerScriptPath)) {
        return customWorkerScriptPath;
      }
      if (embeddedWorkerBlobUrl === undefined) {
        embeddedWorkerBlobUrl = URL.createObjectURL(
          new Blob([workerSource], {type: 'text/javascript'}),
        );
      }
      return embeddedWorkerBlobUrl;
    },
    set(value) {
      customWorkerScriptPath = value;
    },
  });

  let customStylesCssText = g.stylesCssText;
  Object.defineProperty(g, 'stylesCssText', {
    configurable: true,
    enumerable: true,
    get() {
      if (isNonEmptyString(customStylesCssText)) {
        return customStylesCssText;
      }
      return hasExplicitAssetBaseUrl() ? undefined : stylesCssText;
    },
    set(value) {
      customStylesCssText = value;
    },
  });

  let customIconFontUrl = g.iconFontUrl;
  Object.defineProperty(g, 'iconFontUrl', {
    configurable: true,
    enumerable: true,
    get() {
      if (isNonEmptyString(customIconFontUrl)) {
        return customIconFontUrl;
      }
      return hasExplicitAssetBaseUrl() ? undefined : iconFontDataUrl;
    },
    set(value) {
      customIconFontUrl = value;
    },
  });
}
EOF

cat <<'EOF' > "${STAGE_DIR}/entry.mjs"
import './embedded_assets_init.mjs';
import '../main.js';
EOF

# Build the self-contained single-file browser bundle (zero network fetch by
# default; compatible with `connect-src 'none'`).
esbuild "${STAGE_DIR}/entry.mjs" \
  --bundle \
  --format=iife \
  --loader:.txt=text \
  --loader:.css=text \
  --loader:.png=dataurl \
  --loader:.woff2=dataurl \
  --loader:.json=json \
  --outfile=dist/custom_element/browser/main_browser.js

# Clear output directories.
DIST_DIR="custom_element_npm/dist"
mkdir -p "${DIST_DIR}"
rm -rf "${DIST_DIR}"/*
mkdir -p "${DIST_DIR}/static_files"

SRC_DIR="custom_element_npm/src"
mkdir -p "${SRC_DIR}"
rm -rf "${SRC_DIR}"/*
mkdir -p "${SRC_DIR}/custom_element"
mkdir -p "${SRC_DIR}/components"

# Copy single-file bundle plus external opt-out assets and TypeScript sources.
cp -rf dist/custom_element/browser/static_files/* "${DIST_DIR}/static_files"
cp -f public/static_files/material_icon.woff2 "${DIST_DIR}/static_files/"
cp -rf dist/custom_element/browser/styles.css "${DIST_DIR}/static_files"
cp -rf dist/custom_element/browser/main.js "${DIST_DIR}/"
cp -rf dist/custom_element/browser/main_browser.js "${DIST_DIR}/"
cp -f "${WORKER_FILE}" "${DIST_DIR}/worker.js"
cp -f src/custom_element/index.d.ts "${SRC_DIR}/custom_element"
cp -rf src/components/visualizer "${SRC_DIR}/components/"
