/**
 * @license
 * Copyright 2026 The Model Explorer Authors. All Rights Reserved.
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

import {InjectionToken} from '@angular/core';

/**
 * Injection token indicating that the visualizer is running in a host-isolated
 * container (such as the `<model-explorer-visualizer>` Custom Element).
 */
export const ME_HOST_ISOLATED = new InjectionToken<boolean>(
  'ME_HOST_ISOLATED',
  {
    factory: () => false,
  },
);

/**
 * Returns the host options object at `globalThis.modelExplorer` when it is a
 * plain object, or `undefined` otherwise.
 *
 * Browsers expose elements with an `id` or `name` attribute as properties of
 * `window`, so markup such as `<a id="modelExplorer">` can stand in for the
 * options object (DOM clobbering). Only plain objects are accepted, which
 * rejects any `Element` or `HTMLCollection` while keeping accessor properties
 * defined on a host-created object.
 */
export function readModelExplorerGlobal(): Record<string, unknown> | undefined {
  const value: unknown = (globalThis as {modelExplorer?: unknown})
    .modelExplorer;
  if (value == null || typeof value !== 'object') {
    return undefined;
  }
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    return undefined;
  }
  return value as Record<string, unknown>;
}

/** Returns `value` when it is a non-empty string, or `undefined` otherwise. */
export function nonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value !== '' ? value : undefined;
}
