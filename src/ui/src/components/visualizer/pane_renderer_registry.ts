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

import {Injectable} from '@angular/core';
import type {WebglRenderer} from './webgl_renderer';

/**
 * Per-visualizer-instance registry mapping pane IDs to active renderers.
 */
@Injectable()
export class PaneRendererRegistry {
  private readonly renderers = new Map<string, WebglRenderer>();

  register(paneId: string, renderer: WebglRenderer): void {
    this.renderers.set(paneId, renderer);
  }

  unregister(paneId: string, renderer: WebglRenderer): void {
    if (this.renderers.get(paneId) === renderer) {
      this.renderers.delete(paneId);
    }
  }

  get(paneId: string): WebglRenderer | undefined {
    return this.renderers.get(paneId);
  }
}
