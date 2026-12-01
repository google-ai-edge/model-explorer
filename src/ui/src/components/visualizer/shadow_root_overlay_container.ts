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

import {OverlayContainer} from '@angular/cdk/overlay';
import {ElementRef, Injectable, inject} from '@angular/core';

/**
 * Overlay container that mounts `.cdk-overlay-container` directly inside the
 * enclosing `ShadowRoot` so menus, tooltips, dialogs, and snackbars inherit
 * per-instance `:host` `--me-*` tokens and never mutate `document.body` or
 * `document.head`.
 */
@Injectable()
export class ShadowRootOverlayContainer extends OverlayContainer {
  private readonly hostElement = inject(ElementRef<HTMLElement>);

  protected override _createContainer(): void {
    const container = this._document.createElement('div');
    container.classList.add('cdk-overlay-container');
    const host = this.hostElement.nativeElement;
    const rootNode = host.getRootNode?.();
    const targetParent =
      host.shadowRoot ??
      (typeof ShadowRoot !== 'undefined' && rootNode instanceof ShadowRoot
        ? rootNode
        : host);
    targetParent.appendChild(container);
    this._containerElement = container;
  }

  protected override _loadStyles(): void {
    // Structural CDK overlay styles live inside the ShadowRoot stylesheet
    // (`src/custom_element/styles.scss`), avoiding global `<style>` injection
    // into `document.head`.
  }
}
