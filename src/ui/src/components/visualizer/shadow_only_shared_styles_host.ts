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

import {MediaMatcher} from '@angular/cdk/layout';
import {
  APP_ID,
  CSP_NONCE,
  DOCUMENT,
  Injectable,
  PLATFORM_ID,
  Provider,
  inject,
} from '@angular/core';
import {ɵSharedStylesHost} from '@angular/platform-browser';

/**
 * `SharedStylesHost` subclass for Shadow DOM Custom Elements that ignores
 * `document.head` as a style host so neither root mounting nor dynamically
 * created overlay components (`MatTooltip`, `MatDialog`, `MatSnackBar`) can
 * write `<style>` or `<link>` elements into `document.head`.
 */
@Injectable()
export class ShadowOnlySharedStylesHost extends ɵSharedStylesHost {
  constructor() {
    const doc = inject(DOCUMENT);
    super(
      doc,
      inject(APP_ID),
      inject(CSP_NONCE, {optional: true}),
      inject(PLATFORM_ID),
    );
    this.removeHost(doc.head);
  }

  override addHost(hostNode: Node): void {
    if (
      typeof ShadowRoot === 'undefined' ||
      !(hostNode instanceof ShadowRoot)
    ) {
      return;
    }
    super.addHost(hostNode);
  }
}

/**
 * `MediaMatcher` subclass for Shadow DOM Custom Elements that delegates
 * directly to `window.matchMedia` without appending CDK's WebKit/Blink
 * `<style>` probe into `document.head`.
 */
@Injectable()
export class NoProbeMediaMatcher extends MediaMatcher {
  override matchMedia(query: string): MediaQueryList {
    if (
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function'
    ) {
      return window.matchMedia(query);
    }
    return {
      matches: query === 'all' || query === '',
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    } as MediaQueryList;
  }
}

/**
 * Element-application providers that keep Angular's shared style host and
 * CDK's `MediaMatcher` from writing `<style>` nodes into `document.head`.
 */
export function provideShadowOnlySharedStylesHost(): Provider[] {
  return [
    ShadowOnlySharedStylesHost,
    {provide: ɵSharedStylesHost, useExisting: ShadowOnlySharedStylesHost},
    {provide: MediaMatcher, useClass: NoProbeMediaMatcher},
  ];
}
