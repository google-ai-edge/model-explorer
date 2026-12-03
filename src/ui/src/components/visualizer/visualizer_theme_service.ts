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

import {ElementRef, Injectable, inject, signal} from '@angular/core';
import {AppService} from './app_service';

/**
 * Color variables that can be used to style the visualizer.
 */
export enum ColorVariable {
  PRIMARY_COLOR = '--me-primary-color',
  PRIMARY_INVERSE_COLOR = '--me-primary-inverse-color',
  ON_PRIMARY_COLOR = '--me-on-primary-color',
  SURFACE_CONTAINER_HIGHEST_COLOR = '--me-surface-container-highest-color',
  SURFACE_CONTAINER_HIGH_COLOR = '--me-surface-container-high-color',
  SURFACE_CONTAINER_COLOR = '--me-surface-container-color',
  SURFACE_CONTAINER_LOW_COLOR = '--me-surface-container-low-color',
  SURFACE_CONTAINER_LOWEST_COLOR = '--me-surface-container-lowest-color',
  ON_SURFACE_COLOR = '--me-on-surface-color',
  ON_SURFACE_VARIANT_COLOR = '--me-on-surface-variant-color',
  ON_SURFACE_LOW_COLOR = '--me-on-surface-low-color',
  ON_SURFACE_INVERSE_COLOR = '--me-on-surface-inverse-color',
  SURFACE_COLOR = '--me-surface-color',
  SURFACE_VARIANT_COLOR = '--me-surface-variant-color',
  PRIMARY_CONTAINER_COLOR = '--me-primary-container-color',
  ON_PRIMARY_CONTAINER_COLOR = '--me-on-primary-container-color',
  SECONDARY_CONTAINER_COLOR = '--me-secondary-container-color',
  ON_SECONDARY_CONTAINER_COLOR = '--me-on-secondary-container-color',
  OUTLINE_COLOR = '--me-outline-color',
  OUTLINE_VARIANT_COLOR = '--me-outline-variant-color',
  OUTLINE_HAIRLINE_COLOR = '--me-outline-hairline-color',
  OUTLINE_HAIRLINE_VARIANT_COLOR = '--me-outline-hairline-variant-color',
  LINK_COLOR = '--me-link-color',
  DISABLED_BUTTON_BG_COLOR = '--me-disabled-button-bg-color',
  DISABLED_BUTTON_COLOR = '--me-disabled-button-color',
  SUCCESS_CONTAINER_COLOR = '--me-success-container-color',
  SUCCESS_TEXT_COLOR = '--me-success-text-color',
  WARNING_CONTAINER_COLOR = '--me-warning-container-color',
  WARNING_TEXT_COLOR = '--me-warning-text-color',
  ERROR_CONTAINER_COLOR = '--me-error-container-color',
  ERROR_TEXT_COLOR = '--me-error-text-color',
  TOOLTIP_BG_COLOR = '--me-tooltip-bg-color',
  BUBBLE_SHADOW = '--me-bubble-shadow',
  EDGE_COLOR = '--me-edge-color',
  EDGE_DIMMED_COLOR = '--me-edge-dimmed-color',
  GROUP_NODE_BG_COLOR1 = '--me-group-node-bg-color1',
  GROUP_NODE_BG_COLOR2 = '--me-group-node-bg-color2',
  GROUP_NODE_BG_COLOR3 = '--me-group-node-bg-color3',
  GROUP_NODE_BG_COLOR4 = '--me-group-node-bg-color4',
  GROUP_NODE_BG_COLOR5 = '--me-group-node-bg-color5',
  GROUP_NODE_BG_COLOR6 = '--me-group-node-bg-color6',
  INCOMING_EDGE_COLOR = '--me-incoming-edge-color',
  INCOMING_EDGE_TEXT_COLOR = '--me-incoming-edge-text-color',
  OUTGOING_EDGE_COLOR = '--me-outgoing-edge-color',
  OUTGOING_EDGE_TEXT_COLOR = '--me-outgoing-edge-text-color',
  IDENTICAL_GROUP_BG_COLOR = '--me-identical-group-bg-color',
  ARTIFICIAL_GROUPS_BORDER_COLOR = '--me-artificial-groups-border-color',
  SEARCH_RESULTS_HIGHLIGHT_COLOR = '--me-search-results-highlight-color',
  ACTIVE_PANEL_BAR_BG_COLOR = '--me-active-panel-bar-bg-color',
  DIFF_ADDED_COLOR = '--me-diff-added-color',
  DIFF_ADDED_BG_COLOR = '--me-diff-added-bg-color',
  DIFF_ADDED_INK_COLOR = '--me-diff-added-ink-color',
  DIFF_DELETED_COLOR = '--me-diff-deleted-color',
  DIFF_DELETED_BG_COLOR = '--me-diff-deleted-bg-color',
  DIFF_DELETED_INK_COLOR = '--me-diff-deleted-ink-color',
  DIFF_MODIFIED_COLOR = '--me-diff-modified-color',
  DIFF_MODIFIED_BG_COLOR = '--me-diff-modified-bg-color',
  DIFF_MODIFIED_INK_COLOR = '--me-diff-modified-ink-color',
  DIFF_TRANSFORMED_COLOR = '--me-diff-transformed-color',
  DIFF_TRANSFORMED_BG_COLOR = '--me-diff-transformed-bg-color',
  DIFF_TRANSFORMED_INK_COLOR = '--me-diff-transformed-ink-color',
}

/** Fallback light-mode hex values when CSS custom properties are unmounted. */
export const LIGHT_COLORS: Partial<Record<ColorVariable, string>> = {
  [ColorVariable.ON_PRIMARY_COLOR]: '#ffffff',
  [ColorVariable.DIFF_ADDED_COLOR]: '#1e8e3e',
  [ColorVariable.DIFF_ADDED_BG_COLOR]: '#e6f4ea',
  [ColorVariable.DIFF_ADDED_INK_COLOR]: '#137333',
  [ColorVariable.DIFF_DELETED_COLOR]: '#d93025',
  [ColorVariable.DIFF_DELETED_BG_COLOR]: '#fce8e6',
  [ColorVariable.DIFF_DELETED_INK_COLOR]: '#c5221f',
  [ColorVariable.DIFF_MODIFIED_COLOR]: '#f29900',
  [ColorVariable.DIFF_MODIFIED_BG_COLOR]: '#fef7e0',
  [ColorVariable.DIFF_MODIFIED_INK_COLOR]: '#a95c00',
  [ColorVariable.DIFF_TRANSFORMED_COLOR]: '#1a73e8',
  [ColorVariable.DIFF_TRANSFORMED_BG_COLOR]: '#e8f0fe',
  [ColorVariable.DIFF_TRANSFORMED_INK_COLOR]: '#174ea6',
};

/** Fallback dark-mode hex values when CSS custom properties are unmounted. */
export const DARK_COLORS: Partial<Record<ColorVariable, string>> = {
  [ColorVariable.ON_PRIMARY_COLOR]: '#062e6f',
  [ColorVariable.DIFF_ADDED_COLOR]: '#5bb974',
  [ColorVariable.DIFF_ADDED_BG_COLOR]: '#1e3a29',
  [ColorVariable.DIFF_ADDED_INK_COLOR]: '#81c995',
  [ColorVariable.DIFF_DELETED_COLOR]: '#ee675c',
  [ColorVariable.DIFF_DELETED_BG_COLOR]: '#3f2222',
  [ColorVariable.DIFF_DELETED_INK_COLOR]: '#f28b82',
  [ColorVariable.DIFF_MODIFIED_COLOR]: '#fcc934',
  [ColorVariable.DIFF_MODIFIED_BG_COLOR]: '#3a2e16',
  [ColorVariable.DIFF_MODIFIED_INK_COLOR]: '#fdd663',
  [ColorVariable.DIFF_TRANSFORMED_COLOR]: '#8ab4f8',
  [ColorVariable.DIFF_TRANSFORMED_BG_COLOR]: '#1c3254',
  [ColorVariable.DIFF_TRANSFORMED_INK_COLOR]: '#aecbfa',
};

/**
 * Service to manage theme for the visualizer.
 */
@Injectable()
export class VisualizerThemeService {
  /** Monotonic counter bumped whenever cached theme colors are invalidated. */
  readonly themeRevision = signal<number>(0);

  private root?: ElementRef<HTMLElement>;
  private colorCache: Record<string, string> = {};

  private readonly appService = inject(AppService);

  init(root: ElementRef<HTMLElement>): void {
    this.root = root;
    this.invalidate();
  }

  /** Clears cached CSS color values so subsequent reads reflect updated tokens. */
  invalidate(): void {
    this.colorCache = {};
  }

  /** Clears cached theme tokens and signals renderers to repaint. */
  refreshTheme(): void {
    this.invalidate();
    this.themeRevision.update((revision) => revision + 1);
  }

  /**
   * Resolves a CSS theme variable on the visualizer root, returning
   * `undefined` when the root is uninitialized or the token is unset.
   */
  getOptionalColor(variable: ColorVariable): string | undefined {
    const cacheKey = `${this.appService.theme()}__${variable}`;
    const cachedColor = this.colorCache[cacheKey];
    if (cachedColor) {
      return cachedColor;
    }
    if (!this.root?.nativeElement) {
      return undefined;
    }
    const resolved = window
      .getComputedStyle(this.root.nativeElement)
      .getPropertyValue(variable)
      .trim();
    if (resolved === '') {
      return undefined;
    }
    this.colorCache[cacheKey] = resolved;
    return resolved;
  }

  getColor(variable: ColorVariable): string {
    const resolved = this.getOptionalColor(variable);
    if (resolved !== undefined) {
      return resolved;
    }
    const palette =
      this.appService.theme() === 'dark' ? DARK_COLORS : LIGHT_COLORS;
    return palette[variable] ?? 'pink';
  }
}
