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

/** Current viewport state for a rendered pane. */
export declare interface PaneViewport {
  paneIndex: number;
  graphId: string;
  centerX: number;
  centerY: number;
  pixelsPerUnit: number;
  width: number;
  height: number;
}

/** Target viewport coordinates for `setPaneViewport`. */
export declare interface PaneViewportTarget {
  centerX: number;
  centerY: number;
  pixelsPerUnit: number;
  graphId?: string;
}

/** Options for `setPaneViewport`. */
export declare interface SetPaneViewportOptions {
  /**
   * Transition duration in milliseconds, clamped to `0–1000` (default `0`).
   * Forced to `0` when `prefers-reduced-motion: reduce` is active.
   */
  durationMs?: number;
}

/** Options for `fitPaneGraph`. */
export declare interface FitPaneGraphOptions {
  /**
   * Fraction of viewport width/height to fill, clamped to `0.1–1` (default
   * `0.9`).
   */
  padding?: number;
  /**
   * Transition duration in milliseconds, clamped to `0–1000` (default `160`).
   * Forced to `0` when `prefers-reduced-motion: reduce` is active.
   */
  durationMs?: number;
}

/** Options for `focusNodeViewport`. */
export declare interface FocusNodeOptions {
  /** Optional graph ID guard; returns `false` if the pane shows another graph. */
  graphId?: string;
  /** Target scale in pixels per scene unit; defaults to readable framing. */
  zoom?: number;
  /**
   * Maximum scale in pixels per scene unit. Caps `zoom` when set; otherwise
   * defaults to the zoom-fit cap scaled by node label height.
   */
  maxZoom?: number;
  /**
   * Fraction of viewport width/height used when fitting the node (ignored when
   * `zoom` is set), clamped to `0.1–1` (default `0.9`).
   */
  padding?: number;
  /**
   * Vertical node alignment within the viewport (`'center'` default; `'top'`
   * places the node at a fixed 32 px top inset, capped at half the viewport
   * height).
   */
  align?: 'center' | 'top';
  /**
   * Transition duration in milliseconds, clamped to `0–1000` (default `0`).
   * Forced to `0` when `prefers-reduced-motion: reduce` is active.
   */
  durationMs?: number;
}

/** Options for `setPaneSelection`. */
export declare interface SetPaneSelectionOptions {
  syncNavigation?: boolean;
}
