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

import {Injectable, inject} from '@angular/core';
import {AppService} from './app_service';
import {DEFAULT_NODE_LABEL_HEIGHT} from './common/consts';
import {getNodeLabelHeight, isGroupNode} from './common/utils';
import {PaneRendererRegistry} from './pane_renderer_registry';
import {
  FitPaneGraphOptions,
  FocusNodeOptions,
  PaneViewport,
  PaneViewportTarget,
  SetPaneSelectionOptions,
  SetPaneViewportOptions,
} from './pane_viewport_types';
import type {WebglRenderer} from './webgl_renderer';
import type {WebglRendererThreejsService} from './webgl_renderer_threejs_service';

const MAX_TRANSITION_DURATION_MS = 1000;
const DEFAULT_FIT_DURATION_MS = 160;
const DEFAULT_FIT_PADDING = 0.9;
const MIN_FIT_PADDING = 0.1;
const DEFAULT_FOCUS_PADDING = 0.9;
const DEFAULT_FOCUS_PADDING_TOP = 32;
const REFERENCE_NODE_HEIGHT = 30;
const MAX_FOCUS_NODE_SCREEN_HEIGHT = 45;

interface ResolvedPaneTarget {
  readonly renderer: WebglRenderer;
  readonly container: HTMLElement;
  readonly service: WebglRendererThreejsService;
  readonly paneIndex: number;
}

/**
 * Per-instance viewport, selection, and background bridge service for panes.
 */
@Injectable()
export class PaneViewportService {
  private readonly appService = inject(AppService);
  private readonly paneRendererRegistry = inject(PaneRendererRegistry);

  /** Reads the active viewport metrics of the given pane, or `null` if unavailable. */
  readPaneViewport(paneIndex = 0): PaneViewport | null {
    const target = this.resolveTarget(paneIndex);
    if (!target) {
      return null;
    }
    const {renderer, container, service} = target;
    const pixelsPerUnit = this.getPixelsPerUnit(service);
    if (pixelsPerUnit == null) {
      return null;
    }
    const translate = service.getTranslate();
    return {
      paneIndex: target.paneIndex,
      graphId: renderer.curModelGraph.id,
      centerX: (container.clientWidth / 2 - translate.x) / pixelsPerUnit,
      centerY: (container.clientHeight / 2 - translate.y) / pixelsPerUnit,
      pixelsPerUnit,
      width: container.clientWidth,
      height: container.clientHeight,
    };
  }

  /** Sets the viewport camera center and zoom for the given pane. */
  setPaneViewport(
    viewport: PaneViewportTarget,
    paneIndex = 0,
    options?: SetPaneViewportOptions,
  ): boolean {
    const target = this.resolveTarget(paneIndex);
    if (!target || viewport == null) {
      return false;
    }
    if (
      viewport.graphId != null &&
      viewport.graphId !== target.renderer.curModelGraph.id
    ) {
      return false;
    }
    if (
      !Number.isFinite(viewport.centerX) ||
      !Number.isFinite(viewport.centerY) ||
      !Number.isFinite(viewport.pixelsPerUnit) ||
      viewport.pixelsPerUnit <= 0
    ) {
      return false;
    }
    const {service} = target;
    const extent = service.zoom.scaleExtent();
    const rawScale =
      viewport.pixelsPerUnit * service.convertZFromScreenToScene(1);
    const clampedScale = Math.max(extent[0], Math.min(extent[1], rawScale));
    service.interruptZoom();
    service.centerViewAt(
      viewport.centerX,
      viewport.centerY,
      clampedScale,
      clampTransitionDuration(options?.durationMs, 0),
    );
    return true;
  }

  /** Zooms and centers the given pane to fit its currently rendered graph. */
  fitPaneGraph(paneIndex = 0, options?: FitPaneGraphOptions): boolean {
    const target = this.resolveTarget(paneIndex);
    if (!target) {
      return false;
    }
    const {renderer, service} = target;
    if (
      !Number.isFinite(renderer.currentMinX) ||
      !Number.isFinite(renderer.currentMaxX) ||
      !Number.isFinite(renderer.currentMinZ) ||
      !Number.isFinite(renderer.currentMaxZ) ||
      renderer.currentMaxX <= renderer.currentMinX ||
      renderer.currentMaxZ <= renderer.currentMinZ
    ) {
      return false;
    }
    const padding =
      options?.padding != null && Number.isFinite(options.padding)
        ? Math.max(MIN_FIT_PADDING, Math.min(1, options.padding))
        : DEFAULT_FIT_PADDING;
    service.interruptZoom();
    service.zoomFitGraph(
      padding,
      clampTransitionDuration(options?.durationMs, DEFAULT_FIT_DURATION_MS),
    );
    return true;
  }

  /** Frames the given rendered node in the pane using clean geometry options. */
  focusNodeViewport(
    nodeId: string,
    paneIndex = 0,
    options?: FocusNodeOptions,
  ): boolean {
    const target = this.resolveTarget(paneIndex);
    if (!target || typeof nodeId !== 'string' || nodeId === '') {
      return false;
    }
    const {renderer, container} = target;
    if (
      options?.graphId != null &&
      options.graphId !== renderer.curModelGraph.id
    ) {
      return false;
    }
    const node = renderer.curModelGraph.nodesById[nodeId];
    if (!node || !renderer.isNodeRendered(nodeId)) {
      return false;
    }

    const nodeX = renderer.getNodeX(node);
    const nodeY = renderer.getNodeY(node);
    const nodeWidth = Math.max(1, renderer.getNodeWidth(node));
    const nodeHeight = Math.max(1, renderer.getNodeHeight(node));
    const pixelsPerUnit = this.computeFocusPixelsPerUnit(
      container,
      nodeWidth,
      nodeHeight,
      getNodeLabelHeight(node, this.appService.config()),
      options,
    );
    if (!Number.isFinite(pixelsPerUnit) || pixelsPerUnit <= 0) {
      return false;
    }

    const centerX = nodeX + nodeWidth / 2;
    let centerY = nodeY + nodeHeight / 2;
    if (options?.align === 'top') {
      const paddingTop = Math.min(
        container.clientHeight / 2,
        DEFAULT_FOCUS_PADDING_TOP,
      );
      centerY =
        nodeY + (container.clientHeight / 2 - paddingTop) / pixelsPerUnit;
    }

    return this.setPaneViewport(
      {centerX, centerY, pixelsPerUnit},
      paneIndex,
      options?.durationMs != null
        ? {durationMs: options.durationMs}
        : undefined,
    );
  }

  /** Selects or clears (`''`) a node in the given pane without camera animation. */
  setPaneSelection(
    nodeId: string,
    paneIndex = 0,
    options?: SetPaneSelectionOptions,
  ): boolean {
    const target = this.resolveTarget(paneIndex);
    if (!target || typeof nodeId !== 'string') {
      return false;
    }
    const {renderer} = target;
    const node =
      nodeId === '' ? undefined : renderer.curModelGraph.nodesById[nodeId];
    if (nodeId !== '' && !node) {
      return false;
    }
    this.appService.setNodeToReveal(renderer.paneId, undefined);
    this.appService.selectNode(renderer.paneId, {
      nodeId,
      rendererId: renderer.rendererId,
      isGroupNode: isGroupNode(node),
      triggerNavigationSync: options?.syncNavigation === true,
    });
    return true;
  }

  /**
   * Sets an explicit `#rrggbb` background override for a pane, or restores the
   * theme surface color when `color` is `null`.
   */
  setPaneBackground(color: string | null, paneIndex = 0): boolean {
    const target = this.resolveTarget(paneIndex, /* requireRendered= */ false);
    if (!target) {
      return false;
    }
    return target.service.setCustomBackgroundColor(color);
  }

  private resolveTarget(
    paneIndex: number,
    requireRendered = true,
  ): ResolvedPaneTarget | null {
    if (!Number.isInteger(paneIndex) || paneIndex < 0) {
      return null;
    }
    const pane = this.appService.panes()[paneIndex];
    if (!pane) {
      return null;
    }
    const renderer = this.paneRendererRegistry.get(pane.id);
    if (!renderer) {
      return null;
    }
    const container = renderer.container?.nativeElement;
    const service = renderer.webglRendererThreejsService;
    if (!container || !service) {
      return null;
    }
    if (
      requireRendered &&
      (!container.isConnected ||
        container.clientWidth <= 0 ||
        container.clientHeight <= 0 ||
        !service.camera ||
        !renderer.curModelGraph ||
        renderer.nodesToRender.length === 0)
    ) {
      return null;
    }
    return {renderer, container, service, paneIndex};
  }

  private getPixelsPerUnit(
    service: WebglRendererThreejsService,
  ): number | null {
    const scenePerPixel = service.convertZFromScreenToScene(1);
    if (!Number.isFinite(scenePerPixel) || scenePerPixel <= 0) {
      return null;
    }
    const pixelsPerUnit = service.curScale / scenePerPixel;
    return Number.isFinite(pixelsPerUnit) && pixelsPerUnit > 0
      ? pixelsPerUnit
      : null;
  }

  private computeFocusPixelsPerUnit(
    container: HTMLElement,
    nodeWidth: number,
    nodeHeight: number,
    labelHeight: number,
    options?: FocusNodeOptions,
  ): number {
    if (
      options?.zoom != null &&
      Number.isFinite(options.zoom) &&
      options.zoom > 0
    ) {
      return options.maxZoom != null &&
        Number.isFinite(options.maxZoom) &&
        options.maxZoom > 0
        ? Math.min(options.zoom, options.maxZoom)
        : options.zoom;
    }

    const padding =
      options?.padding != null && Number.isFinite(options.padding)
        ? Math.max(MIN_FIT_PADDING, Math.min(1, options.padding))
        : DEFAULT_FOCUS_PADDING;
    const fitWidthPpu = (container.clientWidth * padding) / nodeWidth;
    const fitHeightPpu = (container.clientHeight * padding) / nodeHeight;
    const fitPpu = Math.min(fitWidthPpu, fitHeightPpu);

    // Match WebglRendererThreejsService.zoomFit's comfortable max-scale cap
    // (30 scene units → at most 45 screen px) while scaling cleanly with custom
    // label heights.
    const defaultMaxPpu =
      (MAX_FOCUS_NODE_SCREEN_HEIGHT / REFERENCE_NODE_HEIGHT) *
      (DEFAULT_NODE_LABEL_HEIGHT / Math.max(1, labelHeight));
    const capPpu =
      options?.maxZoom != null &&
      Number.isFinite(options.maxZoom) &&
      options.maxZoom > 0
        ? options.maxZoom
        : defaultMaxPpu;
    return Math.min(fitPpu, capPpu);
  }
}

function clampTransitionDuration(
  durationMs: number | undefined,
  fallback: number,
): number {
  if (
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  ) {
    return 0;
  }
  if (durationMs == null || !Number.isFinite(durationMs)) {
    return fallback;
  }
  return Math.max(0, Math.min(MAX_TRANSITION_DURATION_MS, durationMs));
}
