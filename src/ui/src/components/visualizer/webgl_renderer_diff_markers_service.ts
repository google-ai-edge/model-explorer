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

import * as three from 'three';

import {SyncNavigationData} from './common/sync_navigation';
import {FontWeight} from './common/types';
import {isGroupNode, isOpNode} from './common/utils';
import {CollapsedGroupDiffRollup, DiffStateKind} from './diff_state_service';
import {ColorVariable} from './visualizer_theme_service';
import {WebglRenderer} from './webgl_renderer';
import {WebglRendererThreejsService} from './webgl_renderer_threejs_service';
import {
  RoundedRectangleData,
  WebglRoundedRectangles,
} from './webgl_rounded_rectangles';
import {LabelData, WebglTexts} from './webgl_texts';

const THREE = three;

const OP_MARKER_SIZE = 14;
const MODIFIED_DOT_SIZE = 8;
const ACTIVE_MODIFIED_DOT_SIZE = 9.5;
const ROLLUP_PILL_HEIGHT = 14;
const ROLLUP_MIN_WIDTH = 24;
const ROLLUP_MODIFIED_MIN_WIDTH = 22;
const ROLLUP_MODIFIED_DOT_SIZE = 5.5;
const ROLLUP_MODIFIED_DOT_GAP = 2.8;
const MARKER_HALO_PADDING = 1.4;
const FAR_OP_MARKER_SIZE = 20;
const FAR_MODIFIED_DOT_SIZE = 10;
const FAR_ROLLUP_PILL_WIDTH = 28;
const FAR_ROLLUP_PILL_HEIGHT = 16;
const FAR_ROLLUP_MODIFIED_WIDTH = 22;
const FAR_ROLLUP_MODIFIED_HEIGHT = 12;
const Y_HALO_BASE = 93.05;
const Y_FRONT_CIRCLE_BASE = 93.08;
const Y_ROLLUP_DOT_BASE = 93.1;
const Y_TEXT_BASE = 93.12;
const Y_INDEX_STEP = 1e-6;
const OCCUPANCY_PADDING = 2;

// Exact world-space geometry of native top-right / top-left node chrome used
// for capsule-to-rounded-rect collision avoidance:
// - Right-side subgraph indicator (`WebglRenderer.renderNodes`): 14x14 rounded
//   rect at `[x + width + 2, x + width + 16] x [y, y + 14]`, corner radius 4.
// - Subgraph-selection checkbox/count pill (`WebglRendererSubgraphSelectionService`):
//   `W x 14` capsule centered at `(x + width, y)`, corner radius 7.
// - Top-left IO picker (`WebglRendererIoHighlightService`): `40 x 14` capsule
//   at `[x, x + 40] x [y - 10.5, y + 3.5]`.
// - Collapsed group `more_vert` glyph: centered at `y + 11.5`, top at `y + 6.5`.
const SUBGRAPH_ICON_GAP_X = 2;
const SUBGRAPH_ICON_SIZE = 14;
const SUBGRAPH_ICON_CORNER_RADIUS = 4;
const SUBGRAPH_ICON_CLEARANCE = 1.5;
const SUBGRAPH_SELECTION_HEIGHT = 14;
const SUBGRAPH_SELECTION_OP_CLEARANCE = 2;
const SUBGRAPH_SELECTION_GROUP_CLEARANCE = 2.5;
const ROLLUP_TOP_Y_OFFSET = -2;
const IO_PICKER_OBSTACLE_WIDTH = 40;
const IO_PICKER_OBSTACLE_HEIGHT = 14;
const TOP_LEFT_CHIP_CLEARANCE = 2;
const GROUP_OVERFLOW_GLYPH_HALF_W = 3;
const GROUP_OVERFLOW_GLYPH_TOP_OFFSET = 6.5;
const GROUP_OVERFLOW_GLYPH_HEIGHT = 10;
const GROUP_OVERFLOW_GLYPH_CLEARANCE = 1.5;

const STATE_GLYPH: Partial<
  Record<Exclude<DiffStateKind, 'unchanged'>, string>
> = {
  'added': 'A',
  'deleted': 'D',
  'transformed': 'T',
};

const STATE_LABEL: Record<Exclude<DiffStateKind, 'unchanged'>, string> = {
  'added': 'Added',
  'deleted': 'Deleted',
  'modified': 'Modified',
  'transformed': 'Transformed',
};

/** Metadata for one rendered v2 diff corner marker (op or collapsed group). */
export interface RenderedDiffMarkerInfo {
  readonly id: string;
  readonly nodeId: string;
  readonly isGroupNode: boolean;
  readonly state: Exclude<DiffStateKind, 'unchanged'>;
  readonly active: boolean;
  readonly bound: {
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
  };
  readonly tooltip: string;
}

/** Axis-aligned scene rectangle reserved in edge tensor occupancy grids. */
export interface DiffMarkerOccupancyRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Rounded-rectangle scene obstacle avoided when placing top-right diff markers. */
export interface DiffMarkerObstacle {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly cornerRadius: number;
  readonly clearance: number;
  /** Which side of the node owns this obstacle (`'right'` shifts left; `'left'` lifts up). */
  readonly anchor: 'right' | 'left';
}

/**
 * Renders top-right GM3 corner diff status markers (`A`, `D`, flat amber dot,
 * `T`) for Diff States v2 op nodes and single-capsule count rollups (`T 5`,
 * `A 2`, `D 1`, or amber dot + count) for collapsed group nodes.
 */
export class WebglRendererDiffMarkersService {
  readonly markerHalos: WebglRoundedRectangles;
  readonly markerCircles: WebglRoundedRectangles;
  readonly markerCirclesFar: WebglRoundedRectangles;
  readonly markerTexts: WebglTexts;

  private readonly webglRendererThreejsService: WebglRendererThreejsService;
  private readonly markersById = new Map<string, RenderedDiffMarkerInfo>();
  private occupancyRects: DiffMarkerOccupancyRect[] = [];
  private textsVisible = true;
  private hoveredMarkerId = '';

  constructor(private readonly webglRenderer: WebglRenderer) {
    this.webglRendererThreejsService =
      webglRenderer.webglRendererThreejsService;
    this.markerHalos = new WebglRoundedRectangles(
      99,
      this.webglRenderer.visualizerThemeService,
    );
    this.markerCircles = new WebglRoundedRectangles(
      99,
      this.webglRenderer.visualizerThemeService,
    );
    this.markerCirclesFar = new WebglRoundedRectangles(
      99,
      this.webglRenderer.visualizerThemeService,
    );
    this.markerTexts = new WebglTexts(this.webglRenderer.threejsService);
  }

  /** Renders all v2 diff corner markers for currently visible nodes in `paneIndex`. */
  renderDiffMarkers(
    paneIndex: number,
    syncData?: SyncNavigationData,
    activeNodeIds?: ReadonlySet<string>,
  ): void {
    this.clear();

    const curModelGraph = this.webglRenderer.curModelGraph;
    const diffStateService = this.webglRenderer.diffStateService;
    if (!curModelGraph || !diffStateService || !diffStateService.isActive()) {
      return;
    }

    const nodeDiffMap = diffStateService.getNodeDiffMapForPane(paneIndex);
    if (!nodeDiffMap) {
      return;
    }

    const halos: RoundedRectangleData[] = [];
    const circles: RoundedRectangleData[] = [];
    const farCircles: RoundedRectangleData[] = [];
    const labels: LabelData[] = [];
    const occupancyRects: DiffMarkerOccupancyRect[] = [];
    const surfaceColor = this.getSurfaceColor();

    let markerIdx = 0;
    for (const node of curModelGraph.nodes) {
      if (!this.webglRenderer.isNodeRendered(node.id)) {
        continue;
      }

      const x = this.webglRenderer.getNodeX(node);
      const y = this.webglRenderer.getNodeY(node);
      const width = this.webglRenderer.getNodeWidth(node);
      const subgraphMarkerW =
        this.webglRenderer.webglRendererSubgraphSelectionService?.getMarkerWidthForNode?.(
          node.id,
        ) ?? 0;

      if (isOpNode(node)) {
        const diffInfo = nodeDiffMap.get(node.id);
        if (!diffInfo || diffInfo.state === 'unchanged') {
          continue;
        }
        const state = diffInfo.state;
        const isActive = activeNodeIds?.has(node.id) === true;
        const size =
          state === 'modified'
            ? isActive
              ? ACTIVE_MODIFIED_DOT_SIZE
              : MODIFIED_DOT_SIZE
            : OP_MARKER_SIZE;
        const farSize =
          state === 'modified' ? FAR_MODIFIED_DOT_SIZE : FAR_OP_MARKER_SIZE;
        const hasSubgraphIcon = (node.subgraphIds?.length ?? 0) > 0;
        const opObstacles = buildOpTopRightObstacles(
          x,
          y,
          width,
          subgraphMarkerW,
          hasSubgraphIcon,
        );
        const minCx = Math.min(x + width, x + size / 2 + 1);
        const placed = resolveDiffMarkerCenter(
          x + width,
          y,
          size,
          size,
          opObstacles,
          minCx,
        );
        const cx = placed.x;
        const cy = placed.y;
        const farPlaced = resolveDiffMarkerCenter(
          x + width,
          y,
          farSize,
          farSize,
          opObstacles,
          Math.min(x + width, x + farSize / 2 + 1),
        );

        const tooltip = this.formatOpTooltip(
          state,
          diffInfo.label,
          diffInfo.fieldChanges.length,
        );
        const frontId = `diff_front::${node.id}`;
        const bound = {x: cx, y: cy, width: size, height: size};
        this.markersById.set(frontId, {
          id: frontId,
          nodeId: node.id,
          isGroupNode: false,
          state,
          active: isActive,
          bound,
          tooltip,
        });

        const colors = isActive
          ? this.getActiveMarkerColors(state, surfaceColor, syncData)
          : this.getMarkerColors(state, syncData);
        halos.push({
          id: `diff_halo::${node.id}`,
          index: halos.length,
          nodeId: node.id,
          bound: {
            x: cx,
            y: cy,
            width: size + MARKER_HALO_PADDING * 2,
            height: size + MARKER_HALO_PADDING * 2,
          },
          yOffset: Y_HALO_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          borderColor: surfaceColor,
          bgColor: surfaceColor,
          borderWidth: 0,
          opacity: 1,
        });
        circles.push({
          id: frontId,
          index: circles.length,
          nodeId: node.id,
          bound,
          yOffset: Y_FRONT_CIRCLE_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          borderColor:
            state === 'modified' ? colors.opDotColor : colors.borderColor,
          bgColor: state === 'modified' ? colors.opDotColor : colors.bgColor,
          borderWidth: state === 'modified' ? 0 : 1,
          opacity: 1,
        });
        farCircles.push({
          id: `diff_far::${node.id}`,
          index: farCircles.length,
          nodeId: node.id,
          bound: {
            x: farPlaced.x,
            y: farPlaced.y,
            width: farSize,
            height: farSize,
          },
          yOffset: Y_FRONT_CIRCLE_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          bgColor:
            state === 'modified' ? colors.farDotColor : colors.borderColor,
          borderColor: surfaceColor,
          borderWidth: 1.5,
          opacity: 1,
        });

        const glyph = STATE_GLYPH[state];
        if (glyph) {
          labels.push({
            id: `diff_text::${node.id}`,
            nodeId: node.id,
            label: glyph,
            height: 8,
            hAlign: 'center',
            vAlign: 'center',
            weight: FontWeight.BOLD,
            color: colors.inkColor,
            x: cx,
            y: Y_TEXT_BASE + markerIdx * Y_INDEX_STEP,
            z: cy + 0.8,
          });
        }

        const totalPad = MARKER_HALO_PADDING + OCCUPANCY_PADDING;
        occupancyRects.push({
          x: cx - size / 2 - totalPad,
          y: cy - size / 2 - totalPad,
          width: size + totalPad * 2,
          height: size + totalPad * 2,
        });
        markerIdx++;
      } else if (isGroupNode(node) && !node.expanded) {
        const rollup = diffStateService.getCollapsedGroupDiffRollup(
          paneIndex,
          node,
        );
        if (!rollup) {
          continue;
        }
        const state = rollup.dominantState;
        const isActive =
          activeNodeIds != null &&
          activeNodeIds.size > 0 &&
          (activeNodeIds.has(node.id) ||
            (node.descendantsOpNodeIds ?? []).some((id) =>
              activeNodeIds.has(id),
            ));
        const countText = formatRollupCount(rollup.changedCount);
        const glyph = STATE_GLYPH[state];
        const rollupLabel = glyph ? `${glyph} ${countText}` : countText;
        const pillWidth = computeRollupCapsuleWidth(state, countText);
        const pillHeight = ROLLUP_PILL_HEIGHT;

        const ioSvc = this.webglRenderer.webglRendererIoHighlightService;
        const hasIoPicker =
          ioSvc?.inputsByHighlightedNode?.[node.id] != null ||
          ioSvc?.outputsByHighlightedNode?.[node.id] != null;
        const groupObstacles = buildCollapsedGroupObstacles(
          x,
          y,
          width,
          subgraphMarkerW,
          hasIoPicker,
        );
        const minGroupCx = Math.min(x + width + 2, x + pillWidth / 2 + 1);
        const placedGroup = resolveDiffMarkerCenter(
          x + width + 2,
          y + ROLLUP_TOP_Y_OFFSET,
          pillWidth,
          pillHeight,
          groupObstacles,
          minGroupCx,
        );
        const cx = placedGroup.x;
        const cy = placedGroup.y;

        const tooltip = this.formatGroupTooltip(rollup);
        const frontId = `diff_front::${node.id}`;
        const frontBound = {
          x: cx,
          y: cy,
          width: pillWidth,
          height: pillHeight,
        };
        const markerInfo: RenderedDiffMarkerInfo = {
          id: frontId,
          nodeId: node.id,
          isGroupNode: true,
          state,
          active: isActive,
          bound: frontBound,
          tooltip,
        };
        this.markersById.set(frontId, markerInfo);

        const colors = isActive
          ? this.getActiveMarkerColors(state, surfaceColor, syncData)
          : this.getMarkerColors(state, syncData);
        halos.push({
          id: `diff_halo::${node.id}`,
          index: halos.length,
          nodeId: node.id,
          bound: {
            x: cx,
            y: cy,
            width: pillWidth + MARKER_HALO_PADDING * 2,
            height: pillHeight + MARKER_HALO_PADDING * 2,
          },
          yOffset: Y_HALO_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          borderColor: surfaceColor,
          bgColor: surfaceColor,
          borderWidth: 0,
          opacity: 1,
        });
        circles.push({
          id: frontId,
          index: circles.length,
          nodeId: node.id,
          bound: frontBound,
          yOffset: Y_FRONT_CIRCLE_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          borderColor: colors.borderColor,
          bgColor: colors.bgColor,
          borderWidth: 1,
          opacity: 1,
        });

        let textX = cx;
        if (state === 'modified') {
          const dotId = `diff_dot::${node.id}`;
          this.markersById.set(dotId, markerInfo);
          const dotX = cx - pillWidth / 2 + 5 + ROLLUP_MODIFIED_DOT_SIZE / 2;
          circles.push({
            id: dotId,
            index: circles.length,
            nodeId: node.id,
            bound: {
              x: dotX,
              y: cy,
              width: ROLLUP_MODIFIED_DOT_SIZE,
              height: ROLLUP_MODIFIED_DOT_SIZE,
            },
            yOffset: Y_ROLLUP_DOT_BASE + markerIdx * Y_INDEX_STEP,
            isRounded: true,
            borderColor: colors.rollupDotColor,
            bgColor: colors.rollupDotColor,
            borderWidth: 0,
            opacity: 1,
          });
          textX = cx + (ROLLUP_MODIFIED_DOT_SIZE + ROLLUP_MODIFIED_DOT_GAP) / 2;
        }

        const farWidth =
          state === 'modified'
            ? FAR_ROLLUP_MODIFIED_WIDTH
            : FAR_ROLLUP_PILL_WIDTH;
        const farHeight =
          state === 'modified'
            ? FAR_ROLLUP_MODIFIED_HEIGHT
            : FAR_ROLLUP_PILL_HEIGHT;
        const farPlacedGroup = resolveDiffMarkerCenter(
          x + width + 2,
          y + ROLLUP_TOP_Y_OFFSET,
          farWidth,
          farHeight,
          groupObstacles,
          Math.min(x + width + 2, x + farWidth / 2 + 1),
        );
        farCircles.push({
          id: `diff_far::${node.id}`,
          index: farCircles.length,
          nodeId: node.id,
          bound: {
            x: farPlacedGroup.x,
            y: farPlacedGroup.y,
            width: farWidth,
            height: farHeight,
          },
          yOffset: Y_FRONT_CIRCLE_BASE + markerIdx * Y_INDEX_STEP,
          isRounded: true,
          bgColor:
            state === 'modified' ? colors.farDotColor : colors.borderColor,
          borderColor: surfaceColor,
          borderWidth: 1.5,
          opacity: 1,
        });

        labels.push({
          id: `diff_text::${node.id}`,
          nodeId: node.id,
          label: rollupLabel,
          height: 7.5,
          hAlign: 'center',
          vAlign: 'center',
          weight: FontWeight.BOLD,
          color: colors.inkColor,
          x: textX,
          y: Y_TEXT_BASE + markerIdx * Y_INDEX_STEP,
          z: cy + 0.8,
        });

        const totalPad = MARKER_HALO_PADDING + OCCUPANCY_PADDING;
        occupancyRects.push({
          x: cx - pillWidth / 2 - totalPad,
          y: cy - pillHeight / 2 - totalPad,
          width: pillWidth + totalPad * 2,
          height: pillHeight + totalPad * 2,
        });
        markerIdx++;
      }
    }

    this.occupancyRects = occupancyRects;

    if (circles.length === 0) {
      return;
    }

    this.markerHalos.generateMesh(halos, false, false, false, true);
    if (this.markerHalos.mesh) {
      this.markerHalos.mesh.visible = this.textsVisible;
    }
    this.webglRendererThreejsService.addToScene(this.markerHalos.mesh);

    this.markerCircles.generateMesh(circles, true, false, false, true);
    if (this.markerCircles.mesh) {
      this.markerCircles.mesh.visible = this.textsVisible;
    }
    this.webglRendererThreejsService.addToScene(this.markerCircles.mesh);
    this.webglRendererThreejsService.addToScene(
      this.markerCircles.meshForRayCasting,
    );

    this.markerCirclesFar.generateMesh(farCircles, false, false, false, true);
    if (this.markerCirclesFar.mesh) {
      this.markerCirclesFar.mesh.visible = !this.textsVisible;
    }
    this.webglRendererThreejsService.addToScene(this.markerCirclesFar.mesh);

    if (labels.length > 0) {
      this.markerTexts.generateMesh(labels, false, false, true);
      if (this.markerTexts.mesh) {
        this.markerTexts.mesh.visible = this.textsVisible;
      }
      this.webglRendererThreejsService.addToScene(this.markerTexts.mesh);
    }

    // A running renderGraph() animation already forwards progress through
    // updateAnimationProgress(); only drive a separate loop otherwise.
    if (!this.webglRenderer.isGraphAnimationRunning?.()) {
      this.webglRenderer.animateIntoPositions((t) => {
        this.updateAnimationProgress(t);
      });
    }
  }

  /** Switches between detailed near markers and accent far-zoom LOD shapes. */
  setTextsVisible(visible: boolean): void {
    this.textsVisible = visible;
    if (!visible) {
      // Near markers are hidden, so they can no longer be hovered.
      this.hoveredMarkerId = '';
    }
    if (this.markerHalos.mesh) {
      this.markerHalos.mesh.visible = visible;
    }
    if (this.markerCircles.mesh) {
      this.markerCircles.mesh.visible = visible;
    }
    if (this.markerTexts.mesh) {
      this.markerTexts.mesh.visible = visible;
    }
    if (this.markerCirclesFar.mesh) {
      this.markerCirclesFar.mesh.visible = !visible;
    }
  }

  updateAnimationProgress(progress: number): void {
    this.markerHalos.updateAnimationProgress(progress);
    this.markerCircles.updateAnimationProgress(progress);
    this.markerCirclesFar.updateAnimationProgress(progress);
    this.markerTexts.updateAnimationProgress(progress);
  }

  /** Resets hovered marker id when pointer leaves the renderer canvas. */
  clearHover(): void {
    this.hoveredMarkerId = '';
  }

  /** Raycasts against diff marker shapes and notifies when hovered marker changes. */
  raycast(
    raycaster: three.Raycaster,
    onHoverChanged: (marker: RenderedDiffMarkerInfo | undefined) => void,
  ): void {
    // Skip hit-testing the hidden near-zoom shapes while the far LOD is shown.
    if (!this.textsVisible || !this.markerCircles.meshForRayCasting) {
      if (this.hoveredMarkerId !== '') {
        this.hoveredMarkerId = '';
        onHoverChanged(undefined);
      }
      return;
    }
    this.markerCircles.raycast(
      raycaster,
      (hoveredRectangleId) => {
        const marker =
          hoveredRectangleId === ''
            ? undefined
            : this.markersById.get(hoveredRectangleId);
        const nextId = marker?.id ?? '';
        if (nextId !== this.hoveredMarkerId) {
          this.hoveredMarkerId = nextId;
          onHoverChanged(marker);
        }
      },
      false,
    );
  }

  /** Returns padded scene-space marker rects for edge-tensor collision avoidance. */
  getOccupancyRects(): readonly DiffMarkerOccupancyRect[] {
    return this.occupancyRects;
  }

  hasActiveMarkers(): boolean {
    return this.markersById.size > 0;
  }

  clear(): void {
    this.markersById.clear();
    this.occupancyRects = [];
    this.hoveredMarkerId = '';

    for (const mesh of [
      this.markerHalos.mesh,
      this.markerCircles.mesh,
      this.markerCircles.meshForRayCasting,
      this.markerCirclesFar.mesh,
      this.markerTexts.mesh,
    ]) {
      if (!mesh) {
        continue;
      }
      if (mesh.geometry) {
        mesh.geometry.dispose();
      }
      this.webglRendererThreejsService.removeFromScene(mesh);
    }
    this.markerCircles.meshForRayCasting?.dispose?.();
    this.markerHalos.mesh = undefined;
    this.markerCircles.mesh = undefined;
    this.markerCircles.meshForRayCasting = undefined;
    this.markerCirclesFar.mesh = undefined;
    this.markerTexts.mesh = undefined;
  }

  private getSurfaceColor(): three.Color {
    const theme = this.webglRenderer.visualizerThemeService;
    const isDark = this.webglRenderer.appService.theme() === 'dark';
    const surfaceHex =
      theme.getOptionalColor(ColorVariable.SURFACE_COLOR) ??
      (isDark ? '#131314' : '#ffffff');
    return new THREE.Color(surfaceHex);
  }

  private getMarkerColors(
    state: Exclude<DiffStateKind, 'unchanged'>,
    syncData?: SyncNavigationData,
  ): {
    bgColor: three.Color;
    borderColor: three.Color;
    inkColor: three.Color;
    opDotColor: three.Color;
    rollupDotColor: three.Color;
    farDotColor: three.Color;
  } {
    const theme = this.webglRenderer.visualizerThemeService;
    switch (state) {
      case 'added': {
        const borderColor = new THREE.Color(
          syncData?.newNodesBorderColor ??
            theme.getColor(ColorVariable.DIFF_ADDED_COLOR),
        );
        return {
          bgColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_ADDED_BG_COLOR),
          ),
          borderColor,
          inkColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_ADDED_INK_COLOR),
          ),
          opDotColor: borderColor,
          rollupDotColor: borderColor,
          farDotColor: borderColor,
        };
      }
      case 'deleted': {
        const borderColor = new THREE.Color(
          syncData?.deletedNodesBorderColor ??
            theme.getColor(ColorVariable.DIFF_DELETED_COLOR),
        );
        return {
          bgColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_DELETED_BG_COLOR),
          ),
          borderColor,
          inkColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_DELETED_INK_COLOR),
          ),
          opDotColor: borderColor,
          rollupDotColor: borderColor,
          farDotColor: borderColor,
        };
      }
      case 'transformed': {
        const borderColor = new THREE.Color(
          theme.getColor(ColorVariable.DIFF_TRANSFORMED_COLOR),
        );
        return {
          bgColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_TRANSFORMED_BG_COLOR),
          ),
          borderColor,
          inkColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_TRANSFORMED_INK_COLOR),
          ),
          opDotColor: borderColor,
          rollupDotColor: borderColor,
          farDotColor: borderColor,
        };
      }
      case 'modified': {
        const dotColor = new THREE.Color(
          theme.getColor(ColorVariable.DIFF_MODIFIED_COLOR),
        );
        return {
          bgColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_MODIFIED_BG_COLOR),
          ),
          borderColor: dotColor,
          inkColor: new THREE.Color(
            theme.getColor(ColorVariable.DIFF_MODIFIED_INK_COLOR),
          ),
          opDotColor: dotColor,
          rollupDotColor: dotColor,
          farDotColor: dotColor,
        };
      }
      default: {
        const exhaustive: never = state;
        throw new Error(`Unexpected diff state: ${String(exhaustive)}`);
      }
    }
  }

  /**
   * High-contrast (>= 4.5:1) filled active marker palette for nodes and
   * collapsed-layer rollups participating in an active 1:N / N:1 sync group.
   */
  private getActiveMarkerColors(
    state: Exclude<DiffStateKind, 'unchanged'>,
    surfaceColor: three.Color,
    syncData?: SyncNavigationData,
  ): {
    bgColor: three.Color;
    borderColor: three.Color;
    inkColor: three.Color;
    opDotColor: three.Color;
    rollupDotColor: three.Color;
    farDotColor: three.Color;
  } {
    const theme = this.webglRenderer.visualizerThemeService;
    const isDark = this.webglRenderer.appService.theme() === 'dark';
    const onPrimary = new THREE.Color(
      theme.getColor(ColorVariable.ON_PRIMARY_COLOR),
    );
    switch (state) {
      case 'transformed': {
        const fill = new THREE.Color(
          theme.getColor(ColorVariable.DIFF_TRANSFORMED_COLOR),
        );
        return {
          bgColor: fill,
          borderColor: fill,
          inkColor: onPrimary,
          opDotColor: fill,
          rollupDotColor: fill,
          farDotColor: fill,
        };
      }
      case 'added': {
        const fill = new THREE.Color(
          syncData?.newNodesBorderColor ??
            theme.getColor(
              isDark
                ? ColorVariable.DIFF_ADDED_COLOR
                : ColorVariable.DIFF_ADDED_INK_COLOR,
            ),
        );
        return {
          bgColor: fill,
          borderColor: fill,
          inkColor: isDark ? surfaceColor : onPrimary,
          opDotColor: fill,
          rollupDotColor: fill,
          farDotColor: fill,
        };
      }
      case 'deleted': {
        const fill = new THREE.Color(
          syncData?.deletedNodesBorderColor ??
            theme.getColor(ColorVariable.DIFF_DELETED_COLOR),
        );
        return {
          bgColor: fill,
          borderColor: fill,
          inkColor: isDark ? surfaceColor : onPrimary,
          opDotColor: fill,
          rollupDotColor: fill,
          farDotColor: fill,
        };
      }
      case 'modified': {
        const fill = new THREE.Color(
          theme.getColor(
            isDark
              ? ColorVariable.DIFF_MODIFIED_COLOR
              : ColorVariable.DIFF_MODIFIED_INK_COLOR,
          ),
        );
        const rollupDot = new THREE.Color(
          theme.getColor(ColorVariable.DIFF_MODIFIED_BG_COLOR),
        );
        return {
          bgColor: fill,
          borderColor: fill,
          inkColor: isDark ? surfaceColor : onPrimary,
          opDotColor: fill,
          rollupDotColor: rollupDot,
          farDotColor: fill,
        };
      }
      default: {
        const exhaustive: never = state;
        throw new Error(`Unexpected diff state: ${String(exhaustive)}`);
      }
    }
  }

  private formatOpTooltip(
    state: Exclude<DiffStateKind, 'unchanged'>,
    label: string | undefined,
    fieldChangesCount: number,
  ): string {
    const stateLabel = STATE_LABEL[state];
    if (label && label !== '') {
      return `${stateLabel} · ${label}`;
    }
    if (fieldChangesCount > 0) {
      return `${stateLabel} (${fieldChangesCount} ${
        fieldChangesCount === 1 ? 'change' : 'changes'
      })`;
    }
    return `${stateLabel} vs baseline`;
  }

  private formatGroupTooltip(rollup: CollapsedGroupDiffRollup): string {
    const parts: string[] = [];
    if (rollup.counts.added > 0) {
      parts.push(`+${rollup.counts.added}`);
    }
    if (rollup.counts.deleted > 0) {
      parts.push(`−${rollup.counts.deleted}`);
    }
    if (rollup.counts.modified > 0) {
      parts.push(`~${rollup.counts.modified}`);
    }
    if (rollup.counts.transformed > 0) {
      parts.push(`⇄${rollup.counts.transformed}`);
    }
    return `${rollup.changedCount}/${rollup.totalDescendants} ops changed (${parts.join(
      ' ',
    )})`;
  }
}

function formatRollupCount(count: number): string {
  return count >= 1000 ? '999+' : `${count}`;
}

function computeRollupCapsuleWidth(
  state: Exclude<DiffStateKind, 'unchanged'>,
  countText: string,
): number {
  if (state === 'modified') {
    const raw =
      10 +
      ROLLUP_MODIFIED_DOT_SIZE +
      ROLLUP_MODIFIED_DOT_GAP +
      countText.length * 4.5;
    return Math.max(ROLLUP_MODIFIED_MIN_WIDTH, Math.ceil(raw));
  }
  const labelLen = 2 + countText.length; // e.g. "T 5" -> 3 chars
  return Math.max(ROLLUP_MIN_WIDTH, Math.ceil(11 + labelLen * 4.5));
}

/** Builds exact scene-space obstacles near an op node's top-right corner. */
export function buildOpTopRightObstacles(
  x: number,
  y: number,
  width: number,
  subgraphSelectionWidth: number,
  hasSubgraphJumpIcon: boolean,
): DiffMarkerObstacle[] {
  const obstacles: DiffMarkerObstacle[] = [];
  if (hasSubgraphJumpIcon) {
    obstacles.push({
      x: x + width + SUBGRAPH_ICON_GAP_X,
      y,
      width: SUBGRAPH_ICON_SIZE,
      height: SUBGRAPH_ICON_SIZE,
      cornerRadius: SUBGRAPH_ICON_CORNER_RADIUS,
      clearance: SUBGRAPH_ICON_CLEARANCE,
      anchor: 'right',
    });
  }
  if (subgraphSelectionWidth > 0) {
    obstacles.push({
      x: x + width - subgraphSelectionWidth / 2,
      y: y - SUBGRAPH_SELECTION_HEIGHT / 2,
      width: subgraphSelectionWidth,
      height: SUBGRAPH_SELECTION_HEIGHT,
      cornerRadius: SUBGRAPH_SELECTION_HEIGHT / 2,
      clearance: SUBGRAPH_SELECTION_OP_CLEARANCE,
      anchor: 'right',
    });
  }
  return obstacles;
}

/** Builds exact scene-space obstacles around a collapsed group node's header. */
export function buildCollapsedGroupObstacles(
  x: number,
  y: number,
  width: number,
  subgraphSelectionWidth: number,
  hasIoPicker: boolean,
  overflowIconCenterX = x + width - 12,
): DiffMarkerObstacle[] {
  const obstacles: DiffMarkerObstacle[] = [];
  if (subgraphSelectionWidth > 0) {
    obstacles.push({
      x: x + width - subgraphSelectionWidth / 2,
      y: y - SUBGRAPH_SELECTION_HEIGHT / 2,
      width: subgraphSelectionWidth,
      height: SUBGRAPH_SELECTION_HEIGHT,
      cornerRadius: SUBGRAPH_SELECTION_HEIGHT / 2,
      clearance: SUBGRAPH_SELECTION_GROUP_CLEARANCE,
      anchor: 'right',
    });
  }
  obstacles.push({
    x: overflowIconCenterX - GROUP_OVERFLOW_GLYPH_HALF_W,
    y: y + GROUP_OVERFLOW_GLYPH_TOP_OFFSET,
    width: GROUP_OVERFLOW_GLYPH_HALF_W * 2,
    height: GROUP_OVERFLOW_GLYPH_HEIGHT,
    cornerRadius: 2,
    clearance: GROUP_OVERFLOW_GLYPH_CLEARANCE,
    anchor: 'left',
  });
  if (hasIoPicker) {
    obstacles.push({
      x,
      y: y - (IO_PICKER_OBSTACLE_HEIGHT * 3) / 4,
      width: IO_PICKER_OBSTACLE_WIDTH,
      height: IO_PICKER_OBSTACLE_HEIGHT,
      cornerRadius: IO_PICKER_OBSTACLE_HEIGHT / 2,
      clearance: TOP_LEFT_CHIP_CLEARANCE,
      anchor: 'left',
    });
  }
  return obstacles;
}

/**
 * Resolves the top-right marker center `(cx, cy)` using exact 2D capsule-to-
 * rounded-rectangle distance so markers hug the natural top-right corner while
 * maintaining crisp non-overlapping clearance from every native obstacle.
 */
export function resolveDiffMarkerCenter(
  naturalCx: number,
  naturalCy: number,
  markerWidth: number,
  markerHeight: number,
  obstacles: readonly DiffMarkerObstacle[],
  minCx: number,
): {x: number; y: number} {
  if (obstacles.length === 0) {
    return {x: naturalCx, y: naturalCy};
  }
  const mr = markerHeight / 2;
  const halfSpine = Math.max(0, (markerWidth - markerHeight) / 2);
  let cx = naturalCx;
  let cy = naturalCy;

  // Pass 1: shift left by the exact minimum needed to clear right-side chrome.
  for (const obs of obstacles) {
    if (obs.anchor !== 'right') {
      continue;
    }
    const or = Math.min(obs.cornerRadius, obs.width / 2, obs.height / 2);
    const coreMinX = obs.x + or;
    const coreMinY = obs.y + or;
    const coreMaxY = obs.y + obs.height - or;
    const dy =
      cy < coreMinY ? coreMinY - cy : cy > coreMaxY ? cy - coreMaxY : 0;
    const reqDist = mr + or + obs.clearance;
    if (dy >= reqDist) {
      continue;
    }
    const dx = Math.sqrt(reqDist * reqDist - dy * dy);
    const maxAllowedCx = Math.floor((coreMinX - dx - halfSpine) * 2) / 2;
    if (cx > maxAllowedCx) {
      cx = maxAllowedCx;
    }
  }
  if (cx < minCx) {
    cx = minCx;
  }

  // Pass 2: lift vertically only if the resolved horizontal span intersects a
  // header-interior (`more_vert`) or top-left (`io-picker`) obstacle.
  for (const obs of obstacles) {
    if (obs.anchor !== 'left') {
      continue;
    }
    const or = Math.min(obs.cornerRadius, obs.width / 2, obs.height / 2);
    const coreMinX = obs.x + or;
    const coreMaxX = obs.x + obs.width - or;
    const coreMinY = obs.y + or;
    const coreMaxY = obs.y + obs.height - or;
    const spineMinX = cx - halfSpine;
    const spineMaxX = cx + halfSpine;
    const dx =
      spineMaxX < coreMinX
        ? coreMinX - spineMaxX
        : spineMinX > coreMaxX
          ? spineMinX - coreMaxX
          : 0;
    const reqDist = mr + or + obs.clearance;
    if (dx >= reqDist) {
      continue;
    }
    const dy = Math.sqrt(reqDist * reqDist - dx * dx);
    if (cy > coreMinY - dy && cy < coreMaxY + dy) {
      cy = Math.floor((coreMinY - dy) * 2) / 2;
    }
  }

  return {x: cx, y: cy};
}
