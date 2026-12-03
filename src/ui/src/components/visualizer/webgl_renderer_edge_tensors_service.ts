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
import * as three from 'three';

import {AppService} from './app_service';
import {ModelEdge, OpNode} from './common/model_graph';
import {SyncNavigationMode} from './common/sync_navigation';
import {
  TensorDecoration,
  TensorEventDetail,
  TensorEventSource,
} from './common/tensor_decoration';
import {EdgeTensorRef, TensorRef, toTensorKey} from './common/tensor_ref';
import {
  FontWeight,
  LayoutDirection,
  Point,
  ShowOnEdgeItemType,
} from './common/types';
import {
  getLayoutDirection,
  getTerminalOutputIds,
  isOpNode,
  resolveOutputTensorMetadata,
} from './common/utils';
import {
  AggregatedBadgeStyle,
  BADGE_PLACEMENT_FRACTIONS,
  SpatialOccupancyGrid,
  TERMINAL_STUB_LENGTH,
  TensorBadgeMember,
  aggregateTensorDecorations,
  computeTerminalStubGeometry,
  placeEdgeBadge,
} from './edge_tensor_layout';
import {SyncNavigationService} from './sync_navigation_service';
import {TensorDecorationService} from './tensor_decoration_service';
import {TensorPickerRow} from './tensor_picker';
import {ThreejsService} from './threejs_service';
import {
  ColorVariable,
  VisualizerThemeService,
} from './visualizer_theme_service';
import {WebglEdges} from './webgl_edges';
import type {WebglRenderer} from './webgl_renderer';
import type {WebglRendererThreejsService} from './webgl_renderer_threejs_service';
import {
  RoundedRectangleData,
  WebglRoundedRectangles,
} from './webgl_rounded_rectangles';
import {LabelData, WebglTexts} from './webgl_texts';

const THREE = three;

const EMPTY_SYNCED_HIGHLIGHTS: ReadonlyMap<string, TensorRef> = new Map();
const BADGE_Y_OFFSET = 93.5;
const BADGE_GLYPH_Y_OFFSET = 93.6;
const BADGE_TEXT_Y_OFFSET = 93.7;
const SELECTED_BADGE_Y_OFFSET = 94.0;
const SELECTED_BADGE_GLYPH_Y_OFFSET = 94.1;
const SELECTED_BADGE_TEXT_Y_OFFSET = 94.2;
const TERMINAL_STUB_Y_OFFSET = 93.2;
const TERMINAL_PORT_Y_OFFSET = 93.45;
const HIGHLIGHTED_EDGE_Y_OFFSET = 93.3;

const BADGE_HEIGHT = 14;
const TERMINAL_PORT_DOT_SIZE = 4.2;
const BADGE_FONT_SIZE = 7;
const BADGE_GLYPH_SIZE = 5.2;
const BADGE_GLYPH_GAP = 3.2;
const BADGE_MIN_WIDTH = 22;
const BADGE_MAX_WIDTH = 96;
const BADGE_HORIZONTAL_PADDING = 5;
const MAX_SINGLE_BADGE_CHARS = 18;
const PLACEMENT_CHIP_BUDGET = 16;

/** Rendered badge entry stored for hover/click hit-testing and picker rows. */
export interface RenderedTensorBadgeEntry {
  readonly id: string;
  readonly source: TensorEventSource;
  readonly center: Point;
  readonly width: number;
  readonly height: number;
  readonly tooltip: string;
  readonly heading?: string;
  readonly members: readonly TensorBadgeMember[];
  readonly style: AggregatedBadgeStyle;
}

/** Result of clicking the currently hovered edge/terminal tensor badge. */
export type BadgeClickResult =
  | {readonly kind: 'single'; readonly detail: TensorEventDetail}
  | {
      readonly kind: 'bundle';
      readonly entry: RenderedTensorBadgeEntry;
      readonly rows: readonly TensorPickerRow[];
      readonly screenPos: Point;
      readonly badgeLeftScreenX: number;
      readonly badgeRightScreenX: number;
    }
  | {readonly kind: 'disabled'};

/**
 * Renders instanced WebGL edge tensor badges, multi-tensor bundle badges,
 * outflow-side dashed terminal stubs, and highlighted/dashed tensor edges.
 *
 * Uses `WebglRoundedRectangles` + `WebglTexts` + `WebglEdges` (zero continuous
 * animation loops, one-shot placement per layout/expand, LOD-hidden when
 * far-zoom progress > 0, suppressed on IO-highlighted `ioPicker` edges).
 */
@Injectable()
export class WebglRendererEdgeTensorsService {
  private readonly appService = inject(AppService);
  private readonly syncNavigationService = inject(SyncNavigationService, {
    optional: true,
  });
  private readonly tensorDecorationService = inject(TensorDecorationService);
  private readonly threejsService = inject(ThreejsService);
  private readonly visualizerThemeService = inject(VisualizerThemeService);

  readonly badgeBgs = new WebglRoundedRectangles(
    4,
    this.visualizerThemeService,
  );
  private readonly badgeGlyphs = new WebglRoundedRectangles(
    1.1,
    this.visualizerThemeService,
  );
  private readonly badgeTexts = new WebglTexts(this.threejsService);
  readonly terminalStubs = new WebglEdges(1.15, 0);
  readonly terminalPortDots = new WebglRoundedRectangles(
    99,
    this.visualizerThemeService,
  );
  private readonly highlightedEdges = new WebglEdges(2.0, 1.0);

  private webglRenderer!: WebglRenderer;
  private webglRendererThreejsService!: WebglRendererThreejsService;

  private readonly badgesById = new Map<string, RenderedTensorBadgeEntry>();
  private readonly cachedPlacementsByBadgeId = new Map<
    string,
    {center: Point; width: number}
  >();
  private placementLayoutGraphId = '';
  private lastDiffActiveForPlacement = false;
  private hoveredBadgeId = '';
  private lastEmittedHoveredTensorKey: string | null = null;
  private visible = true;

  init(webglRenderer: WebglRenderer): void {
    this.webglRenderer = webglRenderer;
    this.webglRendererThreejsService =
      webglRenderer.webglRendererThreejsService;
  }

  /** Invalidates cached badge centers (called on layout/expand/collapse/mode toggle). */
  invalidatePlacementCache(): void {
    this.cachedPlacementsByBadgeId.clear();
    this.placementLayoutGraphId = '';
  }

  /** Returns the placed center of `badgeId`, if rendered. */
  getBadgeCenter(badgeId: string): Point | undefined {
    return this.badgesById.get(badgeId)?.center;
  }

  get isActiveMode(): boolean {
    return (
      !this.webglRenderer.inPopup &&
      this.webglRenderer.curShowOnEdgeItem?.type ===
        ShowOnEdgeItemType.TENSOR_BADGES
    );
  }

  get currentHoveredBadgeId(): string {
    return this.hoveredBadgeId;
  }

  get currentHoveredBadge(): RenderedTensorBadgeEntry | undefined {
    return this.hoveredBadgeId !== ''
      ? this.badgesById.get(this.hoveredBadgeId)
      : undefined;
  }

  /**
   * Rebuilds and adds all edge tensor badge, stub, and highlight meshes.
   *
   * When `restyleOnly` is true (decoration or selection-only updates), cached
   * badge centers from the last layout/expand are reused without rebuilding
   * the spatial occupancy grid so badges grow symmetrically without jumping.
   */
  renderEdgeTensors(
    suppressedEdgeIds?: ReadonlySet<string>,
    restyleOnly = false,
  ): void {
    this.clearMeshes();
    this.badgesById.clear();

    if (!this.isActiveMode || !this.webglRenderer.curModelGraph) {
      this.hoveredBadgeId = '';
      this.emitDedupedHover(null);
      return;
    }

    const modelGraph = this.webglRenderer.curModelGraph;
    const paneIndex = this.appService.getPaneIndexById(
      this.webglRenderer.paneId,
    );
    const mappedTensorRefs =
      this.syncNavigationService?.getMappedTensorRefsForPane(
        paneIndex,
        modelGraph.id,
      ) ?? null;
    const decorationsByKey = this.getEffectiveDecorations(
      paneIndex,
      modelGraph.id,
      mappedTensorRefs,
    );
    const selectedTensor = this.tensorDecorationService.getSelectedTensor(
      this.webglRenderer.paneId,
    );
    const selectedTensorKey = selectedTensor
      ? toTensorKey(selectedTensor)
      : null;

    const suppressed = new Set<string>(suppressedEdgeIds ?? []);
    for (const edge of this.webglRenderer.webglRendererIoHighlightService
      .inputsRenderedEdges) {
      suppressed.add(edge.id);
    }
    for (const edge of this.webglRenderer.webglRendererIoHighlightService
      .outputsRenderedEdges) {
      suppressed.add(edge.id);
    }

    const diffMarkersActive =
      this.webglRenderer.webglRendererDiffMarkersService?.hasActiveMarkers() ??
      false;
    const needPlacement =
      !restyleOnly ||
      this.placementLayoutGraphId !== modelGraph.id ||
      this.cachedPlacementsByBadgeId.size === 0 ||
      diffMarkersActive !== this.lastDiffActiveForPlacement;
    let grid: SpatialOccupancyGrid | null = null;
    if (needPlacement) {
      this.cachedPlacementsByBadgeId.clear();
      this.placementLayoutGraphId = modelGraph.id;
      this.lastDiffActiveForPlacement = diffMarkersActive;
    }

    const badgeBgRects: RoundedRectangleData[] = [];
    const badgeGlyphRects: RoundedRectangleData[] = [];
    const terminalPortRects: RoundedRectangleData[] = [];
    const badgeLabels: LabelData[] = [];
    const stubEdges: Array<{
      edge: ModelEdge;
      index: number;
      dashed?: boolean;
      color?: three.Color;
      yOffset?: number;
    }> = [];
    const highlightedEdgeItems: Array<{
      edge: ModelEdge;
      index: number;
      dashed?: boolean;
      color?: three.Color;
      yOffset?: number;
    }> = [];
    const dashedEdgeIds: string[] = [];

    const defaultBgColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.SURFACE_CONTAINER_LOW_COLOR,
      ),
    );
    const defaultBorderColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.OUTLINE_VARIANT_COLOR),
    );
    const hairlineBorderColor = new THREE.Color(
      this.visualizerThemeService.getColor(
        ColorVariable.OUTLINE_HAIRLINE_COLOR,
      ),
    );
    const defaultTextColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.ON_SURFACE_COLOR),
    );
    const hollowGlyphColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.OUTLINE_COLOR),
    );
    const accentColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.PRIMARY_COLOR),
    );
    const surfaceColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.SURFACE_COLOR),
    );
    const edgeDefaultColor = new THREE.Color(
      this.visualizerThemeService.getColor(ColorVariable.EDGE_COLOR),
    );
    const defaultUnmappedGlyph: 'none' | 'hollow' =
      mappedTensorRefs != null && mappedTensorRefs.size > 0 ? 'hollow' : 'none';

    // Index outgoing rendered edge curves per source node so terminal stubs on
    // mixed fan-out ops avoid overlapping sibling outgoing edges.
    const outgoingWorldCurvesByNode = new Map<string, Point[][]>();
    for (const {edge} of this.webglRenderer.edgesToRender) {
      if (!edge.curvePoints || edge.curvePoints.length < 2) {
        continue;
      }
      const fromNode = modelGraph.nodesById[edge.fromNodeId];
      if (!fromNode) {
        continue;
      }
      const gx = fromNode.globalX || 0;
      const gy = fromNode.globalY || 0;
      const worldCurve = edge.curvePoints.map((pt) => ({
        x: pt.x + gx,
        y: pt.y + gy,
      }));
      let list = outgoingWorldCurvesByNode.get(edge.fromNodeId);
      if (!list) {
        list = [];
        outgoingWorldCurvesByNode.set(edge.fromNodeId, list);
      }
      list.push(worldCurve);
    }

    // Pre-compute terminal stub badge plans so their AABBs (+4px margin) can be
    // seeded into SpatialOccupancyGrid BEFORE laid-out edge badges are placed.
    const terminalStubPlans: Array<{
      node: OpNode;
      badgeId: string;
      heading: string;
      members: TensorBadgeMember[];
      style: AggregatedBadgeStyle;
      stubGeom: ReturnType<typeof computeTerminalStubGeometry>;
      displayText: string;
      badgeWidth: number;
    }> = [];
    for (const {node} of this.webglRenderer.nodesToRender) {
      if (
        !isOpNode(node) ||
        node.config?.pinToGroupTop ||
        node.config?.pinToGroupBottom
      ) {
        continue;
      }
      const terminalOutputIds = getTerminalOutputIds(node, modelGraph);
      if (terminalOutputIds.length === 0) {
        continue;
      }
      const members: TensorBadgeMember[] = terminalOutputIds.map((outputId) => {
        const meta = resolveOutputTensorMetadata(node, outputId);
        return {
          ref: {graphId: modelGraph.id, nodeId: node.id, outputId},
          displayLabel: meta.displayLabel,
          name: meta.name,
          shapeText: meta.shapeText,
        };
      });
      const style = aggregateTensorDecorations(
        members,
        decorationsByKey,
        selectedTensorKey,
        defaultUnmappedGlyph,
      );
      const nodeRect = {
        x: this.webglRenderer.getNodeX(node),
        y: this.webglRenderer.getNodeY(node),
        width: this.webglRenderer.getNodeWidth(node),
        height: this.webglRenderer.getNodeHeight(node),
      };
      const isLeftToRight =
        getLayoutDirection(modelGraph, node.nsParentId ?? '') ===
        LayoutDirection.LEFT_RIGHT;
      const displayText = truncateBadgeText(style.badgeText, style.isBundle);
      const hasGlyph = style.isBundle || style.glyphVariant !== 'none';
      const badgeWidth = estimateBadgeWidth(displayText, hasGlyph);
      const startFlow = isLeftToRight
        ? nodeRect.x + nodeRect.width
        : nodeRect.y + nodeRect.height;
      const siblingCurves = (
        outgoingWorldCurvesByNode.get(node.id) ?? []
      ).filter((pts) => {
        const firstFlow = isLeftToRight ? pts[0].x : pts[0].y;
        return Math.abs(firstFlow - startFlow) <= 6;
      });
      const siblingNodeRects =
        siblingCurves.length > 0
          ? this.webglRenderer.nodesToRender
              .filter((entry) => entry.node.id !== node.id)
              .map((entry) => ({
                x: this.webglRenderer.getNodeX(entry.node),
                y: this.webglRenderer.getNodeY(entry.node),
                width: this.webglRenderer.getNodeWidth(entry.node),
                height: this.webglRenderer.getNodeHeight(entry.node),
              }))
          : [];
      const stubGeom = computeTerminalStubGeometry(
        nodeRect,
        isLeftToRight,
        TERMINAL_STUB_LENGTH,
        siblingCurves,
        isLeftToRight ? BADGE_HEIGHT : badgeWidth,
        siblingNodeRects,
        isLeftToRight ? badgeWidth : BADGE_HEIGHT,
      );
      terminalStubPlans.push({
        node,
        badgeId: `terminal_tensor::${node.id}`,
        heading: `${node.label || node.id} · unconsumed outputs`,
        members,
        style,
        stubGeom,
        displayText,
        badgeWidth,
      });
    }

    const createOccupancyGrid = (): SpatialOccupancyGrid => {
      const occupancy = new SpatialOccupancyGrid();
      for (const {node} of this.webglRenderer.nodesToRender) {
        occupancy.insert({
          x: this.webglRenderer.getNodeX(node),
          y: this.webglRenderer.getNodeY(node),
          width: this.webglRenderer.getNodeWidth(node),
          height: this.webglRenderer.getNodeHeight(node),
        });
      }
      for (const plan of terminalStubPlans) {
        occupancy.insert({
          x: plan.stubGeom.badgeCenter.x - plan.badgeWidth / 2 - 4,
          y: plan.stubGeom.badgeCenter.y - BADGE_HEIGHT / 2 - 4,
          width: plan.badgeWidth + 8,
          height: BADGE_HEIGHT + 8,
        });
      }
      for (const placement of this.cachedPlacementsByBadgeId.values()) {
        occupancy.insert({
          x: placement.center.x - placement.width / 2,
          y: placement.center.y - BADGE_HEIGHT / 2,
          width: placement.width,
          height: BADGE_HEIGHT,
        });
      }
      for (const rect of this.webglRenderer.webglRendererDiffMarkersService?.getOccupancyRects() ??
        []) {
        occupancy.insert(rect);
      }
      return occupancy;
    };
    if (needPlacement) {
      grid = createOccupancyGrid();
    }

    // 1. Laid-out edge badges (direct, LCA, and collapsed-group edges).
    for (const {edge, index} of this.webglRenderer.edgesToRender) {
      if (suppressed.has(edge.id)) {
        continue;
      }
      const tensorRefs = edge.tensorRefs;
      if (!tensorRefs || tensorRefs.length === 0) {
        continue;
      }
      const fromNode = modelGraph.nodesById[edge.fromNodeId];
      if (!fromNode || !edge.curvePoints || edge.curvePoints.length < 2) {
        continue;
      }

      const members = this.resolveEdgeMembers(modelGraph.id, edge, tensorRefs);
      if (members.length === 0) {
        continue;
      }

      const style = aggregateTensorDecorations(
        members,
        decorationsByKey,
        selectedTensorKey,
        defaultUnmappedGlyph,
      );

      const badgeId = `edge_tensor::${edge.id}`;
      const displayText = truncateBadgeText(style.badgeText, style.isBundle);
      const hasGlyph = style.isBundle || style.glyphVariant !== 'none';
      const badgeWidth = estimateBadgeWidth(displayText, hasGlyph);
      let center = this.cachedPlacementsByBadgeId.get(badgeId)?.center;
      if (!center) {
        const globalX = fromNode.globalX || 0;
        const globalY = fromNode.globalY || 0;
        const worldCurve: Point[] = edge.curvePoints.map((pt) => ({
          x: pt.x + globalX,
          y: pt.y + globalY,
        }));
        const placementWidth = estimateStablePlacementWidth(members);
        if (!grid) {
          grid = createOccupancyGrid();
        }
        center = placeEdgeBadge(
          worldCurve,
          placementWidth,
          BADGE_HEIGHT,
          grid,
          BADGE_PLACEMENT_FRACTIONS,
        );
        this.cachedPlacementsByBadgeId.set(badgeId, {
          center,
          width: placementWidth,
        });
      }

      const toNode = modelGraph.nodesById[edge.toNodeId];
      const heading = `${fromNode.label || fromNode.id} → ${toNode?.label || edge.toNodeId}`;

      this.badgesById.set(badgeId, {
        id: badgeId,
        source: 'badge',
        center,
        width: badgeWidth,
        height: BADGE_HEIGHT,
        tooltip: formatTensorBadgeTooltip('badge', heading, members, style),
        heading,
        members,
        style,
      });

      this.appendBadgeGeometry(
        badgeId,
        center,
        badgeWidth,
        displayText,
        style,
        defaultBgColor,
        defaultBorderColor,
        hairlineBorderColor,
        defaultTextColor,
        hollowGlyphColor,
        accentColor,
        surfaceColor,
        badgeBgRects,
        badgeGlyphRects,
        badgeLabels,
      );

      if (
        style.edgeHighlight ||
        style.selected ||
        style.edgeStyle === 'dashed'
      ) {
        const highlightColor = style.selected
          ? accentColor
          : style.edgeHighlightColor
            ? safeThreeColor(style.edgeHighlightColor, accentColor)
            : style.edgeHighlight
              ? accentColor
              : edgeDefaultColor;
        highlightedEdgeItems.push({
          edge,
          index,
          dashed: style.edgeStyle === 'dashed',
          color: highlightColor,
          yOffset: HIGHLIGHTED_EDGE_Y_OFFSET,
        });
        if (style.edgeStyle === 'dashed') {
          dashedEdgeIds.push(edge.id);
        }
      }
    }

    // 2. Unconsumed terminal outputs (port origin dot + solid stem ending
    // flush at the badge's entry border, with zero trailing line past badge).
    let stubIndex = 0;
    for (const plan of terminalStubPlans) {
      const {
        node,
        badgeId,
        heading,
        members,
        style,
        stubGeom,
        displayText,
        badgeWidth,
      } = plan;
      this.badgesById.set(badgeId, {
        id: badgeId,
        source: 'terminal',
        center: stubGeom.badgeCenter,
        width: badgeWidth,
        height: BADGE_HEIGHT,
        tooltip: formatTensorBadgeTooltip(
          'terminal',
          node.label || node.id,
          members,
          style,
        ),
        heading,
        members,
        style,
      });

      this.appendBadgeGeometry(
        badgeId,
        stubGeom.badgeCenter,
        badgeWidth,
        displayText,
        style,
        defaultBgColor,
        defaultBorderColor,
        hairlineBorderColor,
        defaultTextColor,
        hollowGlyphColor,
        accentColor,
        surfaceColor,
        badgeBgRects,
        badgeGlyphRects,
        badgeLabels,
      );

      const isMuted = style.dimmed || style.disabled;
      const rawStubColor = style.selected
        ? accentColor
        : style.edgeHighlightColor
          ? safeThreeColor(style.edgeHighlightColor, edgeDefaultColor)
          : edgeDefaultColor;
      const stubColor = isMuted
        ? lerpThreeColor(rawStubColor, surfaceColor, 0.32)
        : rawStubColor;
      terminalPortRects.push({
        index: terminalPortRects.length,
        id: `terminal_port::${node.id}`,
        bound: {
          x: stubGeom.start.x,
          y: stubGeom.start.y,
          width: TERMINAL_PORT_DOT_SIZE,
          height: TERMINAL_PORT_DOT_SIZE,
        },
        isRounded: true,
        yOffset: TERMINAL_PORT_Y_OFFSET,
        bgColor: surfaceColor,
        borderColor: stubColor,
        borderWidth: 1.1,
        opacity: 1,
      });
      const stubPoints = [
        {
          x: stubGeom.start.x - (node.globalX || 0),
          y: stubGeom.start.y - (node.globalY || 0),
        },
        {
          x: stubGeom.end.x - (node.globalX || 0),
          y: stubGeom.end.y - (node.globalY || 0),
        },
      ];
      const syntheticStubEdge: ModelEdge = {
        id: `terminal_stub::${node.id}`,
        fromNodeId: node.id,
        toNodeId: node.id,
        points: stubPoints,
        curvePoints: stubPoints,
      };
      stubEdges.push({
        edge: syntheticStubEdge,
        index: stubIndex++,
        dashed: false,
        color: stubColor,
        yOffset: TERMINAL_STUB_Y_OFFSET,
      });
    }

    if (badgeBgRects.length > 0) {
      this.badgeBgs.generateMesh(
        badgeBgRects,
        /* createRayCastingMesh= */ true,
        /* forceNoAnimation= */ true,
      );
      this.webglRendererThreejsService.addToScene(this.badgeBgs.mesh);
    }
    if (badgeGlyphRects.length > 0) {
      this.badgeGlyphs.generateMesh(
        badgeGlyphRects,
        /* createRayCastingMesh= */ false,
        /* forceNoAnimation= */ true,
      );
      this.webglRendererThreejsService.addToScene(this.badgeGlyphs.mesh);
    }
    if (badgeLabels.length > 0) {
      this.badgeTexts.generateMesh(badgeLabels, /* forceNoAnimation= */ true);
      this.webglRendererThreejsService.addToScene(this.badgeTexts.mesh);
    }
    if (terminalPortRects.length > 0) {
      this.terminalPortDots.generateMesh(
        terminalPortRects,
        /* createRayCastingMesh= */ false,
        /* forceNoAnimation= */ true,
      );
      this.webglRendererThreejsService.addToScene(this.terminalPortDots.mesh);
    }
    if (stubEdges.length > 0) {
      this.terminalStubs.generateMesh(
        edgeDefaultColor,
        stubEdges,
        modelGraph,
        /* forceNoAnimation= */ true,
      );
      this.webglRendererThreejsService.addToScene(this.terminalStubs.edgesMesh);
    }
    if (highlightedEdgeItems.length > 0) {
      this.highlightedEdges.generateMesh(
        accentColor,
        highlightedEdgeItems,
        modelGraph,
        /* forceNoAnimation= */ true,
      );
      this.webglRendererThreejsService.addToScene(
        this.highlightedEdges.edgesMesh,
      );
      this.webglRendererThreejsService.addToScene(
        this.highlightedEdges.arrowHeadsMesh,
      );
    }

    if (dashedEdgeIds.length > 0) {
      this.webglRenderer.edges?.updateDashed(dashedEdgeIds, true);
    }

    if (
      this.hoveredBadgeId !== '' &&
      !this.badgesById.has(this.hoveredBadgeId)
    ) {
      this.clearHover();
    }
    this.applyVisibility();
  }

  /** Emits a deduped user hover event for a tensor (or `null` to clear). */
  setHoveredTensor(tensor: TensorRef | null): void {
    this.emitDedupedHover(tensor ? {...tensor} : null);
  }

  /** Clears active badge hover state and emits a deduped `null` hover event. */
  clearHover(): void {
    this.hoveredBadgeId = '';
    this.emitDedupedHover(null);
  }

  /** Shows or hides all badge/stub/highlight meshes (LOD progress > 0 hides). */
  setVisible(visible: boolean): void {
    if (this.visible === visible) {
      return;
    }
    this.visible = visible;
    this.applyVisibility();
    if (!visible && this.hoveredBadgeId !== '') {
      this.hoveredBadgeId = '';
      this.emitDedupedHover(null);
    }
  }

  /**
   * 5th raycast target called from `WebglRenderer.handleMouseMove()`.
   * Skipped when badges are hidden by far-zoom LOD (`!visible`).
   *
   * Hovering a single-tensor badge emits `{paneIndex, tensor}` on enter;
   * hovering a multi-tensor bundle or leaving emits `{paneIndex, tensor: null}`
   * (deduped so repeated null transitions are never emitted).
   */
  raycast(
    raycaster: three.Raycaster,
    onHoverChanged?: (entry: RenderedTensorBadgeEntry | undefined) => void,
  ): boolean {
    if (
      !this.visible ||
      !this.isActiveMode ||
      !this.badgeBgs.meshForRayCasting
    ) {
      if (this.hoveredBadgeId !== '') {
        this.hoveredBadgeId = '';
        this.emitDedupedHover(null);
        onHoverChanged?.(undefined);
      }
      return false;
    }
    this.badgeBgs.raycast(
      raycaster,
      (recId) => {
        if (recId === this.hoveredBadgeId) {
          return;
        }
        this.hoveredBadgeId = recId;
        const entry = recId !== '' ? this.badgesById.get(recId) : undefined;
        const hoveredRef =
          entry && entry.members.length === 1
            ? {...entry.members[0].ref}
            : null;
        this.emitDedupedHover(hoveredRef);
        onHoverChanged?.(entry);
      },
      /* updateCursor= */ false,
    );
    return this.hoveredBadgeId !== '';
  }

  /**
   * Resolves a click on the currently hovered badge (badge wins over node).
   * Returns `null` if no badge is hovered or badges are hidden by LOD.
   */
  handleClickOnHoveredBadge(): BadgeClickResult | null {
    if (!this.visible || this.hoveredBadgeId === '') {
      return null;
    }
    const entry = this.badgesById.get(this.hoveredBadgeId);
    if (!entry || entry.members.length === 0) {
      return null;
    }
    if (entry.style.disabled) {
      return {kind: 'disabled'};
    }

    const paneIndex = this.appService.getPaneIndexById(
      this.webglRenderer.paneId,
    );
    if (entry.members.length === 1) {
      return {
        kind: 'single',
        detail: {
          tensor: {...entry.members[0].ref},
          paneIndex,
          source: entry.source,
          bundleSize: 1,
        },
      };
    }

    const screenPos = this.webglRendererThreejsService.convertScenePosToScreen(
      entry.center.x,
      entry.center.y,
    );
    const badgeLeftScreen =
      this.webglRendererThreejsService.convertScenePosToScreen(
        entry.center.x - entry.width / 2,
        entry.center.y,
      );
    const badgeRightScreen =
      this.webglRendererThreejsService.convertScenePosToScreen(
        entry.center.x + entry.width / 2,
        entry.center.y,
      );
    const rows = this.buildPickerRows(entry, paneIndex);
    return {
      kind: 'bundle',
      entry,
      rows,
      screenPos,
      badgeLeftScreenX: badgeLeftScreen.x,
      badgeRightScreenX: badgeRightScreen.x,
    };
  }

  updateAnimationProgress(progress: number): void {
    this.badgeBgs.updateAnimationProgress(progress);
    this.badgeGlyphs.updateAnimationProgress(progress);
    this.badgeTexts.updateAnimationProgress(progress);
    this.terminalPortDots.updateAnimationProgress(progress);
    this.terminalStubs.updateAnimationProgress(progress);
    this.highlightedEdges.updateAnimationProgress(progress);
  }

  clear(): void {
    this.clearMeshes();
    this.badgesById.clear();
    this.cachedPlacementsByBadgeId.clear();
    this.placementLayoutGraphId = '';
    this.hoveredBadgeId = '';
    this.emitDedupedHover(null);
  }

  private emitDedupedHover(
    tensor: {graphId: string; nodeId: string; outputId: string} | null,
  ): void {
    const nextKey = tensor ? toTensorKey(tensor) : null;
    if (nextKey === this.lastEmittedHoveredTensorKey) {
      return;
    }
    this.lastEmittedHoveredTensorKey = nextKey;
    const paneIndex = this.appService.getPaneIndexById(
      this.webglRenderer.paneId,
    );
    this.tensorDecorationService.emitUserTensorHovered({
      paneIndex: paneIndex >= 0 ? paneIndex : 0,
      tensor,
    });
  }

  private clearMeshes(): void {
    this.webglRenderer.edges?.restoreDashed();
    this.badgeBgs.mesh?.geometry?.dispose();
    this.badgeBgs.mesh?.removeFromParent();
    this.badgeBgs.mesh = undefined;
    this.badgeBgs.meshForRayCasting?.geometry?.dispose();
    this.badgeBgs.meshForRayCasting?.dispose?.();
    this.badgeBgs.meshForRayCasting = undefined;
    this.badgeGlyphs.mesh?.geometry?.dispose();
    this.badgeGlyphs.mesh?.removeFromParent();
    this.badgeGlyphs.mesh = undefined;
    this.badgeGlyphs.meshForRayCasting = undefined;
    this.badgeTexts.mesh?.geometry?.dispose();
    this.badgeTexts.mesh?.removeFromParent();
    this.badgeTexts.mesh = undefined;
    this.terminalPortDots.mesh?.geometry?.dispose();
    this.terminalPortDots.mesh?.removeFromParent();
    this.terminalPortDots.mesh = undefined;
    this.terminalPortDots.meshForRayCasting = undefined;
    this.terminalStubs.edgesMesh?.geometry?.dispose();
    this.terminalStubs.clear();
    this.terminalStubs.edgesMesh = undefined;
    this.highlightedEdges.edgesMesh?.geometry?.dispose();
    this.highlightedEdges.arrowHeadsMesh?.geometry?.dispose();
    this.highlightedEdges.clear();
    this.highlightedEdges.edgesMesh = undefined;
    this.highlightedEdges.arrowHeadsMesh = undefined;
  }

  private applyVisibility(): void {
    if (this.badgeBgs.mesh) {
      this.badgeBgs.mesh.visible = this.visible;
    }
    if (this.badgeGlyphs.mesh) {
      this.badgeGlyphs.mesh.visible = this.visible;
    }
    if (this.badgeTexts.mesh) {
      this.badgeTexts.mesh.visible = this.visible;
    }
    if (this.terminalPortDots.mesh) {
      this.terminalPortDots.mesh.visible = this.visible;
    }
    if (this.terminalStubs.edgesMesh) {
      this.terminalStubs.edgesMesh.visible = this.visible;
    }
    if (this.highlightedEdges.edgesMesh) {
      this.highlightedEdges.edgesMesh.visible = this.visible;
    }
    if (this.highlightedEdges.arrowHeadsMesh) {
      this.highlightedEdges.arrowHeadsMesh.visible = this.visible;
    }
  }

  private resolveEdgeMembers(
    graphId: string,
    edge: ModelEdge,
    tensorRefs: readonly EdgeTensorRef[],
  ): TensorBadgeMember[] {
    const modelGraph = this.webglRenderer.curModelGraph;
    const members: TensorBadgeMember[] = [];
    for (const ref of tensorRefs) {
      const sourceNode = modelGraph.nodesById[ref.sourceNodeId];
      if (!sourceNode || !isOpNode(sourceNode)) {
        continue;
      }
      const outgoingEdges = sourceNode.outgoingEdges ?? [];
      const incomingEdge =
        outgoingEdges.find(
          (e) =>
            e.sourceNodeOutputId === ref.outputId &&
            e.targetNodeId === edge.toNodeId,
        ) ?? outgoingEdges.find((e) => e.sourceNodeOutputId === ref.outputId);
      const meta = resolveOutputTensorMetadata(
        sourceNode,
        ref.outputId,
        incomingEdge,
      );
      members.push({
        ref: {graphId, nodeId: ref.sourceNodeId, outputId: ref.outputId},
        displayLabel: meta.displayLabel,
        name: meta.name,
        shapeText: meta.shapeText,
      });
    }
    return members;
  }

  private getEffectiveDecorations(
    paneIndex: number,
    graphId: string,
    mappedTensorRefs: ReadonlyMap<string, TensorRef> | null,
  ): ReadonlyMap<string, TensorDecoration> {
    const hostDecorationsByKey =
      this.tensorDecorationService.getDecorationsForPane(
        this.webglRenderer.paneId,
        paneIndex,
        graphId,
      );
    // Synced counterpart highlights only apply while sync navigation is on.
    const syncedHighlights =
      this.syncNavigationService != null &&
      this.syncNavigationService.mode() !== SyncNavigationMode.DISABLED
        ? this.tensorDecorationService.getSyncedHighlightTensors(
            this.webglRenderer.paneId,
          )
        : EMPTY_SYNCED_HIGHLIGHTS;
    if (
      syncedHighlights.size === 0 &&
      (mappedTensorRefs === null || mappedTensorRefs.size === 0)
    ) {
      return hostDecorationsByKey;
    }
    const merged = new Map<string, TensorDecoration>(hostDecorationsByKey);
    if (mappedTensorRefs) {
      // Core default glyph for active Mapping v2 tensor mappings: mapped
      // tensors default to 'filled' (unmapped default to 'hollow'); host
      // `glyphVariant` always wins.
      for (const [key, ref] of mappedTensorRefs) {
        const existing = merged.get(key);
        if (existing) {
          if (existing.glyphVariant === undefined) {
            merged.set(key, {
              ...existing,
              glyphVariant: 'filled',
            });
          }
        } else {
          merged.set(key, {
            tensor: ref,
            glyphVariant: 'filled',
          });
        }
      }
    }
    for (const [key, ref] of syncedHighlights) {
      const existing = merged.get(key);
      if (existing) {
        merged.set(key, {
          ...existing,
          outlineStyle: existing.outlineStyle ?? 'solid',
          edgeHighlight: existing.edgeHighlight ?? true,
        });
      } else {
        merged.set(key, {
          tensor: ref,
          outlineStyle: 'solid',
          edgeHighlight: true,
        });
      }
    }
    return merged;
  }

  private buildPickerRows(
    entry: RenderedTensorBadgeEntry,
    paneIndex: number,
  ): TensorPickerRow[] {
    const modelGraph = this.webglRenderer.curModelGraph;
    const mappedTensorRefs =
      this.syncNavigationService?.getMappedTensorRefsForPane(
        paneIndex,
        modelGraph.id,
      ) ?? null;
    const decorationsByKey = this.getEffectiveDecorations(
      paneIndex,
      modelGraph.id,
      mappedTensorRefs,
    );
    const selectedTensor = this.tensorDecorationService.getSelectedTensor(
      this.webglRenderer.paneId,
    );
    const selectedKey = selectedTensor ? toTensorKey(selectedTensor) : null;
    const defaultUnmappedGlyph: 'none' | 'hollow' =
      mappedTensorRefs != null && mappedTensorRefs.size > 0 ? 'hollow' : 'none';

    const defaultTextHex = this.visualizerThemeService
      .getColor(ColorVariable.ON_SURFACE_COLOR)
      .trim()
      .toLowerCase();

    return entry.members.map((member) => {
      const key = toTensorKey(member.ref);
      const dec: TensorDecoration | undefined = decorationsByKey.get(key);
      const glyphVariant = dec?.glyphVariant ?? defaultUnmappedGlyph;
      const customTextColor = dec?.badgeTextColor?.trim();
      const glyphColor =
        glyphVariant === 'filled'
          ? customTextColor && customTextColor.toLowerCase() !== defaultTextHex
            ? customTextColor
            : dec?.outlineColor
          : undefined;
      return {
        ref: {...member.ref},
        key,
        displayLabel: member.displayLabel,
        shapeText: member.shapeText,
        badgeText: dec?.badgeText,
        badgeBgColor: dec?.badgeBgColor,
        badgeTextColor: dec?.badgeTextColor,
        statusText: dec?.statusText,
        actionIcon: dec?.actionIcon,
        glyphVariant,
        glyphColor,
        disabled: dec?.disabled === true,
        selected: selectedKey !== null && key === selectedKey,
      };
    });
  }

  private appendBadgeGeometry(
    badgeId: string,
    center: Point,
    badgeWidth: number,
    displayText: string,
    style: AggregatedBadgeStyle,
    defaultBgColor: three.Color,
    defaultBorderColor: three.Color,
    hairlineBorderColor: three.Color,
    defaultTextColor: three.Color,
    hollowGlyphColor: three.Color,
    accentColor: three.Color,
    surfaceColor: three.Color,
    badgeBgRects: RoundedRectangleData[],
    badgeGlyphRects: RoundedRectangleData[],
    badgeLabels: LabelData[],
  ): void {
    const isMuted = style.dimmed || style.disabled;
    const surfaceMix = isMuted ? 0.38 : 0;
    const rawBgColor = style.badgeBgColor
      ? safeThreeColor(style.badgeBgColor, defaultBgColor)
      : defaultBgColor;
    const bgColor = lerpThreeColor(rawBgColor, surfaceColor, surfaceMix);
    const rawTextColor = style.badgeTextColor
      ? safeThreeColor(style.badgeTextColor, defaultTextColor)
      : defaultTextColor;

    let rawBorderColor = isMuted ? hairlineBorderColor : defaultBorderColor;
    let borderWidth = 1;
    let customSemanticOutline: three.Color | undefined;
    if (style.selected) {
      rawBorderColor = accentColor;
      borderWidth = 1.8;
    } else if (style.outlineStyle !== 'none') {
      const outlineBase = style.outlineColor
        ? safeThreeColor(style.outlineColor, accentColor)
        : accentColor;
      if (style.outlineColor !== undefined) {
        customSemanticOutline = outlineBase;
      }
      // Keep badge borders crisp 1px solid at all zooms; `'dashed'` lowers
      // border contrast gently while the edge/stub polyline carries dashes.
      rawBorderColor =
        style.outlineStyle === 'dashed'
          ? lerpThreeColor(outlineBase, rawBgColor, 0.3)
          : outlineBase;
      borderWidth = 1;
    }
    const borderColor = lerpThreeColor(
      rawBorderColor,
      surfaceColor,
      surfaceMix,
    );

    const badgeYOffset = style.selected
      ? SELECTED_BADGE_Y_OFFSET
      : BADGE_Y_OFFSET;
    const glyphYOffset = style.selected
      ? SELECTED_BADGE_GLYPH_Y_OFFSET
      : BADGE_GLYPH_Y_OFFSET;
    const textYOffset = style.selected
      ? SELECTED_BADGE_TEXT_Y_OFFSET
      : BADGE_TEXT_Y_OFFSET;

    badgeBgRects.push({
      index: badgeBgRects.length,
      id: badgeId,
      bound: {
        x: center.x,
        y: center.y,
        width: badgeWidth,
        height: BADGE_HEIGHT,
      },
      isRounded: true,
      yOffset: badgeYOffset,
      bgColor,
      borderColor,
      borderWidth,
      opacity: 1,
    });

    const hasGlyph = style.isBundle || style.glyphVariant !== 'none';
    let textCenterX = center.x;
    if (hasGlyph) {
      const glyphCenterX =
        center.x -
        badgeWidth / 2 +
        BADGE_HORIZONTAL_PADDING +
        BADGE_GLYPH_SIZE / 2;
      const hasSemanticInk =
        style.badgeTextColor !== undefined &&
        !colorsNearlyEqual(rawTextColor, defaultTextColor);
      const semanticOutline =
        customSemanticOutline !== undefined &&
        !colorsNearlyEqual(customSemanticOutline, accentColor)
          ? customSemanticOutline
          : undefined;
      // Glyph tint: custom text color, else custom outline color, else theme
      // default. Bundles have no text color, so only outline can tint them.
      const filledTint = hasSemanticInk
        ? rawTextColor
        : (semanticOutline ?? accentColor);
      const hollowTint = hasSemanticInk
        ? lerpThreeColor(rawTextColor, rawBgColor, 0.25)
        : semanticOutline
          ? lerpThreeColor(semanticOutline, rawBgColor, 0.25)
          : hollowGlyphColor;
      const glyphFill = lerpThreeColor(
        style.glyphVariant === 'filled' ? filledTint : rawBgColor,
        surfaceColor,
        surfaceMix,
      );
      const glyphBorder = lerpThreeColor(
        style.glyphVariant === 'filled' ? filledTint : hollowTint,
        surfaceColor,
        surfaceMix,
      );

      badgeGlyphRects.push({
        index: badgeGlyphRects.length,
        id: `${badgeId}::glyph_front`,
        bound: {
          x: glyphCenterX,
          y: center.y,
          width: BADGE_GLYPH_SIZE,
          height: BADGE_GLYPH_SIZE,
        },
        isRounded: true,
        yOffset: glyphYOffset,
        bgColor: glyphFill,
        borderColor: glyphBorder,
        borderWidth: 1,
        opacity: 1,
      });

      textCenterX = center.x + (BADGE_GLYPH_SIZE + BADGE_GLYPH_GAP) / 2;
    }
    const effectiveTextColor = lerpThreeColor(
      rawTextColor,
      surfaceColor,
      surfaceMix,
    );
    badgeLabels.push({
      id: `${badgeId}::label`,
      nodeId: badgeId,
      label: displayText,
      height: BADGE_FONT_SIZE,
      hAlign: 'center',
      vAlign: 'center',
      weight: FontWeight.MEDIUM,
      x: textCenterX,
      y: textYOffset,
      z: center.y,
      color: effectiveTextColor,
      borderColor: surfaceColor,
    });
  }
}

function truncateBadgeText(text: string, isBundle: boolean): string {
  if (isBundle || text.length <= MAX_SINGLE_BADGE_CHARS) {
    return text;
  }
  return `${text.slice(0, MAX_SINGLE_BADGE_CHARS - 3)}...`;
}

const NARROW_ASCII_CHARS = ' .,:;!|\'"`ilI1jtfr()[]{}';
const WIDE_ASCII_CHARS = 'mwMW@%';

function estimateTextWidth(text: string): number {
  if (text.length === 0) {
    return 0;
  }
  let width = 1;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (NARROW_ASCII_CHARS.includes(ch)) {
      width += 2.3;
    } else if (WIDE_ASCII_CHARS.includes(ch)) {
      width += 5.3;
    } else if (ch >= 'A' && ch <= 'Z') {
      width += 4.4;
    } else {
      width += 3.85;
    }
  }
  return width;
}

function estimateBadgeWidth(text: string, hasGlyph = true): number {
  const glyphExtra = hasGlyph ? BADGE_GLYPH_SIZE + BADGE_GLYPH_GAP : 0;
  const raw =
    BADGE_HORIZONTAL_PADDING * 2 + glyphExtra + estimateTextWidth(text);
  return Math.max(BADGE_MIN_WIDTH, Math.min(BADGE_MAX_WIDTH, raw));
}

function estimateStablePlacementWidth(
  members: readonly TensorBadgeMember[],
): number {
  const isBundle = members.length > 1;
  if (isBundle) {
    return estimateBadgeWidth(`x${members.length}`, true);
  }
  const baseLabel = truncateBadgeText(members[0]?.displayLabel ?? '', false);
  return Math.min(
    BADGE_MAX_WIDTH,
    estimateBadgeWidth(baseLabel, true) + PLACEMENT_CHIP_BUDGET,
  );
}

function colorsNearlyEqual(a: three.Color, b: three.Color): boolean {
  const ca = a as unknown as {r?: number; g?: number; b?: number};
  const cb = b as unknown as {r?: number; g?: number; b?: number};
  if (
    typeof ca.r !== 'number' ||
    typeof ca.g !== 'number' ||
    typeof ca.b !== 'number' ||
    typeof cb.r !== 'number' ||
    typeof cb.g !== 'number' ||
    typeof cb.b !== 'number'
  ) {
    return false;
  }
  return (
    Math.abs(ca.r - cb.r) < 0.01 &&
    Math.abs(ca.g - cb.g) < 0.01 &&
    Math.abs(ca.b - cb.b) < 0.01
  );
}

function safeThreeColor(cssColor: string, fallback: three.Color): three.Color {
  const trimmed = cssColor.trim();
  if (!trimmed) {
    return fallback;
  }
  if (
    typeof CSS !== 'undefined' &&
    typeof CSS.supports === 'function' &&
    !CSS.supports('color', trimmed)
  ) {
    return fallback;
  }
  try {
    if (
      typeof THREE.Color.prototype?.setStyle === 'function' &&
      typeof THREE.Color.prototype?.setRGB === 'function'
    ) {
      // Three.js `setStyle()` warns instead of throwing on unsupported syntax
      // (e.g. `var(--foo)`), leaving the color unchanged. Probe two sentinels
      // so valid black/white still mutate at least one sentinel.
      const color = new THREE.Color();
      color.setRGB(0, 0, 0);
      color.setStyle(trimmed);
      if (color.r === 0 && color.g === 0 && color.b === 0) {
        const probe = new THREE.Color();
        probe.setRGB(1, 1, 1);
        probe.setStyle(trimmed);
        if (probe.r === 1 && probe.g === 1 && probe.b === 1) {
          return fallback;
        }
      }
      return color;
    }
    return new THREE.Color(trimmed);
  } catch {
    return fallback;
  }
}

function lerpThreeColor(
  color: three.Color,
  target: three.Color,
  alpha: number,
): three.Color {
  if (alpha <= 0) {
    return color;
  }
  const maybeClone = color as unknown as {
    clone?: () => {lerp?: (t: three.Color, a: number) => three.Color};
    r?: number;
    g?: number;
    b?: number;
  };
  if (typeof maybeClone.clone === 'function') {
    const cloned = maybeClone.clone();
    if (cloned && typeof cloned.lerp === 'function') {
      return cloned.lerp(target, alpha);
    }
  }
  const tgt = target as unknown as {r?: number; g?: number; b?: number};
  if (
    typeof maybeClone.r === 'number' &&
    typeof maybeClone.g === 'number' &&
    typeof maybeClone.b === 'number' &&
    typeof tgt.r === 'number' &&
    typeof tgt.g === 'number' &&
    typeof tgt.b === 'number'
  ) {
    return Object.assign(Object.create(Object.getPrototypeOf(color)), color, {
      r: maybeClone.r + (tgt.r - maybeClone.r) * alpha,
      g: maybeClone.g + (tgt.g - maybeClone.g) * alpha,
      b: maybeClone.b + (tgt.b - maybeClone.b) * alpha,
    }) as three.Color;
  }
  return color;
}

function formatTensorBadgeTooltip(
  source: TensorEventSource,
  contextLabel: string,
  members: readonly TensorBadgeMember[],
  style: AggregatedBadgeStyle,
): string {
  if (members.length === 0) {
    return '';
  }
  if (source === 'terminal') {
    if (members.length > 1) {
      return `${contextLabel} · ${members.length} unconsumed outputs\nNo downstream ops · click to inspect`;
    }
    const member = members[0];
    const defaultTooltip = member.shapeText
      ? `${member.displayLabel} (${member.shapeText})`
      : member.displayLabel;
    const primaryName = member.name !== '' ? member.name : member.displayLabel;
    const shapeSuffix = member.shapeText !== '' ? ` (${member.shapeText})` : '';
    const lines = [`${primaryName}${shapeSuffix}`];
    lines.push('Unconsumed output · no downstream ops');
    const customTooltip = style.tooltip?.trim() ?? '';
    if (
      customTooltip !== '' &&
      customTooltip !== defaultTooltip &&
      !customTooltip.toLowerCase().includes('unconsumed')
    ) {
      lines.push(customTooltip);
    }
    const detail = style.statusText?.trim() ?? '';
    if (
      detail !== '' &&
      detail !== customTooltip &&
      !detail.toLowerCase().includes('unconsumed') &&
      !detail.toLowerCase().includes('terminal')
    ) {
      lines.push(detail);
    }
    return lines.join('\n');
  }

  if (members.length > 1) {
    return `${contextLabel} · ${members.length} tensors\nClick to inspect`;
  }
  const baseTooltip = style.tooltip?.trim() ?? members[0].displayLabel;
  const status = style.statusText?.trim() ?? '';
  if (status !== '' && !baseTooltip.includes(status)) {
    return `${baseTooltip}\n${status}`;
  }
  return baseTooltip;
}
