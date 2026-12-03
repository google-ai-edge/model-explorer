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

import {TensorDecoration} from './common/tensor_decoration';
import {TensorRef, toTensorKey} from './common/tensor_ref';
import {Point, Rect} from './common/types';

/** Ordered curve fractions tested when placing an edge tensor badge. */
export const BADGE_PLACEMENT_FRACTIONS: readonly number[] = [
  0.4, 0.6, 0.8, 0.25,
];

/**
 * Default stem length (in scene units) connecting an op's outflow border to the
 * entry border of an unconsumed terminal-output badge (zero tail past badge).
 */
export const TERMINAL_STUB_LENGTH = 10;

/** Default flow-axis badge thickness (matches `BADGE_HEIGHT` in TB layout). */
const DEFAULT_TERMINAL_BADGE_FLOW_SPAN = 14;

/** Resolved member tensor entry for a single badge or multi-tensor bundle. */
export interface TensorBadgeMember {
  readonly ref: TensorRef;
  readonly displayLabel: string;
  readonly name: string;
  readonly shapeText: string;
}

/** Aggregated visual style for a single tensor badge or neutral bundle. */
export interface AggregatedBadgeStyle {
  readonly badgeText: string;
  readonly isBundle: boolean;
  readonly bundleSize: number;
  readonly glyphVariant: 'none' | 'hollow' | 'filled';
  readonly outlineStyle: 'none' | 'solid' | 'dashed';
  readonly outlineColor?: string;
  readonly badgeBgColor?: string;
  readonly badgeTextColor?: string;
  readonly dimmed: boolean;
  readonly disabled: boolean;
  readonly edgeHighlight: boolean;
  readonly edgeHighlightColor?: string;
  readonly edgeStyle: 'solid' | 'dashed';
  readonly selected: boolean;
  readonly tooltip?: string;
  readonly statusText?: string;
}

/** Outflow-side terminal stub geometry in scene coordinates. */
export interface TerminalStubGeometry {
  readonly start: Point;
  readonly end: Point;
  readonly badgeCenter: Point;
}

/**
 * Combines member decorations into one badge style.
 *
 * Bundles (more than one member) render neutral: text `xN`, tooltip
 * `N tensors`, and member `badgeBgColor`, `badgeTextColor`, and `statusText`
 * are ignored. Glyph is `'filled'` if any member is filled, else `'hollow'` if
 * any member is hollow or it is a bundle, else `defaultUnmappedGlyph`.
 * `dimmed` and `disabled` require all members; `selected` requires any. A
 * dashed outline or edge, or `edgeHighlight`, on any member wins. Outline
 * color is the first defined `outlineColor` among members with the winning
 * outline style; edge highlight color is the first defined
 * `edgeHighlightColor` among highlighted members.
 */
export function aggregateTensorDecorations(
  members: readonly TensorBadgeMember[],
  decorationsByKey: ReadonlyMap<string, TensorDecoration>,
  selectedTensorKey: string | null,
  defaultUnmappedGlyph: 'none' | 'hollow' = 'none',
): AggregatedBadgeStyle {
  const bundleSize = members.length;
  const isBundle = bundleSize > 1;

  if (bundleSize === 0) {
    return {
      badgeText: '',
      isBundle: false,
      bundleSize: 0,
      glyphVariant: defaultUnmappedGlyph,
      outlineStyle: 'none',
      dimmed: false,
      disabled: false,
      edgeHighlight: false,
      edgeStyle: 'solid',
      selected: false,
    };
  }

  let anyFilled = false;
  let anyHollow = false;
  let allDimmed = true;
  let allDisabled = true;
  let outlineStyle: 'none' | 'solid' | 'dashed' = 'none';
  let outlineColor: string | undefined;
  let edgeHighlight = false;
  let edgeHighlightColor: string | undefined;
  let edgeStyle: 'solid' | 'dashed' = 'solid';
  let selected = false;

  for (const member of members) {
    const key = toTensorKey(member.ref);
    if (selectedTensorKey !== null && key === selectedTensorKey) {
      selected = true;
    }
    const dec = decorationsByKey.get(key);
    if (dec?.glyphVariant === 'filled') {
      anyFilled = true;
    } else if (dec?.glyphVariant === 'hollow') {
      anyHollow = true;
    }
    if (!dec?.dimmed) {
      allDimmed = false;
    }
    if (!dec?.disabled) {
      allDisabled = false;
    }
    if (dec?.outlineStyle === 'dashed') {
      if (outlineStyle !== 'dashed') {
        outlineStyle = 'dashed';
        outlineColor = dec.outlineColor;
      } else if (outlineColor === undefined && dec.outlineColor !== undefined) {
        outlineColor = dec.outlineColor;
      }
    } else if (dec?.outlineStyle === 'solid' && outlineStyle !== 'dashed') {
      outlineStyle = 'solid';
      outlineColor ??= dec.outlineColor;
    }
    if (dec?.edgeHighlight) {
      edgeHighlight = true;
      if (
        edgeHighlightColor === undefined &&
        dec.edgeHighlightColor !== undefined
      ) {
        edgeHighlightColor = dec.edgeHighlightColor;
      }
    }
    if (dec?.edgeStyle === 'dashed') {
      edgeStyle = 'dashed';
    }
  }

  const firstMember = members[0];
  const firstDec = decorationsByKey.get(toTensorKey(firstMember.ref));

  return {
    badgeText: isBundle
      ? `x${bundleSize}`
      : (firstDec?.badgeText ?? firstMember.displayLabel),
    isBundle,
    bundleSize,
    glyphVariant: anyFilled
      ? 'filled'
      : anyHollow || isBundle
        ? 'hollow'
        : defaultUnmappedGlyph,
    outlineStyle,
    outlineColor,
    badgeBgColor: isBundle ? undefined : firstDec?.badgeBgColor,
    badgeTextColor: isBundle ? undefined : firstDec?.badgeTextColor,
    dimmed: allDimmed,
    disabled: allDisabled,
    edgeHighlight,
    edgeHighlightColor,
    edgeStyle,
    selected,
    tooltip: isBundle
      ? `${bundleSize} tensors`
      : (firstDec?.tooltip ??
        (firstMember.shapeText
          ? `${firstMember.displayLabel} (${firstMember.shapeText})`
          : firstMember.displayLabel)),
    statusText: isBundle ? undefined : firstDec?.statusText,
  };
}

/**
 * Samples a point at normalized arc-length `fraction` (`0..1`) along a
 * polyline in scene coordinates.
 */
export function samplePolylineAtFraction(
  points: readonly Point[],
  fraction: number,
): Point {
  if (points.length === 0) {
    return {x: 0, y: 0};
  }
  if (points.length === 1) {
    return {x: points[0].x, y: points[0].y};
  }

  const clamped = Math.max(0, Math.min(1, fraction));
  const segLengths: number[] = [];
  let totalLength = 0;
  for (let i = 0; i < points.length - 1; i++) {
    const dx = points[i + 1].x - points[i].x;
    const dy = points[i + 1].y - points[i].y;
    const len = Math.hypot(dx, dy);
    segLengths.push(len);
    totalLength += len;
  }

  if (totalLength < 1e-6) {
    return {x: points[0].x, y: points[0].y};
  }

  const targetDist = clamped * totalLength;
  let accum = 0;
  for (let i = 0; i < segLengths.length; i++) {
    const segLen = segLengths[i];
    if (accum + segLen >= targetDist || i === segLengths.length - 1) {
      const localT = segLen < 1e-6 ? 0 : (targetDist - accum) / segLen;
      return {
        x: points[i].x + (points[i + 1].x - points[i].x) * localT,
        y: points[i].y + (points[i + 1].y - points[i].y) * localT,
      };
    }
    accum += segLen;
  }

  const last = points[points.length - 1];
  return {x: last.x, y: last.y};
}

/**
 * Uniform spatial occupancy grid for fast AABB overlap checks during one-shot
 * layout-time badge placement.
 */
export class SpatialOccupancyGrid {
  private readonly cells = new Map<string, Rect[]>();

  constructor(private readonly cellSize = 40) {}

  insert(rect: Rect): void {
    const minCx = Math.floor(rect.x / this.cellSize);
    const maxCx = Math.floor((rect.x + rect.width) / this.cellSize);
    const minCy = Math.floor(rect.y / this.cellSize);
    const maxCy = Math.floor((rect.y + rect.height) / this.cellSize);

    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cy = minCy; cy <= maxCy; cy++) {
        const key = `${cx},${cy}`;
        let bucket = this.cells.get(key);
        if (!bucket) {
          bucket = [];
          this.cells.set(key, bucket);
        }
        bucket.push(rect);
      }
    }
  }

  hasOverlap(rect: Rect): boolean {
    const minCx = Math.floor(rect.x / this.cellSize);
    const maxCx = Math.floor((rect.x + rect.width) / this.cellSize);
    const minCy = Math.floor(rect.y / this.cellSize);
    const maxCy = Math.floor((rect.y + rect.height) / this.cellSize);

    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cy = minCy; cy <= maxCy; cy++) {
        const bucket = this.cells.get(`${cx},${cy}`);
        if (!bucket) {
          continue;
        }
        for (const other of bucket) {
          if (rectsOverlap(rect, other)) {
            return true;
          }
        }
      }
    }
    return false;
  }
}

/**
 * Deterministically places an edge badge along `curvePoints` by trying each
 * candidate fraction in `fractions` (`[0.4, 0.6, 0.8, 0.25]`), selecting the
 * first position whose centered AABB overlaps neither a rendered node nor a
 * previously placed badge, and inserting the chosen AABB into `grid`.
 */
export function placeEdgeBadge(
  curvePoints: readonly Point[],
  badgeWidth: number,
  badgeHeight: number,
  grid: SpatialOccupancyGrid,
  fractions: readonly number[] = BADGE_PLACEMENT_FRACTIONS,
): Point {
  const fallback = samplePolylineAtFraction(curvePoints, fractions[0] ?? 0.4);
  let chosen = fallback;

  for (const fraction of fractions) {
    const candidate = samplePolylineAtFraction(curvePoints, fraction);
    const rect: Rect = {
      x: candidate.x - badgeWidth / 2,
      y: candidate.y - badgeHeight / 2,
      width: badgeWidth,
      height: badgeHeight,
    };
    if (!grid.hasOverlap(rect)) {
      chosen = candidate;
      break;
    }
  }

  grid.insert({
    x: chosen.x - badgeWidth / 2,
    y: chosen.y - badgeHeight / 2,
    width: badgeWidth,
    height: badgeHeight,
  });
  return chosen;
}

/**
 * Computes the outflow-side terminal output connector endpoints and badge
 * center inside the terminal clearance reserved by `GraphLayout`.
 *
 * The connector starts on the producer node's outflow edge (`start`) and
 * terminates flush at the badge's entry border (`end`), with zero line tail
 * extending past the badge so it reads as an attached output-port tag rather
 * than a truncated edge to a hidden node. When the node also emits normal
 * outgoing edges (`siblingOutflowCurves`), nudges the cross-axis anchor and
 * badge center into open space away from sibling edges and `siblingNodeRects`.
 */
export function computeTerminalStubGeometry(
  nodeRect: Rect,
  isLeftToRight: boolean,
  stubLength = TERMINAL_STUB_LENGTH,
  siblingOutflowCurves: ReadonlyArray<readonly Point[]> = [],
  badgeCrossSpan = 0,
  siblingNodeRects: readonly Rect[] = [],
  badgeFlowSpan = DEFAULT_TERMINAL_BADGE_FLOW_SPAN,
): TerminalStubGeometry {
  const startFlow = isLeftToRight
    ? nodeRect.x + nodeRect.width
    : nodeRect.y + nodeRect.height;
  const entryFlow = startFlow + stubLength;
  const resolvedFlowSpan = Math.max(0, badgeFlowSpan);
  const badgeFlow = entryFlow + resolvedFlowSpan / 2;
  const badgeFarFlow = entryFlow + resolvedFlowSpan;
  const nodeMin = isLeftToRight ? nodeRect.y : nodeRect.x;
  const nodeMax = nodeMin + (isLeftToRight ? nodeRect.height : nodeRect.width);
  const nodeCenter = (nodeMin + nodeMax) / 2;

  const toGeom = (
    startCross: number,
    badgeCross: number,
  ): TerminalStubGeometry =>
    isLeftToRight
      ? {
          start: {x: startFlow, y: startCross},
          end: {x: entryFlow, y: badgeCross},
          badgeCenter: {x: badgeFlow, y: badgeCross},
        }
      : {
          start: {x: startCross, y: startFlow},
          end: {x: badgeCross, y: entryFlow},
          badgeCenter: {x: badgeCross, y: badgeFlow},
        };

  if (siblingOutflowCurves.length === 0) {
    return toGeom(nodeCenter, nodeCenter);
  }

  const edgeIntervals = collectBlockedCrossIntervals(
    siblingOutflowCurves,
    isLeftToRight,
    startFlow - 1,
    badgeFarFlow + 2,
  );
  if (edgeIntervals.length === 0) {
    return toGeom(nodeCenter, nodeCenter);
  }

  const halfBadge = Math.max(10, badgeCrossSpan / 2);
  const edgeClearance = 6;
  const requiredHalf = halfBadge + edgeClearance;

  const isRangeClear = (
    center: number,
    half: number,
    intervals: ReadonlyArray<readonly [number, number]>,
  ): boolean => {
    const lo = center - half;
    const hi = center + half;
    for (const [bMin, bMax] of intervals) {
      if (lo <= bMax && hi >= bMin) {
        return false;
      }
    }
    return true;
  };

  if (isRangeClear(nodeCenter, requiredHalf, edgeIntervals)) {
    return toGeom(nodeCenter, nodeCenter);
  }

  const nodeSpan = nodeMax - nodeMin;
  const anchorMargin = Math.min(8, Math.max(2, nodeSpan * 0.2));
  const anchorMin = nodeMin + anchorMargin;
  const anchorMax = nodeMax - anchorMargin;

  // Check interior gaps between sibling outgoing edges along the outflow edge.
  let bestGapCenter: number | null = null;
  let bestGapDist = Infinity;
  for (let i = 0; i < edgeIntervals.length - 1; i++) {
    const gapLo = edgeIntervals[i][1] + requiredHalf;
    const gapHi = edgeIntervals[i + 1][0] - requiredHalf;
    if (gapLo <= gapHi) {
      const clamped = Math.max(
        gapLo,
        Math.min(gapHi, Math.max(anchorMin, Math.min(anchorMax, nodeCenter))),
      );
      if (clamped >= anchorMin && clamped <= anchorMax) {
        const dist = Math.abs(clamped - nodeCenter);
        if (dist < bestGapDist) {
          bestGapDist = dist;
          bestGapCenter = clamped;
        }
      }
    }
  }
  if (bestGapCenter !== null) {
    return toGeom(bestGapCenter, bestGapCenter);
  }

  // Collect neighboring node cross-intervals inside the badge clearance band so
  // we avoid nudging into an adjacent op.
  const neighborIntervals: Array<readonly [number, number]> = [];
  for (const r of siblingNodeRects) {
    const rFlowMin = isLeftToRight ? r.x : r.y;
    const rFlowMax = rFlowMin + (isLeftToRight ? r.width : r.height);
    if (rFlowMax <= startFlow - 2 || rFlowMin >= badgeFarFlow + 8) {
      continue;
    }
    const rCrossMin = isLeftToRight ? r.y : r.x;
    const rCrossMax = rCrossMin + (isLeftToRight ? r.height : r.width);
    neighborIntervals.push([rCrossMin - 4, rCrossMax + 4]);
  }

  const firstEdgeMin = edgeIntervals[0][0];
  const lastEdgeMax = edgeIntervals[edgeIntervals.length - 1][1];
  const maxLateralShift = halfBadge + 10;

  const lowAnchorCap = Math.min(anchorMax, firstEdgeMin - edgeClearance);
  const lowStart =
    lowAnchorCap >= anchorMin
      ? Math.max(anchorMin, Math.min(lowAnchorCap, firstEdgeMin - requiredHalf))
      : anchorMin;
  const lowBadge = Math.max(
    lowStart - maxLateralShift,
    Math.min(lowStart, firstEdgeMin - requiredHalf),
  );
  const lowClearOfNeighbors = isRangeClear(
    lowBadge,
    halfBadge,
    neighborIntervals,
  );
  const lowRoom = firstEdgeMin - nodeMin;

  const highAnchorFloor = Math.max(anchorMin, lastEdgeMax + edgeClearance);
  const highStart =
    highAnchorFloor <= anchorMax
      ? Math.min(
          anchorMax,
          Math.max(highAnchorFloor, lastEdgeMax + requiredHalf),
        )
      : anchorMax;
  const highBadge = Math.min(
    highStart + maxLateralShift,
    Math.max(highStart, lastEdgeMax + requiredHalf),
  );
  const highClearOfNeighbors = isRangeClear(
    highBadge,
    halfBadge,
    neighborIntervals,
  );
  const highRoom = nodeMax - lastEdgeMax;

  let pickLow: boolean;
  if (lowClearOfNeighbors !== highClearOfNeighbors) {
    pickLow = lowClearOfNeighbors;
  } else {
    // Prefer whichever side has more unobstructed outflow edge; tie-break high
    // (right in TB, down in LR) away from the bottom-left legend panel.
    pickLow = lowRoom > highRoom + 1;
  }

  const startCross = pickLow ? lowStart : highStart;
  const badgeCross = pickLow ? lowBadge : highBadge;
  return toGeom(startCross, badgeCross);
}

function collectBlockedCrossIntervals(
  curves: ReadonlyArray<readonly Point[]>,
  isLeftToRight: boolean,
  flowMin: number,
  flowMax: number,
): Array<[number, number]> {
  const raw: Array<[number, number]> = [];
  for (const pts of curves) {
    if (pts.length < 2) {
      continue;
    }
    let cMin = Infinity;
    let cMax = -Infinity;
    for (let i = 0; i < pts.length - 1; i++) {
      const f0 = isLeftToRight ? pts[i].x : pts[i].y;
      const c0 = isLeftToRight ? pts[i].y : pts[i].x;
      const f1 = isLeftToRight ? pts[i + 1].x : pts[i + 1].y;
      const c1 = isLeftToRight ? pts[i + 1].y : pts[i + 1].x;
      const segLo = Math.min(f0, f1);
      const segHi = Math.max(f0, f1);
      if (segHi < flowMin || segLo > flowMax) {
        continue;
      }
      const df = f1 - f0;
      if (Math.abs(df) < 1e-6) {
        cMin = Math.min(cMin, c0, c1);
        cMax = Math.max(cMax, c0, c1);
        continue;
      }
      const t0 = Math.max(0, Math.min(1, (flowMin - f0) / df));
      const t1 = Math.max(0, Math.min(1, (flowMax - f0) / df));
      const ca = c0 + (c1 - c0) * t0;
      const cb = c0 + (c1 - c0) * t1;
      cMin = Math.min(cMin, ca, cb);
      cMax = Math.max(cMax, ca, cb);
    }
    if (cMin <= cMax) {
      raw.push([cMin, cMax]);
    }
  }
  if (raw.length <= 1) {
    return raw;
  }
  raw.sort((a, b) => a[0] - b[0]);
  const merged: Array<[number, number]> = [raw[0]];
  for (let i = 1; i < raw.length; i++) {
    const prev = merged[merged.length - 1];
    if (raw[i][0] <= prev[1] + 1) {
      prev[1] = Math.max(prev[1], raw[i][1]);
    } else {
      merged.push(raw[i]);
    }
  }
  return merged;
}

function rectsOverlap(a: Rect, b: Rect): boolean {
  return (
    a.x < b.x + b.width &&
    a.x + a.width > b.x &&
    a.y < b.y + b.height &&
    a.y + a.height > b.y
  );
}
