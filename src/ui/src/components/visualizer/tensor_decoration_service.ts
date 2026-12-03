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

import {Injectable, inject, signal} from '@angular/core';
import {Subject} from 'rxjs';
import {AppService} from './app_service';
import {
  SelectionDismissedDetail,
  TensorDecoration,
  TensorEventDetail,
  TensorHoveredDetail,
} from './common/tensor_decoration';
import {TensorRef, toTensorKey} from './common/tensor_ref';
import {ShowOnEdgeItemType} from './common/types';

interface PaneDecorationEntry {
  readonly graphId?: string;
  readonly decorations: ReadonlyMap<string, TensorDecoration>;
}

/**
 * Per-instance store for tensor decorations and selection. Owns the
 * session-scoped ShowOnEdge auto-switch and the user-initiated tensor events.
 */
@Injectable()
export class TensorDecorationService {
  private readonly appService = inject(AppService);

  /** Decorations keyed by pane ID → `{graphId, decorations}`. */
  private readonly decorationsByPaneId = signal<
    Record<string, PaneDecorationEntry>
  >({});

  /**
   * Pending decorations supplied before a pane finishes initial graph
   * processing, keyed by `graphId` → `toTensorKey(ref)` → `TensorDecoration`.
   */
  private readonly pendingDecorationsByGraphId = signal<
    ReadonlyMap<string, ReadonlyMap<string, TensorDecoration>>
  >(new Map());

  /**
   * Pending decorations supplied with an explicit `paneIndex` before that pane
   * exists, keyed by `paneIndex` → `toTensorKey(ref)` → `TensorDecoration`.
   */
  private readonly pendingDecorationsByPaneIndex = signal<
    Record<number, ReadonlyMap<string, TensorDecoration>>
  >({});

  /** Active selected tensor keyed by pane ID. */
  private readonly selectedTensorByPaneId = signal<
    Record<string, TensorRef | null>
  >({});

  /**
   * Native cross-pane synced counterpart tensor highlights keyed by pane ID.
   * Layered non-destructively beneath host `TensorDecoration`s.
   */
  private readonly syncedHighlightTensorsByPaneId = signal<
    Record<string, ReadonlyMap<string, TensorRef>>
  >({});

  /**
   * Panes where the user picked a ShowOnEdge item in the UI this session;
   * these panes are never auto-switched. A value restored from localStorage
   * does not count.
   */
  private readonly userExplicitShowOnEdgePaneIds = new Set<string>();

  /** Panes that currently have `#tensor-picker` open. */
  private readonly openPickerPaneIds = new Set<string>();

  /** User-intent event streams (never fired by programmatic setters). */
  readonly tensorSelected$ = new Subject<TensorEventDetail>();
  readonly tensorHovered$ = new Subject<TensorHoveredDetail>();
  readonly selectionDismissed$ = new Subject<SelectionDismissedDetail>();

  constructor() {
    this.appService.registerEdgeTensorModeClaimer(
      (paneId, paneIndex, graphId) =>
        this.claimInitialEdgeTensorMode(paneId, paneIndex, graphId),
    );
  }

  /** Marks a pane as having a session-explicit user ShowOnEdge choice. */
  markUserExplicitShowOnEdge(paneId: string): void {
    this.userExplicitShowOnEdgePaneIds.add(paneId);
  }

  /** Tracks whether `#tensor-picker` is currently open in `paneId`. */
  setPickerOpen(paneId: string, open: boolean): void {
    if (open) {
      this.openPickerPaneIds.add(paneId);
    } else {
      this.openPickerPaneIds.delete(paneId);
    }
  }

  /** Returns true if `#tensor-picker` is currently open in `paneId`. */
  hasOpenPicker(paneId: string): boolean {
    return this.openPickerPaneIds.has(paneId);
  }

  /**
   * Replaces decorations for pane `paneIndex` (queued if that pane does not
   * exist yet), or, when `paneIndex` is omitted, for every pane, routed by
   * `tensor.graphId` (panes with no match are cleared); `[]` clears. A
   * non-empty set switches the pane's ShowOnEdge to "Tensor badges" unless
   * the user picked an item this session. Emits no tensor events.
   */
  setTensorDecorations(
    decorations: readonly TensorDecoration[],
    paneIndex?: number,
  ): void {
    const safeList = Array.isArray(decorations) ? decorations : [];
    const panes = this.appService.panes();

    if (paneIndex !== undefined) {
      if (!Number.isInteger(paneIndex) || paneIndex < 0) {
        return;
      }
      const nextMap = buildDecorationMap(safeList);
      const pane = panes[paneIndex];
      if (!pane) {
        this.pendingDecorationsByPaneIndex.update((prev) => {
          const next = {...prev};
          if (nextMap.size === 0) {
            delete next[paneIndex];
          } else {
            next[paneIndex] = nextMap;
          }
          return next;
        });
        return;
      }

      this.pendingDecorationsByPaneIndex.update((prev) => {
        if (!(paneIndex in prev)) {
          return prev;
        }
        const next = {...prev};
        delete next[paneIndex];
        return next;
      });
      const paneGraphId =
        pane.modelGraph?.id ?? this.appService.getGraphByPaneId(pane.id)?.id;
      this.decorationsByPaneId.update((prev) => ({
        ...prev,
        [pane.id]: {graphId: paneGraphId, decorations: nextMap},
      }));
      if (nextMap.size > 0) {
        this.maybeAutoSwitchPaneToTensorBadges(pane.id);
      }
      return;
    }

    // Omitted paneIndex: clear all when empty, else partition by graphId and
    // apply to every matching pane (plus queue for panes not yet processed).
    if (safeList.length === 0) {
      this.decorationsByPaneId.set({});
      this.pendingDecorationsByGraphId.set(new Map());
      this.pendingDecorationsByPaneIndex.set({});
      return;
    }

    // Omitted paneIndex replaces decorations for every pane, so drop any
    // queued paneIndex-scoped entries before partitioning by graphId.
    this.pendingDecorationsByPaneIndex.set({});

    const byGraphId = new Map<string, Map<string, TensorDecoration>>();
    for (const decoration of safeList) {
      if (!decoration?.tensor) {
        continue;
      }
      const graphId = decoration.tensor.graphId;
      let map = byGraphId.get(graphId);
      if (!map) {
        map = new Map<string, TensorDecoration>();
        byGraphId.set(graphId, map);
      }
      map.set(toTensorKey(decoration.tensor), decoration);
    }

    this.pendingDecorationsByGraphId.set(byGraphId);

    const nextByPaneId: Record<string, PaneDecorationEntry> = {};
    const panesToAutoSwitch: string[] = [];
    for (const pane of panes) {
      const graphId =
        pane.modelGraph?.id ?? this.appService.getGraphByPaneId(pane.id)?.id;
      if (graphId == null) {
        continue;
      }
      const matching = byGraphId.get(graphId);
      if (matching && matching.size > 0) {
        nextByPaneId[pane.id] = {graphId, decorations: matching};
        panesToAutoSwitch.push(pane.id);
      } else {
        nextByPaneId[pane.id] = {
          graphId,
          decorations: new Map<string, TensorDecoration>(),
        };
      }
    }
    this.decorationsByPaneId.set(nextByPaneId);

    for (const paneId of panesToAutoSwitch) {
      this.maybeAutoSwitchPaneToTensorBadges(paneId);
    }
  }

  /**
   * Claims initial `edgeTensorMode` for a pane starting layout: promotes any
   * pending decorations for that pane/graph and auto-switches ShowOnEdge to
   * `TENSOR_BADGES` (in memory only, without writing `localStorage`) unless
   * the user explicitly chose another item in this session.
   */
  claimInitialEdgeTensorMode(
    paneId: string,
    paneIndex: number,
    graphId: string,
  ): boolean {
    const existing = this.decorationsByPaneId()[paneId];
    const existingForGraph = existing?.graphId === graphId;
    let hasDecorations = existingForGraph
      ? existing.decorations.size > 0
      : hasDecorationForGraph(existing?.decorations, graphId);
    if (!hasDecorations && !existingForGraph) {
      const byIndex = this.pendingDecorationsByPaneIndex()[paneIndex];
      const byGraph = this.pendingDecorationsByGraphId().get(graphId);
      let promoted: ReadonlyMap<string, TensorDecoration> | undefined;
      if (byIndex && byIndex.size > 0) {
        promoted = byIndex;
        this.pendingDecorationsByPaneIndex.update((prev) => {
          if (!(paneIndex in prev)) {
            return prev;
          }
          const next = {...prev};
          delete next[paneIndex];
          return next;
        });
      } else if (byGraph && byGraph.size > 0) {
        promoted = byGraph;
      }
      if (promoted) {
        this.decorationsByPaneId.update((prev) => ({
          ...prev,
          [paneId]: {graphId, decorations: promoted},
        }));
        hasDecorations = true;
      }
    }

    const curShowOnEdge = this.appService.getShowOnEdgeItem(paneId, paneId);
    if (curShowOnEdge?.type === ShowOnEdgeItemType.TENSOR_BADGES) {
      return true;
    }
    if (this.userExplicitShowOnEdgePaneIds.has(paneId)) {
      return false;
    }
    if (hasDecorations) {
      this.applyAutoSwitchWithoutStorage(paneId);
      return true;
    }
    return false;
  }

  /** Returns the reactive decoration map for the given pane ID and graph ID. */
  getDecorationsForPane(
    paneId: string,
    paneIndex: number,
    graphId?: string,
  ): ReadonlyMap<string, TensorDecoration> {
    const direct = this.decorationsByPaneId()[paneId];
    if (
      direct &&
      (graphId == null ||
        direct.graphId === graphId ||
        hasDecorationForGraph(direct.decorations, graphId))
    ) {
      return direct.decorations;
    }
    const byIndex = this.pendingDecorationsByPaneIndex()[paneIndex];
    if (byIndex) {
      return byIndex;
    }
    if (graphId != null) {
      const byGraph = this.pendingDecorationsByGraphId().get(graphId);
      if (byGraph) {
        return byGraph;
      }
    }
    return EMPTY_DECORATION_MAP;
  }

  /**
   * Programmatically sets or clears (`null`) the selected tensor for a pane.
   * Never dispatches `tensorSelected`.
   */
  setSelectedTensor(tensor: TensorRef | null, paneIndex = 0): boolean {
    if (!Number.isInteger(paneIndex) || paneIndex < 0) {
      return false;
    }
    const pane = this.appService.panes()[paneIndex];
    if (!pane) {
      return false;
    }
    this.selectedTensorByPaneId.update((prev) => ({
      ...prev,
      [pane.id]: tensor ? {...tensor} : null,
    }));
    return true;
  }

  /** Returns the currently selected tensor for `paneId`, or `null`. */
  getSelectedTensor(paneId: string): TensorRef | null {
    return this.selectedTensorByPaneId()[paneId] ?? null;
  }

  /** Updates selection from user interaction and emits `tensorSelected`. */
  emitUserTensorSelected(detail: TensorEventDetail): void {
    const pane = this.appService.panes()[detail.paneIndex];
    if (pane) {
      this.selectedTensorByPaneId.update((prev) => ({
        ...prev,
        [pane.id]: {...detail.tensor},
      }));
    }
    this.tensorSelected$.next(detail);
  }

  /** Emits `tensorHovered` from user pointer/keyboard interaction. */
  emitUserTensorHovered(detail: TensorHoveredDetail): void {
    this.tensorHovered$.next(detail);
  }

  /** Clears selected tensor for the pane and emits `selectionDismissed`. */
  emitUserSelectionDismissed(detail: SelectionDismissedDetail): void {
    const pane = this.appService.panes()[detail.paneIndex];
    if (pane) {
      this.selectedTensorByPaneId.update((prev) => ({
        ...prev,
        [pane.id]: null,
      }));
    }
    this.selectionDismissed$.next(detail);
  }

  /** Sets native cross-pane synced counterpart highlight tensors for `paneId`. */
  setSyncedHighlightTensors(
    paneId: string,
    tensors: readonly TensorRef[],
  ): void {
    const map = new Map<string, TensorRef>();
    for (const tensor of tensors) {
      map.set(toTensorKey(tensor), {...tensor});
    }
    this.syncedHighlightTensorsByPaneId.update((prev) => ({
      ...prev,
      [paneId]: map,
    }));
  }

  /** Returns native cross-pane synced counterpart highlight tensors for `paneId`. */
  getSyncedHighlightTensors(paneId: string): ReadonlyMap<string, TensorRef> {
    return (
      this.syncedHighlightTensorsByPaneId()[paneId] ??
      EMPTY_SYNCED_HIGHLIGHT_MAP
    );
  }

  /** Resets per-instance state when graph collections reload. */
  reset(): void {
    this.decorationsByPaneId.set({});
    this.pendingDecorationsByGraphId.set(new Map());
    this.pendingDecorationsByPaneIndex.set({});
    this.selectedTensorByPaneId.set({});
    this.syncedHighlightTensorsByPaneId.set({});
    this.userExplicitShowOnEdgePaneIds.clear();
    this.openPickerPaneIds.clear();
  }

  private maybeAutoSwitchPaneToTensorBadges(paneId: string): void {
    if (this.userExplicitShowOnEdgePaneIds.has(paneId)) {
      return;
    }
    const cur = this.appService.getShowOnEdgeItem(paneId, paneId);
    if (cur?.type === ShowOnEdgeItemType.TENSOR_BADGES) {
      return;
    }
    this.applyAutoSwitchWithoutStorage(paneId);
  }

  private applyAutoSwitchWithoutStorage(paneId: string): void {
    // Auto-switch sets ShowOnEdge in memory only; never writes to localStorage.
    this.appService.setShowOnEdge(
      paneId,
      paneId,
      ShowOnEdgeItemType.TENSOR_BADGES,
    );
  }
}

const EMPTY_DECORATION_MAP: ReadonlyMap<string, TensorDecoration> = new Map();
const EMPTY_SYNCED_HIGHLIGHT_MAP: ReadonlyMap<string, TensorRef> = new Map();

function hasDecorationForGraph(
  map: ReadonlyMap<string, TensorDecoration> | undefined,
  graphId: string,
): boolean {
  if (!map || map.size === 0) {
    return false;
  }
  for (const decoration of map.values()) {
    if (decoration.tensor.graphId === graphId) {
      return true;
    }
  }
  return false;
}

function buildDecorationMap(
  decorations: readonly TensorDecoration[],
): ReadonlyMap<string, TensorDecoration> {
  const map = new Map<string, TensorDecoration>();
  for (const decoration of decorations) {
    if (!decoration?.tensor) {
      continue;
    }
    map.set(toTensorKey(decoration.tensor), decoration);
  }
  return map;
}
