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
import {GroupNode, ModelGraph, OpNode} from './common/model_graph';
import {
  DiffConfig,
  SyncNavigationMappingKind,
  SyncNavigationMappingOrigin,
  SyncNavigationMode,
} from './common/sync_navigation';
import {isOpNode, resolveOutputTensorMetadata} from './common/utils';
import {
  EffectiveMappingEntry,
  PaneBindingInfo,
  SyncNavigationService,
} from './sync_navigation_service';

/** Semantic diff classification for an op node compared against the baseline. */
export type DiffStateKind =
  | 'added'
  | 'deleted'
  | 'modified'
  | 'transformed'
  | 'unchanged';

/** A single differing field recorded for a 1:1 op node correspondence. */
export interface DiffFieldChange {
  readonly field: string;
  readonly baselineValue: string;
  readonly comparedValue: string;
}

/** Computed diff details for a single op node in one pane. */
export interface NodeDiffInfo {
  readonly nodeId: string;
  readonly state: DiffStateKind;
  readonly counterpartNodeIds: readonly string[];
  readonly counterpartPaneIndex: number;
  readonly origin?: SyncNavigationMappingOrigin;
  readonly label?: string;
  readonly fieldChanges: readonly DiffFieldChange[];
}

/** Aggregate diff summary counts (`+A −D ~M ⇄T`) for a baseline/compared view. */
export interface DiffCounts {
  readonly added: number;
  readonly deleted: number;
  readonly modified: number;
  readonly transformed: number;
}

/** Rolled-up diff summary for a collapsed group node's descendant op nodes. */
export interface CollapsedGroupDiffRollup {
  readonly dominantState: Exclude<DiffStateKind, 'unchanged'>;
  readonly counts: DiffCounts;
  readonly changedCount: number;
  readonly totalDescendants: number;
}

/**
 * Computes the diff state rollup across a collapsed group node's descendants
 * using priority `transformed > deleted > added > modified`.
 */
export function computeGroupDiffRollup(
  descendantOpIds: readonly string[],
  nodeDiffMap: ReadonlyMap<string, NodeDiffInfo>,
): CollapsedGroupDiffRollup | null {
  let added = 0;
  let deleted = 0;
  let modified = 0;
  let transformed = 0;
  let changedCount = 0;

  for (const opId of descendantOpIds) {
    const info = nodeDiffMap.get(opId);
    if (!info) {
      continue;
    }
    switch (info.state) {
      case 'added':
        added++;
        changedCount++;
        break;
      case 'deleted':
        deleted++;
        changedCount++;
        break;
      case 'modified':
        modified++;
        changedCount++;
        break;
      case 'transformed':
        transformed++;
        changedCount++;
        break;
      default:
        break;
    }
  }

  if (changedCount === 0) {
    return null;
  }

  let dominantState: Exclude<DiffStateKind, 'unchanged'>;
  if (transformed > 0) {
    dominantState = 'transformed';
  } else if (deleted > 0) {
    dominantState = 'deleted';
  } else if (added > 0) {
    dominantState = 'added';
  } else {
    dominantState = 'modified';
  }

  return {
    dominantState,
    counts: {added, deleted, modified, transformed},
    changedCount,
    totalDescendants: descendantOpIds.length,
  };
}

/** Memoized op-node diff result between a baseline graph and a compared graph. */
export interface GraphDiffResult {
  readonly baselinePaneIndex: number;
  readonly comparedPaneIndex: number;
  readonly baselineNodes: ReadonlyMap<string, NodeDiffInfo>;
  readonly comparedNodes: ReadonlyMap<string, NodeDiffInfo>;
  readonly counts: DiffCounts;
}

/** Options passed to the pure `computeDiffStates()` engine. */
export interface ComputeDiffStatesOptions {
  readonly baselinePaneIndex?: number;
  readonly comparedPaneIndex?: number;
  readonly disableMappingFallback?: boolean;
  readonly diffConfig?: DiffConfig;
}

const DEFAULT_IGNORED_ATTR_KEYS = new Set<string>([
  'tensor_name',
  'name',
  'location',
  'loc',
]);

const TRANSFORMED_KINDS = new Set<SyncNavigationMappingKind>([
  'transformed',
  'fused',
  'split',
]);

const ORIGIN_PRIORITY: Record<SyncNavigationMappingOrigin, number> = {
  'manual': 4,
  'converter': 3,
  'heuristic': 2,
  'node_id': 1,
};

function getOriginPriority(
  origin: SyncNavigationMappingOrigin | undefined,
): number {
  return origin ? ORIGIN_PRIORITY[origin] : 4;
}

function getOpOutputIds(node: OpNode): string[] {
  const ids = new Set<string>();
  for (const key of Object.keys(node.outputsMetadata ?? {})) {
    ids.add(key);
  }
  for (const edge of node.outgoingEdges ?? []) {
    if (edge.sourceNodeOutputId != null && edge.sourceNodeOutputId !== '') {
      ids.add(edge.sourceNodeOutputId);
    }
  }
  return [...ids].sort((a, b) =>
    a.localeCompare(b, undefined, {numeric: true}),
  );
}

function getNormalizedOutputSignature(node: OpNode, outputId: string): string {
  const resolved = resolveOutputTensorMetadata(node, outputId);
  const rawDtype = (node.outputsMetadata?.[outputId]?.['dtype'] ?? '').trim();
  const shapeText = resolved.shapeText.trim();
  if (
    shapeText !== '' &&
    rawDtype !== '' &&
    !shapeText.toLowerCase().includes(rawDtype.toLowerCase())
  ) {
    return `${rawDtype} ${shapeText}`;
  }
  return shapeText || rawDtype || '—';
}

function stringifyAttrValue(value: unknown): string {
  if (value == null) {
    return '—';
  }
  if (typeof value === 'string') {
    return value;
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

/**
 * Computes field-level fingerprint differences between two 1:1 matched op nodes.
 *
 * Compares op `label`, input count, output count, per-output normalized
 * `shapeText` + `dtype`, and attributes minus the built-in ignore list
 * (`tensor_name`, `name`, `location`, `loc`, `__*`) and `diff.ignoreAttrKeys`.
 * Excludes `id`, `namespace`, and `style`.
 */
export function diffOpNodes(
  baselineNode: OpNode,
  comparedNode: OpNode,
  diffConfig?: DiffConfig,
): DiffFieldChange[] {
  const changes: DiffFieldChange[] = [];

  if (baselineNode.label !== comparedNode.label) {
    changes.push({
      field: 'op name',
      baselineValue: baselineNode.label,
      comparedValue: comparedNode.label,
    });
  }

  const baseInputCount = baselineNode.incomingEdges?.length ?? 0;
  const compInputCount = comparedNode.incomingEdges?.length ?? 0;
  if (baseInputCount !== compInputCount) {
    changes.push({
      field: 'inputs',
      baselineValue: String(baseInputCount),
      comparedValue: String(compInputCount),
    });
  }

  const baseOutputIds = getOpOutputIds(baselineNode);
  const compOutputIds = getOpOutputIds(comparedNode);
  if (baseOutputIds.length !== compOutputIds.length) {
    changes.push({
      field: 'outputs',
      baselineValue: String(baseOutputIds.length),
      comparedValue: String(compOutputIds.length),
    });
  }

  const allOutputIds = [
    ...new Set<string>([...baseOutputIds, ...compOutputIds]),
  ].sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
  for (const outputId of allOutputIds) {
    const baseSig = getNormalizedOutputSignature(baselineNode, outputId);
    const compSig = getNormalizedOutputSignature(comparedNode, outputId);
    if (baseSig !== compSig) {
      changes.push({
        field: `output[${outputId}]`,
        baselineValue: baseSig,
        comparedValue: compSig,
      });
    }
  }

  const ignoredKeys = new Set<string>(DEFAULT_IGNORED_ATTR_KEYS);
  for (const extra of diffConfig?.ignoreAttrKeys ?? []) {
    ignoredKeys.add(extra);
  }

  const baseAttrs = baselineNode.attrs ?? {};
  const compAttrs = comparedNode.attrs ?? {};
  const attrKeys = [
    ...new Set<string>([...Object.keys(baseAttrs), ...Object.keys(compAttrs)]),
  ].sort();
  for (const key of attrKeys) {
    if (key.startsWith('__') || ignoredKeys.has(key)) {
      continue;
    }
    const baseVal = key in baseAttrs ? stringifyAttrValue(baseAttrs[key]) : '—';
    const compVal = key in compAttrs ? stringifyAttrValue(compAttrs[key]) : '—';
    if (baseVal !== compVal) {
      changes.push({
        field: key,
        baselineValue: baseVal,
        comparedValue: compVal,
      });
    }
  }

  return changes;
}

interface InternalProjectedEntry {
  readonly baselineIds: readonly string[];
  readonly comparedIds: readonly string[];
  readonly kind?: SyncNavigationMappingKind;
  readonly origin?: SyncNavigationMappingOrigin;
  readonly label?: string;
  readonly priority: number;
}

/**
 * Pure main-thread op-node diff derivation between `baseline` and `compared`.
 *
 * - Evaluates visible op nodes only (`isOpNode(n) && !n.hideInLayout`).
 * - Applies origin conflict priority (`manual > converter > heuristic > node_id`)
 *   for Diff State counterpart selection and "matched by" display.
 * - Measures cardinality over node-projected, deduplicated endpoints
 *   (e.g. `A:0 -> B:0` + `A:1 -> B:1` is 1:1, not transformed).
 * - Counts same-ID fallback when `!disableMappingFallback` for unmapped nodes.
 */
export function computeDiffStates(
  baseline: ModelGraph,
  compared: ModelGraph,
  entries: readonly EffectiveMappingEntry[],
  options?: ComputeDiffStatesOptions,
): GraphDiffResult {
  const baselinePaneIndex = options?.baselinePaneIndex ?? 0;
  const comparedPaneIndex = options?.comparedPaneIndex ?? 1;
  const disableMappingFallback = options?.disableMappingFallback === true;
  const diffConfig = options?.diffConfig;

  const baselineOpNodes = new Map<string, OpNode>();
  for (const node of baseline.nodes) {
    if (isOpNode(node) && !node.hideInLayout) {
      baselineOpNodes.set(node.id, node);
    }
  }
  const comparedOpNodes = new Map<string, OpNode>();
  for (const node of compared.nodes) {
    if (isOpNode(node) && !node.hideInLayout) {
      comparedOpNodes.set(node.id, node);
    }
  }

  const explicitlyClaimedBaseline = new Set<string>();
  const explicitlyClaimedCompared = new Set<string>();
  const projectedEntries: InternalProjectedEntry[] = [];

  for (const entry of entries) {
    const rawFromIds = new Set<string>();
    const rawToIds = new Set<string>();
    for (const ep of entry.from) {
      if (ep?.nodeId) {
        rawFromIds.add(ep.nodeId);
        explicitlyClaimedBaseline.add(ep.nodeId);
      }
    }
    for (const ep of entry.to) {
      if (ep?.nodeId) {
        rawToIds.add(ep.nodeId);
        explicitlyClaimedCompared.add(ep.nodeId);
      }
    }

    const presentFromIds = [...rawFromIds].filter((id) =>
      baselineOpNodes.has(id),
    );
    const presentToIds = [...rawToIds].filter((id) => comparedOpNodes.has(id));
    if (presentFromIds.length > 0 && presentToIds.length > 0) {
      projectedEntries.push({
        baselineIds: presentFromIds,
        comparedIds: presentToIds,
        kind: entry.kind,
        origin: entry.origin,
        label: entry.label,
        priority: getOriginPriority(entry.origin),
      });
    }
  }

  // Synthesize MATCH_NODE_ID fallback for unmapped op nodes when enabled.
  if (!disableMappingFallback) {
    for (const bId of baselineOpNodes.keys()) {
      if (
        !explicitlyClaimedBaseline.has(bId) &&
        comparedOpNodes.has(bId) &&
        !explicitlyClaimedCompared.has(bId)
      ) {
        projectedEntries.push({
          baselineIds: [bId],
          comparedIds: [bId],
          origin: 'node_id',
          priority: ORIGIN_PRIORITY['node_id'],
        });
      }
    }
  }

  // Track maximum winning origin priority per baseline and compared node.
  const maxPriorityBaseline = new Map<string, number>();
  const maxPriorityCompared = new Map<string, number>();
  for (const entry of projectedEntries) {
    for (const bId of entry.baselineIds) {
      const prev = maxPriorityBaseline.get(bId) ?? -1;
      if (entry.priority > prev) {
        maxPriorityBaseline.set(bId, entry.priority);
      }
    }
    for (const cId of entry.comparedIds) {
      const prev = maxPriorityCompared.get(cId) ?? -1;
      if (entry.priority > prev) {
        maxPriorityCompared.set(cId, entry.priority);
      }
    }
  }

  // Build deduplicated node-projected adjacency using only entries that win on
  // both endpoints' origin priority tiers.
  const baselineToCompared = new Map<string, Set<string>>();
  const comparedToBaseline = new Map<string, Set<string>>();
  const baselineMeta = new Map<
    string,
    {
      origin?: SyncNavigationMappingOrigin;
      label?: string;
      kinds: Set<SyncNavigationMappingKind>;
    }
  >();
  const comparedMeta = new Map<
    string,
    {
      origin?: SyncNavigationMappingOrigin;
      label?: string;
      kinds: Set<SyncNavigationMappingKind>;
    }
  >();

  const recordMeta = (
    map: Map<
      string,
      {
        origin?: SyncNavigationMappingOrigin;
        label?: string;
        kinds: Set<SyncNavigationMappingKind>;
      }
    >,
    id: string,
    entry: InternalProjectedEntry,
  ) => {
    let meta = map.get(id);
    if (!meta) {
      meta = {
        origin: entry.origin,
        label: entry.label,
        kinds: new Set<SyncNavigationMappingKind>(),
      };
      map.set(id, meta);
    } else {
      if (meta.origin == null && entry.origin != null) {
        meta.origin = entry.origin;
      }
      if (meta.label == null && entry.label != null) {
        meta.label = entry.label;
      }
    }
    if (entry.kind != null) {
      meta.kinds.add(entry.kind);
    }
  };

  // Origin priority is resolved per endpoint before cardinality is measured
  // (TDD: priority applies "when two entries claim the same endpoint"). A
  // lower-priority entry therefore keeps only the endpoints it wins: a 1:N
  // converter entry that loses one target to a manual entry is measured on its
  // surviving targets (possibly 1:1), and a node whose only entry loses on the
  // other side falls back to added/deleted.
  for (const entry of projectedEntries) {
    for (const bId of entry.baselineIds) {
      if (entry.priority !== maxPriorityBaseline.get(bId)) {
        continue;
      }
      for (const cId of entry.comparedIds) {
        if (entry.priority !== maxPriorityCompared.get(cId)) {
          continue;
        }
        let targets = baselineToCompared.get(bId);
        if (!targets) {
          targets = new Set<string>();
          baselineToCompared.set(bId, targets);
        }
        targets.add(cId);

        let sources = comparedToBaseline.get(cId);
        if (!sources) {
          sources = new Set<string>();
          comparedToBaseline.set(cId, sources);
        }
        sources.add(bId);

        recordMeta(baselineMeta, bId, entry);
        recordMeta(comparedMeta, cId, entry);
      }
    }
  }

  // Memoize 1:1 fingerprint checks so baseline and compared share the result.
  const pairChangesCache = new Map<string, DiffFieldChange[]>();
  const getPairChanges = (bId: string, cId: string): DiffFieldChange[] => {
    const key = `${bId}\0${cId}`;
    let cached = pairChangesCache.get(key);
    if (!cached) {
      cached = diffOpNodes(
        baselineOpNodes.get(bId)!,
        comparedOpNodes.get(cId)!,
        diffConfig,
      );
      pairChangesCache.set(key, cached);
    }
    return cached;
  };

  const resolveMatchedState = (
    bId: string,
    cId: string,
    kinds: ReadonlySet<SyncNavigationMappingKind>,
  ): {state: DiffStateKind; fieldChanges: DiffFieldChange[]} => {
    for (const kind of kinds) {
      if (TRANSFORMED_KINDS.has(kind)) {
        return {state: 'transformed', fieldChanges: []};
      }
    }
    const baseTargets = baselineToCompared.get(bId);
    const compSources = comparedToBaseline.get(cId);
    if ((baseTargets?.size ?? 0) !== 1 || (compSources?.size ?? 0) !== 1) {
      return {state: 'transformed', fieldChanges: []};
    }

    const fieldChanges = getPairChanges(bId, cId);
    if (kinds.has('modified')) {
      return {state: 'modified', fieldChanges};
    }
    if (kinds.has('identical')) {
      return {state: 'unchanged', fieldChanges};
    }
    return {
      state: fieldChanges.length > 0 ? 'modified' : 'unchanged',
      fieldChanges,
    };
  };

  const baselineNodes = new Map<string, NodeDiffInfo>();
  const comparedNodes = new Map<string, NodeDiffInfo>();
  let deleted = 0;
  let added = 0;
  let modified = 0;
  let transformed = 0;

  for (const bId of baselineOpNodes.keys()) {
    const targets = baselineToCompared.get(bId);
    const meta = baselineMeta.get(bId);
    if (!targets || targets.size === 0) {
      deleted++;
      baselineNodes.set(bId, {
        nodeId: bId,
        state: 'deleted',
        counterpartNodeIds: [],
        counterpartPaneIndex: comparedPaneIndex,
        origin: meta?.origin,
        label: meta?.label,
        fieldChanges: [],
      });
      continue;
    }

    const counterpartIds = [...targets];
    const kinds = meta?.kinds ?? new Set<SyncNavigationMappingKind>();
    let state: DiffStateKind;
    let fieldChanges: DiffFieldChange[] = [];
    if (counterpartIds.length === 1) {
      const resolved = resolveMatchedState(bId, counterpartIds[0], kinds);
      state = resolved.state;
      fieldChanges = resolved.fieldChanges;
    } else {
      state = 'transformed';
    }

    baselineNodes.set(bId, {
      nodeId: bId,
      state,
      counterpartNodeIds: counterpartIds,
      counterpartPaneIndex: comparedPaneIndex,
      origin: meta?.origin,
      label: meta?.label,
      fieldChanges,
    });
  }

  for (const cId of comparedOpNodes.keys()) {
    const sources = comparedToBaseline.get(cId);
    const meta = comparedMeta.get(cId);
    if (!sources || sources.size === 0) {
      added++;
      comparedNodes.set(cId, {
        nodeId: cId,
        state: 'added',
        counterpartNodeIds: [],
        counterpartPaneIndex: baselinePaneIndex,
        origin: meta?.origin,
        label: meta?.label,
        fieldChanges: [],
      });
      continue;
    }

    const counterpartIds = [...sources];
    const kinds = meta?.kinds ?? new Set<SyncNavigationMappingKind>();
    let state: DiffStateKind;
    let fieldChanges: DiffFieldChange[] = [];
    if (counterpartIds.length === 1) {
      const resolved = resolveMatchedState(counterpartIds[0], cId, kinds);
      state = resolved.state;
      fieldChanges = resolved.fieldChanges;
    } else {
      state = 'transformed';
    }

    if (state === 'modified') {
      modified++;
    } else if (state === 'transformed') {
      transformed++;
    }

    comparedNodes.set(cId, {
      nodeId: cId,
      state,
      counterpartNodeIds: counterpartIds,
      counterpartPaneIndex: baselinePaneIndex,
      origin: meta?.origin,
      label: meta?.label,
      fieldChanges,
    });
  }

  return {
    baselinePaneIndex,
    comparedPaneIndex,
    baselineNodes,
    comparedNodes,
    counts: {
      added,
      deleted,
      modified,
      transformed,
    },
  };
}

interface MemoizedDiffEntry {
  readonly baselineGraph: ModelGraph;
  readonly comparedGraph: ModelGraph;
  readonly mode: SyncNavigationMode;
  readonly mappingRevision: number;
  readonly result: GraphDiffResult;
}

/**
 * Per-visualizer-instance service computing and memoizing op-node Diff States
 * against the Baseline pane (pane 0).
 */
@Injectable()
export class DiffStateService {
  private readonly appService = inject(AppService);
  private readonly syncNavigationService = inject(SyncNavigationService);

  private readonly cache = new Map<string, MemoizedDiffEntry>();

  /**
   * Whether full v2 Diff States are active (at least 2 panes + v2 diff
   * highlights enabled). Pure v1 payloads stay on the legacy deleted/added-only
   * highlight path.
   */
  isActive(): boolean {
    return (
      this.appService.panes().length >= 2 &&
      this.syncNavigationService.isV2DiffStatesEnabled()
    );
  }

  /**
   * Returns the memoized `GraphDiffResult` for the given `paneIndex`.
   *
   * - For a compared pane (`paneIndex > 0`), compares Baseline (`panes[0]`)
   *   against `panes[paneIndex]`.
   * - For the Baseline pane (`paneIndex === 0`), compares Baseline (`panes[0]`)
   *   against the selected compared pane (or `panes[1]`).
   */
  getDiffResultForPane(paneIndex: number): GraphDiffResult | null {
    const panes = this.appService.panes();
    if (panes.length < 2) {
      return null;
    }
    const mode = this.syncNavigationService.mode();
    if (mode === SyncNavigationMode.DISABLED) {
      return null;
    }

    const baselinePaneIndex = 0;
    let comparedPaneIndex: number;
    if (paneIndex > 0 && paneIndex < panes.length) {
      comparedPaneIndex = paneIndex;
    } else {
      const selectedPaneId = this.appService.selectedPaneId();
      const selectedIdx = panes.findIndex((p) => p.id === selectedPaneId);
      comparedPaneIndex = selectedIdx > 0 ? selectedIdx : 1;
    }

    const baselinePane = panes[baselinePaneIndex];
    const comparedPane = panes[comparedPaneIndex];
    const baselineGraph = baselinePane?.modelGraph;
    const comparedGraph = comparedPane?.modelGraph;
    if (!baselineGraph || !comparedGraph) {
      return null;
    }

    const mappingRevision = this.syncNavigationService.mappingRevision();
    const cacheKey = `${baselinePaneIndex}:${baselineGraph.id}|${comparedPaneIndex}:${comparedGraph.id}|${mode}|${mappingRevision}`;
    const cached = this.cache.get(cacheKey);
    if (
      cached &&
      cached.baselineGraph === baselineGraph &&
      cached.comparedGraph === comparedGraph
    ) {
      return cached.result;
    }

    const baselineInfo: PaneBindingInfo = {
      paneIndex: baselinePaneIndex,
      graphId: baselineGraph.id,
      collectionLabel: baselineGraph.collectionLabel ?? '',
    };
    const comparedInfo: PaneBindingInfo = {
      paneIndex: comparedPaneIndex,
      graphId: comparedGraph.id,
      collectionLabel: comparedGraph.collectionLabel ?? '',
    };

    const syncData = this.syncNavigationService.getSyncNavigationData();
    const entries = this.syncNavigationService.getEffectiveEntriesForComparison(
      baselineInfo,
      comparedInfo,
      baselinePaneIndex,
    );
    const result = computeDiffStates(baselineGraph, comparedGraph, entries, {
      baselinePaneIndex,
      comparedPaneIndex,
      disableMappingFallback:
        mode === SyncNavigationMode.MATCH_NODE_ID
          ? false
          : syncData?.disableMappingFallback === true,
      diffConfig: syncData?.diff,
    });

    if (this.cache.size > 32) {
      this.cache.clear();
    }
    this.cache.set(cacheKey, {
      baselineGraph,
      comparedGraph,
      mode,
      mappingRevision,
      result,
    });
    return result;
  }

  /** Returns the node diff map for `paneIndex` (`baselineNodes` for pane 0, `comparedNodes` otherwise). */
  getNodeDiffMapForPane(
    paneIndex: number,
  ): ReadonlyMap<string, NodeDiffInfo> | null {
    const result = this.getDiffResultForPane(paneIndex);
    if (!result) {
      return null;
    }
    return paneIndex === result.baselinePaneIndex
      ? result.baselineNodes
      : result.comparedNodes;
  }

  /** Returns diff details for `nodeId` in `paneId`, or `null` if unavailable. */
  getNodeDiffInfo(paneId: string, nodeId: string): NodeDiffInfo | null {
    const paneIndex = this.appService.getPaneIndexById(paneId);
    if (paneIndex < 0) {
      return null;
    }
    return this.getNodeDiffMapForPane(paneIndex)?.get(nodeId) ?? null;
  }

  /** Returns rolled-up diff summary for a collapsed group node in `paneIndex`. */
  getCollapsedGroupDiffRollup(
    paneIndex: number,
    groupNode: GroupNode,
  ): CollapsedGroupDiffRollup | null {
    if (!this.isActive()) {
      return null;
    }
    const nodeDiffMap = this.getNodeDiffMapForPane(paneIndex);
    if (!nodeDiffMap) {
      return null;
    }
    return computeGroupDiffRollup(
      groupNode.descendantsOpNodeIds ?? [],
      nodeDiffMap,
    );
  }

  /** Returns rolled-up diff summary for a collapsed group node in `paneId`. */
  getCollapsedGroupDiffRollupByPaneId(
    paneId: string,
    groupNode: GroupNode,
  ): CollapsedGroupDiffRollup | null {
    if (!this.isActive()) {
      return null;
    }
    const paneIndex = this.appService.getPaneIndexById(paneId);
    if (paneIndex < 0) {
      return null;
    }
    return this.getCollapsedGroupDiffRollup(paneIndex, groupNode);
  }

  /** Returns aggregate diff counts for the currently active comparison. */
  getActiveDiffCounts(): DiffCounts | null {
    if (!this.isActive()) {
      return null;
    }
    const selectedPaneId = this.appService.selectedPaneId();
    const panes = this.appService.panes();
    const selectedIdx = panes.findIndex((p) => p.id === selectedPaneId);
    const targetPaneIndex = selectedIdx > 0 ? selectedIdx : 1;
    return this.getDiffResultForPane(targetPaneIndex)?.counts ?? null;
  }
}
