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

import {Injectable, inject, signal} from '@angular/core';
import {Subject} from 'rxjs';

import {AppService} from './app_service';
import {
  NavigationSourceInfo,
  SyncNavigationData,
  SyncNavigationEndpoint,
  SyncNavigationGraphMapping,
  SyncNavigationMappingKind,
  SyncNavigationMappingOrigin,
  SyncNavigationMode,
  SyncNavigationSide,
} from './common/sync_navigation';
import {TensorRef, toTensorKey} from './common/tensor_ref';
import {ReadFileResp, SyncNavigationModeChangedEvent} from './common/types';

type OneToManyMapping = Record<string, string[]>;

/** Pane metadata used to bind Mapping v2 `source`/`target` sides. */
export interface PaneBindingInfo {
  readonly paneIndex: number;
  readonly graphId: string;
  readonly collectionLabel: string;
}

/** Information about a user-initiated tensor navigation sync event. */
export interface TensorNavigationSourceInfo {
  readonly paneIndex: number;
  readonly tensor: TensorRef | null;
}

/** Normalized entry oriented from a source side to a target side. */
export interface EffectiveMappingEntry {
  readonly from: readonly SyncNavigationEndpoint[];
  readonly to: readonly SyncNavigationEndpoint[];
  readonly direction: 'both' | 'forward';
  readonly kind?: SyncNavigationMappingKind;
  readonly origin?: SyncNavigationMappingOrigin;
  readonly label?: string;
  /** Internal marker distinguishing normalized v1 entries from v2 entries. */
  readonly isV1: boolean;
}

interface DirectionalLookupIndex {
  // Exact node-level endpoints (`outputId == null`) keyed by `nodeId`.
  readonly nodeToTargets: Map<
    string,
    Array<{
      readonly from: SyncNavigationEndpoint;
      readonly to: SyncNavigationEndpoint;
    }>
  >;
  // Port-level endpoints (`outputId != null`) keyed by `nodeId` (for node fallback).
  readonly portNodeToTargets: Map<
    string,
    Array<{
      readonly from: SyncNavigationEndpoint;
      readonly to: SyncNavigationEndpoint;
    }>
  >;
  // Port-level endpoints keyed by `toTensorKey({graphId: '', nodeId, outputId})`.
  readonly tensorToTargets: Map<
    string,
    Array<{
      readonly from: SyncNavigationEndpoint;
      readonly to: SyncNavigationEndpoint;
    }>
  >;
  // Sibling node IDs on the same side of any entry mentioning `nodeId`.
  readonly sameSideRelated: Map<
    string,
    Array<{
      readonly anchor: SyncNavigationEndpoint;
      readonly sibling: SyncNavigationEndpoint;
    }>
  >;
}

interface IndexedGraphMapping {
  readonly source?: BoundSyncNavigationSide;
  readonly target?: BoundSyncNavigationSide;
  readonly entries: readonly EffectiveMappingEntry[];
  readonly forwardIndex: DirectionalLookupIndex;
  readonly reverseIndex: DirectionalLookupIndex;
  readonly isV1: boolean;
}

/**
 * A mapping side as bound at index time. `matchAnyPane` marks an omitted side
 * whose counterpart side is explicit: it binds to whichever pane the explicit
 * side did not match, instead of falling back to Baseline/non-Baseline.
 */
interface BoundSyncNavigationSide extends SyncNavigationSide {
  readonly matchAnyPane?: boolean;
}

interface ProcessedSyncNavigationData extends SyncNavigationData {
  // Stores the v1 mapping from each node id on the left pane to the mapped
  // node ids on the right pane (exact v1 overwrite semantics).
  leftToRightMapping: OneToManyMapping;

  // Stores the v1 mapping from each node id on the right pane to the mapped
  // node ids on the left pane.
  rightToLeftMapping: OneToManyMapping;

  // Stores the v1 related nodes for the left and right panes, indexed by node id.
  leftRelatedNodes: Record<string, string[]>;
  rightRelatedNodes: Record<string, string[]>;

  // Internal v1 vs v2 flag and normalized indexed mappings.
  isV1: boolean;
  indexedMappings: readonly IndexedGraphMapping[];
  warnedMismatches: Set<string>;
}

function makePortLookupKey(nodeId: string, outputId: string): string {
  return toTensorKey({graphId: '', nodeId, outputId});
}

function createEmptyDirectionalIndex(): DirectionalLookupIndex {
  return {
    nodeToTargets: new Map(),
    portNodeToTargets: new Map(),
    tensorToTargets: new Map(),
    sameSideRelated: new Map(),
  };
}

function pushToMapArray<K, V>(map: Map<K, V[]>, key: K, value: V): void {
  let list = map.get(key);
  if (!list) {
    list = [];
    map.set(key, list);
  }
  list.push(value);
}

function indexDirectionEntries(
  index: DirectionalLookupIndex,
  sourceEndpoints: readonly SyncNavigationEndpoint[],
  targetEndpoints: readonly SyncNavigationEndpoint[],
): void {
  for (const fromEp of sourceEndpoints) {
    if (!fromEp?.nodeId) {
      continue;
    }
    for (const toEp of targetEndpoints) {
      if (!toEp?.nodeId) {
        continue;
      }
      if (fromEp.outputId != null && fromEp.outputId !== '') {
        pushToMapArray(index.portNodeToTargets, fromEp.nodeId, {
          from: fromEp,
          to: toEp,
        });
        pushToMapArray(
          index.tensorToTargets,
          makePortLookupKey(fromEp.nodeId, fromEp.outputId),
          {from: fromEp, to: toEp},
        );
      } else {
        pushToMapArray(index.nodeToTargets, fromEp.nodeId, {
          from: fromEp,
          to: toEp,
        });
      }
    }
    for (const siblingEp of sourceEndpoints) {
      if (!siblingEp?.nodeId) {
        continue;
      }
      pushToMapArray(index.sameSideRelated, fromEp.nodeId, {
        anchor: fromEp,
        sibling: siblingEp,
      });
    }
  }
}

function buildIndexedGraphMapping(
  mapping: SyncNavigationGraphMapping,
  isV1: boolean,
): IndexedGraphMapping {
  const forwardIndex = createEmptyDirectionalIndex();
  const reverseIndex = createEmptyDirectionalIndex();
  const entries: EffectiveMappingEntry[] = [];

  for (const rawEntry of mapping.entries ?? []) {
    const from = Array.isArray(rawEntry.from) ? rawEntry.from : [];
    const to = Array.isArray(rawEntry.to) ? rawEntry.to : [];
    const direction = rawEntry.direction === 'forward' ? 'forward' : 'both';
    const normalized: EffectiveMappingEntry = {
      from,
      to,
      direction,
      kind: rawEntry.kind,
      origin: rawEntry.origin,
      label: rawEntry.label,
      isV1,
    };
    entries.push(normalized);
    indexDirectionEntries(forwardIndex, from, to);
    if (direction !== 'forward') {
      indexDirectionEntries(reverseIndex, to, from);
    }
  }

  const sourceExplicit = isExplicitSide(mapping.source);
  const targetExplicit = isExplicitSide(mapping.target);
  return {
    source:
      !sourceExplicit && targetExplicit
        ? {...mapping.source, matchAnyPane: true}
        : mapping.source,
    target:
      !targetExplicit && sourceExplicit
        ? {...mapping.target, matchAnyPane: true}
        : mapping.target,
    entries,
    forwardIndex,
    reverseIndex,
    isV1,
  };
}

function isExplicitSide(side: SyncNavigationSide | undefined): boolean {
  return (
    (side?.graphId != null && side.graphId !== '') ||
    (side?.collection != null && side.collection !== '')
  );
}

function sideMatchesPane(
  side: BoundSyncNavigationSide | undefined,
  pane: PaneBindingInfo,
  isSourceRole: boolean,
  baselinePaneIndex: number,
): boolean {
  // Callers always pair the two sides with two different panes, so an omitted
  // side bound against an explicit counterpart matches the remaining pane.
  if (side?.matchAnyPane) {
    return true;
  }
  const hasExplicitGraph = side?.graphId != null && side.graphId !== '';
  const hasExplicitCollection =
    side?.collection != null && side.collection !== '';
  if (!hasExplicitGraph && !hasExplicitCollection) {
    return isSourceRole
      ? pane.paneIndex === baselinePaneIndex
      : pane.paneIndex !== baselinePaneIndex;
  }
  if (hasExplicitGraph && pane.graphId !== side!.graphId) {
    return false;
  }
  if (hasExplicitCollection && pane.collectionLabel !== side!.collection) {
    return false;
  }
  return true;
}

function endpointMatchesPane(
  ep: SyncNavigationEndpoint,
  pane: PaneBindingInfo,
  warnedMismatches: Set<string>,
): boolean {
  const graphMismatch =
    ep.graphId != null &&
    ep.graphId !== '' &&
    pane.graphId !== '' &&
    ep.graphId !== pane.graphId;
  const collectionMismatch =
    ep.collection != null &&
    ep.collection !== '' &&
    pane.collectionLabel !== '' &&
    ep.collection !== pane.collectionLabel;

  if (!graphMismatch && !collectionMismatch) {
    return true;
  }

  const warnKey = `${ep.collection ?? ''}\0${ep.graphId ?? ''}\0${ep.nodeId}\0${ep.outputId ?? ''}\0${pane.collectionLabel}\0${pane.graphId}`;
  if (!warnedMismatches.has(warnKey)) {
    warnedMismatches.add(warnKey);
    console.warn(
      `[Model Explorer] Skipping SyncNavigation endpoint "${ep.nodeId}${ep.outputId != null ? `:${ep.outputId}` : ''}" ` +
        `(graphId=${ep.graphId ?? '*'}, collection=${ep.collection ?? '*'}) ` +
        `because it does not match bound pane graph ` +
        `(graphId=${pane.graphId || '*'}, collection=${pane.collectionLabel || '*'}).`,
    );
  }
  return false;
}

/** A service for split pane sync navigation related tasks. */
@Injectable()
export class SyncNavigationService {
  private readonly appService = inject(AppService, {optional: true});

  readonly mode = signal<SyncNavigationMode>(SyncNavigationMode.DISABLED);
  readonly navigationSourceChanged$ = new Subject<NavigationSourceInfo>();
  readonly tensorNavigationSourceChanged$ =
    new Subject<TensorNavigationSourceInfo>();
  readonly loadingFromCns = signal<boolean>(false);
  readonly matchNodeIdHighlightDiffs = signal<boolean>(false);
  readonly mappingRevision = signal<number>(0);

  // Used for notifying mode change to other components.
  readonly syncNavigationModeChanged$ =
    new Subject<SyncNavigationModeChangedEvent>();

  // {} means showing the message, and undefined means hiding the message.
  readonly showNoMappedNodeMessageTrigger$ = new Subject<{} | undefined>();

  readonly savedProcessedSyncNavigationData = signal<
    Record<string, ProcessedSyncNavigationData>
  >({});

  updateNavigationSource(info: NavigationSourceInfo) {
    if (this.mode() === SyncNavigationMode.DISABLED) {
      return;
    }
    this.navigationSourceChanged$.next(info);
  }

  updateTensorNavigationSource(info: TensorNavigationSourceInfo) {
    if (this.mode() === SyncNavigationMode.DISABLED) {
      return;
    }
    this.tensorNavigationSourceChanged$.next(info);
  }

  updateSyncNavigationData(mode: SyncNavigationMode, data: SyncNavigationData) {
    const hasV2Mappings = Array.isArray(data.mappings);
    const processedData: ProcessedSyncNavigationData = {
      ...data,
      leftToRightMapping: {},
      rightToLeftMapping: {},
      leftRelatedNodes: {},
      rightRelatedNodes: {},
      isV1: !hasV2Mappings,
      indexedMappings: [],
      warnedMismatches: new Set<string>(),
    };

    // Precedence: mappings (v2) > mappingEntries (v1) > mapping (v1).
    if (hasV2Mappings) {
      if (data.version !== 2) {
        console.warn(
          '[Model Explorer] SyncNavigationData has `mappings` without ' +
            '`version: 2`; v2 navigation and tensor glyphs apply, but Diff ' +
            'States stay off until `version: 2` is set.',
        );
      }
      processedData.indexedMappings = (data.mappings ?? []).map((mapping) =>
        buildIndexedGraphMapping(mapping, /* isV1= */ false),
      );
    } else if (data.mappingEntries) {
      const normalizedEntries = [];
      for (const entry of data.mappingEntries) {
        for (const leftNodeId of entry.leftNodeIds) {
          processedData.leftToRightMapping[leftNodeId] = entry.rightNodeIds;
          processedData.leftRelatedNodes[leftNodeId] = entry.leftNodeIds;
        }
        for (const rightNodeId of entry.rightNodeIds) {
          processedData.rightToLeftMapping[rightNodeId] = entry.leftNodeIds;
          processedData.rightRelatedNodes[rightNodeId] = entry.rightNodeIds;
        }
        normalizedEntries.push({
          from: entry.leftNodeIds.map((nodeId) => ({nodeId})),
          to: entry.rightNodeIds.map((nodeId) => ({nodeId})),
          direction: 'both' as const,
        });
      }
      processedData.indexedMappings = [
        buildIndexedGraphMapping(
          {entries: normalizedEntries},
          /* isV1= */ true,
        ),
      ];
    } else if (data.mapping) {
      const normalizedEntries = [];
      for (const key of Object.keys(data.mapping)) {
        const mappedNodeId = data.mapping[key];
        processedData.leftToRightMapping[key] = [mappedNodeId];
        processedData.rightToLeftMapping[mappedNodeId] = [key];
        processedData.leftRelatedNodes[key] = [key];
        processedData.rightRelatedNodes[mappedNodeId] = [mappedNodeId];
        normalizedEntries.push({
          from: [{nodeId: key}],
          to: [{nodeId: mappedNodeId}],
          direction: 'both' as const,
        });
      }
      processedData.indexedMappings = [
        buildIndexedGraphMapping(
          {entries: normalizedEntries},
          /* isV1= */ true,
        ),
      ];
    }

    // Save it and bump mapping revision for diff memoization.
    this.savedProcessedSyncNavigationData.update((prev) => {
      return {...prev, [mode]: processedData};
    });
    this.mappingRevision.update((rev) => rev + 1);
  }

  getMappedNodeIds(
    paneIndex: number,
    nodeId: string,
    targetPaneIndex?: number,
  ): string[] {
    const mode = this.mode();
    const curSyncNavigationData: ProcessedSyncNavigationData | undefined =
      this.savedProcessedSyncNavigationData()[mode];

    switch (mode) {
      case SyncNavigationMode.MATCH_NODE_ID: {
        return [nodeId];
      }
      case SyncNavigationMode.VISUALIZER_CONFIG:
      case SyncNavigationMode.UPLOAD_MAPPING_FROM_COMPUTER:
      case SyncNavigationMode.LOAD_MAPPING_FROM_CNS: {
        if (!curSyncNavigationData) {
          return [nodeId];
        }
        if (curSyncNavigationData.isV1) {
          // Preserve exact v1 lookup & fallback behavior.
          const leftToRightMapping =
            curSyncNavigationData.leftToRightMapping ?? {};
          const rightToLeftMapping =
            curSyncNavigationData.rightToLeftMapping ?? {};
          const targetMapping =
            paneIndex === 0 ? leftToRightMapping : rightToLeftMapping;
          const mappedNodeIds = targetMapping[nodeId] ?? [];
          if (mappedNodeIds.length > 0) {
            return mappedNodeIds;
          }
          return curSyncNavigationData.disableMappingFallback ? [] : [nodeId];
        }

        const resolvedTargetPaneIndex =
          targetPaneIndex ?? this.getDefaultTargetPaneIndex(paneIndex);
        const sourcePane = this.getPaneBindingInfo(paneIndex);
        const targetPane = this.getPaneBindingInfo(resolvedTargetPaneIndex);
        const boundDirections = this.getBoundDirections(
          curSyncNavigationData,
          sourcePane,
          targetPane,
        );

        // Step 2: Node-level mapped endpoints (union across all matching entries).
        const nodeResults = new Set<string>();
        for (const dirIndex of boundDirections) {
          const pairs = dirIndex.nodeToTargets.get(nodeId) ?? [];
          for (const {from, to} of pairs) {
            if (
              endpointMatchesPane(
                from,
                sourcePane,
                curSyncNavigationData.warnedMismatches,
              ) &&
              endpointMatchesPane(
                to,
                targetPane,
                curSyncNavigationData.warnedMismatches,
              )
            ) {
              nodeResults.add(to.nodeId);
            }
          }
        }
        if (nodeResults.size > 0) {
          return [...nodeResults];
        }

        // Step 3: Port-level fallback (a port mapping implies node correspondence).
        const portResults = new Set<string>();
        for (const dirIndex of boundDirections) {
          const pairs = dirIndex.portNodeToTargets.get(nodeId) ?? [];
          for (const {from, to} of pairs) {
            if (
              endpointMatchesPane(
                from,
                sourcePane,
                curSyncNavigationData.warnedMismatches,
              ) &&
              endpointMatchesPane(
                to,
                targetPane,
                curSyncNavigationData.warnedMismatches,
              )
            ) {
              portResults.add(to.nodeId);
            }
          }
        }
        if (portResults.size > 0) {
          return [...portResults];
        }

        // Step 5: MATCH_NODE_ID fallback when enabled.
        return curSyncNavigationData.disableMappingFallback ? [] : [nodeId];
      }
      default:
        return [nodeId];
    }
  }

  getRelatedNodeIdsFromTheSameSide(
    paneIndex: number,
    nodeId: string,
    targetPaneIndex?: number,
  ): string[] {
    const mode = this.mode();
    const curSyncNavigationData: ProcessedSyncNavigationData | undefined =
      this.savedProcessedSyncNavigationData()[mode];

    switch (mode) {
      case SyncNavigationMode.MATCH_NODE_ID: {
        return [nodeId];
      }
      case SyncNavigationMode.VISUALIZER_CONFIG:
      case SyncNavigationMode.UPLOAD_MAPPING_FROM_COMPUTER:
      case SyncNavigationMode.LOAD_MAPPING_FROM_CNS: {
        if (!curSyncNavigationData) {
          return [];
        }
        if (curSyncNavigationData.isV1) {
          return paneIndex === 0
            ? (curSyncNavigationData.leftRelatedNodes[nodeId] ?? [])
            : (curSyncNavigationData.rightRelatedNodes[nodeId] ?? []);
        }

        const sourcePane = this.getPaneBindingInfo(paneIndex);
        const related = new Set<string>();
        const targetPaneIndices =
          targetPaneIndex != null
            ? [targetPaneIndex]
            : this.getOtherPaneIndices(paneIndex);
        for (const otherIdx of targetPaneIndices) {
          const targetPane = this.getPaneBindingInfo(otherIdx);
          const boundDirections = this.getBoundDirections(
            curSyncNavigationData,
            sourcePane,
            targetPane,
          );
          for (const dirIndex of boundDirections) {
            const items = dirIndex.sameSideRelated.get(nodeId) ?? [];
            for (const {anchor, sibling} of items) {
              if (
                endpointMatchesPane(
                  anchor,
                  sourcePane,
                  curSyncNavigationData.warnedMismatches,
                ) &&
                endpointMatchesPane(
                  sibling,
                  sourcePane,
                  curSyncNavigationData.warnedMismatches,
                )
              ) {
                related.add(sibling.nodeId);
              }
            }
          }
        }
        return [...related];
      }
      default:
        return [nodeId];
    }
  }

  /**
   * Resolves mapped target endpoints for a selected output tensor in
   * `sourcePaneIndex` toward `targetPaneIndex` (Resolution Step 4 + fallback).
   */
  getMappedTensorEndpoints(
    sourcePaneIndex: number,
    tensor: TensorRef,
    targetPaneIndex: number,
  ): SyncNavigationEndpoint[] {
    const mode = this.mode();
    if (mode === SyncNavigationMode.DISABLED) {
      return [];
    }
    if (mode === SyncNavigationMode.MATCH_NODE_ID) {
      return [{nodeId: tensor.nodeId, outputId: tensor.outputId}];
    }

    const curData = this.savedProcessedSyncNavigationData()[mode];
    if (!curData) {
      return [{nodeId: tensor.nodeId, outputId: tensor.outputId}];
    }
    if (curData.isV1) {
      return this.getMappedNodeIds(
        sourcePaneIndex,
        tensor.nodeId,
        targetPaneIndex,
      ).map((nodeId) => ({nodeId}));
    }

    const sourcePane = this.getPaneBindingInfo(sourcePaneIndex);
    const targetPane = this.getPaneBindingInfo(targetPaneIndex);
    const boundDirections = this.getBoundDirections(
      curData,
      sourcePane,
      targetPane,
    );

    const seen = new Set<string>();
    const results: SyncNavigationEndpoint[] = [];
    const addEndpoint = (ep: SyncNavigationEndpoint) => {
      const key = `${ep.nodeId}\0${ep.outputId ?? ''}`;
      if (!seen.has(key)) {
        seen.add(key);
        results.push(ep);
      }
    };

    // Step 4a: Exact tensor/port mapping lookup.
    const lookupKey = makePortLookupKey(tensor.nodeId, tensor.outputId);
    for (const dirIndex of boundDirections) {
      const pairs = dirIndex.tensorToTargets.get(lookupKey) ?? [];
      for (const {from, to} of pairs) {
        if (
          endpointMatchesPane(from, sourcePane, curData.warnedMismatches) &&
          endpointMatchesPane(to, targetPane, curData.warnedMismatches)
        ) {
          addEndpoint(to);
        }
      }
    }
    if (results.length > 0) {
      return results;
    }

    // Step 4b: Fall back to node-level entries for the tensor's producer node.
    for (const dirIndex of boundDirections) {
      const pairs = dirIndex.nodeToTargets.get(tensor.nodeId) ?? [];
      for (const {from, to} of pairs) {
        if (
          endpointMatchesPane(from, sourcePane, curData.warnedMismatches) &&
          endpointMatchesPane(to, targetPane, curData.warnedMismatches)
        ) {
          addEndpoint(to);
        }
      }
    }
    if (results.length > 0) {
      return results;
    }

    // Step 5: Fallback to same nodeId + outputId when enabled.
    return curData.disableMappingFallback
      ? []
      : [{nodeId: tensor.nodeId, outputId: tensor.outputId}];
  }

  /**
   * Returns all validated mapping entries bound between `baselinePane` and
   * `comparedPane`, oriented `baseline -> compared`, for `DiffStateService`.
   */
  getEffectiveEntriesForComparison(
    baselinePane: PaneBindingInfo,
    comparedPane: PaneBindingInfo,
    baselinePaneIndex = 0,
  ): readonly EffectiveMappingEntry[] {
    const mode = this.mode();
    if (
      mode === SyncNavigationMode.DISABLED ||
      mode === SyncNavigationMode.MATCH_NODE_ID
    ) {
      return [];
    }
    const curData = this.savedProcessedSyncNavigationData()[mode];
    if (!curData) {
      return [];
    }

    const result: EffectiveMappingEntry[] = [];
    for (const mapping of curData.indexedMappings) {
      const forwardMatch =
        sideMatchesPane(
          mapping.source,
          baselinePane,
          /* isSourceRole= */ true,
          baselinePaneIndex,
        ) &&
        sideMatchesPane(
          mapping.target,
          comparedPane,
          /* isSourceRole= */ false,
          baselinePaneIndex,
        );
      if (forwardMatch) {
        for (const entry of mapping.entries) {
          const validFrom = entry.from.filter((ep) =>
            endpointMatchesPane(ep, baselinePane, curData.warnedMismatches),
          );
          const validTo = entry.to.filter((ep) =>
            endpointMatchesPane(ep, comparedPane, curData.warnedMismatches),
          );
          if (validFrom.length > 0 || validTo.length > 0) {
            result.push({
              ...entry,
              from: validFrom,
              to: validTo,
            });
          }
        }
        continue;
      }

      const reverseMatch =
        sideMatchesPane(
          mapping.source,
          comparedPane,
          /* isSourceRole= */ true,
          baselinePaneIndex,
        ) &&
        sideMatchesPane(
          mapping.target,
          baselinePane,
          /* isSourceRole= */ false,
          baselinePaneIndex,
        );
      if (reverseMatch) {
        for (const entry of mapping.entries) {
          if (entry.direction === 'forward') {
            continue;
          }
          const validFrom = entry.to.filter((ep) =>
            endpointMatchesPane(ep, baselinePane, curData.warnedMismatches),
          );
          const validTo = entry.from.filter((ep) =>
            endpointMatchesPane(ep, comparedPane, curData.warnedMismatches),
          );
          if (validFrom.length > 0 || validTo.length > 0) {
            result.push({
              ...entry,
              from: validFrom,
              to: validTo,
            });
          }
        }
      }
    }
    return result;
  }

  getSyncNavigationData(): SyncNavigationData | undefined {
    const mode = this.mode();
    return this.savedProcessedSyncNavigationData()[mode];
  }

  getShowDiffHighlightsInMatchNodeIdMode(): boolean {
    return (
      this.mode() === SyncNavigationMode.MATCH_NODE_ID &&
      this.matchNodeIdHighlightDiffs()
    );
  }

  /** Whether the active sync mode carries a Mapping v2 (`version: 2`) payload. */
  isV2DataActive(): boolean {
    const mode = this.mode();
    if (mode === SyncNavigationMode.DISABLED) {
      return false;
    }
    return this.savedProcessedSyncNavigationData()[mode]?.version === 2;
  }

  /**
   * Whether full v2 Diff States (modified, transformed, summary chip, InfoPanel
   * Differences, diff legend rows) are enabled. Pure v1 payloads (`mapping`,
   * `mappingEntries`, `MATCH_NODE_ID` without `version: 2`) stay on the legacy
   * deleted/added-only path; `{version: 2, mappings: [], showDiffHighlights: true}`
   * opts into full Diff States on node-ID matching.
   */
  isV2DiffStatesEnabled(): boolean {
    return this.isV2DataActive() && this.isDiffHighlightsEnabled();
  }

  /** Whether diff highlights (v1 or v2) are currently enabled for the active sync mode. */
  isDiffHighlightsEnabled(): boolean {
    const mode = this.mode();
    if (mode === SyncNavigationMode.DISABLED) {
      return false;
    }
    const data = this.savedProcessedSyncNavigationData()[mode];
    return (
      data?.showDiffHighlights === true ||
      this.getShowDiffHighlightsInMatchNodeIdMode()
    );
  }

  /**
   * Returns the set of mapped output tensor keys (plus their `TensorRef`s) for
   * `paneIndex` when an active Mapping v2 has tensor endpoints bound for this
   * pane, or `null` when no v2 tensor mapping is active for this pane.
   *
   * Used by `WebglRendererEdgeTensorsService` for the Core default mapped vs.
   * unmapped glyph (`filled` vs. `hollow`, with host `glyphVariant` winning).
   */
  getMappedTensorRefsForPane(
    paneIndex: number,
    graphId: string,
  ): ReadonlyMap<string, TensorRef> | null {
    // Mapped/unmapped glyphs follow the `mappings` (v2) payload shape, while
    // Diff States additionally require `version: 2` (`isV2DataActive()`).
    const mode = this.mode();
    if (mode === SyncNavigationMode.DISABLED) {
      return null;
    }
    const curData = this.savedProcessedSyncNavigationData()[mode];
    if (!curData || curData.isV1) {
      return null;
    }

    const sourcePane = this.getPaneBindingInfo(paneIndex);
    const otherIndices = this.getOtherPaneIndices(paneIndex);
    const mappedRefs = new Map<string, TensorRef>();
    let hasBoundTensorMapping = false;

    for (const otherIdx of otherIndices) {
      const targetPane = this.getPaneBindingInfo(otherIdx);
      const boundDirections = this.getBoundDirections(
        curData,
        sourcePane,
        targetPane,
      );
      for (const dirIndex of boundDirections) {
        if (dirIndex.tensorToTargets.size === 0) {
          continue;
        }
        for (const pairs of dirIndex.tensorToTargets.values()) {
          for (const {from, to} of pairs) {
            if (
              from.outputId != null &&
              from.outputId !== '' &&
              endpointMatchesPane(from, sourcePane, curData.warnedMismatches) &&
              endpointMatchesPane(to, targetPane, curData.warnedMismatches)
            ) {
              hasBoundTensorMapping = true;
              const ref: TensorRef = {
                graphId,
                nodeId: from.nodeId,
                outputId: from.outputId,
              };
              mappedRefs.set(toTensorKey(ref), ref);
            }
          }
        }
      }
    }

    return hasBoundTensorMapping ? mappedRefs : null;
  }

  /** Returns the default Baseline-relative target pane index for `sourcePaneIndex`. */
  getDefaultTargetPaneIndex(
    sourcePaneIndex: number,
    baselinePaneIndex = 0,
  ): number {
    if (sourcePaneIndex !== baselinePaneIndex) {
      return baselinePaneIndex;
    }
    return this.getOtherPaneIndices(sourcePaneIndex)[0] ?? baselinePaneIndex;
  }

  async loadFromCns(path: string): Promise<string> {
    // Call API to read file content.
    this.loadingFromCns.set(true);
    const url = `/read_file?path=${path}`;
    const resp = await fetch(url);
    if (!resp.ok) {
      this.loadingFromCns.set(false);
      return `Failed to load JSON file "${path}"`;
    }

    // Parse response.
    const json = JSON.parse(
      (await resp.text()).replace(")]}'\n", ''),
    ) as ReadFileResp;

    const error = this.processJsonData(
      json.content,
      SyncNavigationMode.LOAD_MAPPING_FROM_CNS,
    );

    this.loadingFromCns.set(false);

    return error;
  }

  async loadSyncNavigationDataFromEvent(event: SyncNavigationModeChangedEvent) {

    // Set mode.
    this.mode.set(event.mode);
  }

  processJsonData(str: string, mode: SyncNavigationMode): string {
    try {
      const data = JSON.parse(str) as SyncNavigationData;
      this.updateSyncNavigationData(mode, data);
    } catch (e) {
      return `Failed to parse JSON file. ${e}`;
    }
    return '';
  }

  setShowNoMappedNodeMessage(show: boolean) {
    this.showNoMappedNodeMessageTrigger$.next(show ? {} : undefined);
  }

  private getPaneBindingInfo(paneIndex: number): PaneBindingInfo {
    const pane = this.appService?.panes()[paneIndex];
    const graph =
      pane?.modelGraph ??
      (pane ? this.appService?.getGraphByPaneId(pane.id) : undefined);
    return {
      paneIndex,
      graphId: graph?.id ?? '',
      collectionLabel: graph?.collectionLabel ?? '',
    };
  }

  private getOtherPaneIndices(paneIndex: number): number[] {
    const paneCount = this.appService?.panes().length ?? 2;
    const indices: number[] = [];
    for (let i = 0; i < Math.max(paneCount, 2); i++) {
      if (i !== paneIndex) {
        indices.push(i);
      }
    }
    return indices;
  }

  private getBoundDirections(
    data: ProcessedSyncNavigationData,
    sourcePane: PaneBindingInfo,
    targetPane: PaneBindingInfo,
    baselinePaneIndex = 0,
  ): DirectionalLookupIndex[] {
    const indices: DirectionalLookupIndex[] = [];
    for (const mapping of data.indexedMappings) {
      const forwardMatch =
        sideMatchesPane(
          mapping.source,
          sourcePane,
          /* isSourceRole= */ true,
          baselinePaneIndex,
        ) &&
        sideMatchesPane(
          mapping.target,
          targetPane,
          /* isSourceRole= */ false,
          baselinePaneIndex,
        );
      const reverseMatch =
        sideMatchesPane(
          mapping.source,
          targetPane,
          /* isSourceRole= */ true,
          baselinePaneIndex,
        ) &&
        sideMatchesPane(
          mapping.target,
          sourcePane,
          /* isSourceRole= */ false,
          baselinePaneIndex,
        );
      if (forwardMatch && reverseMatch) {
        if (sourcePane.paneIndex === baselinePaneIndex) {
          indices.push(mapping.forwardIndex);
        } else if (targetPane.paneIndex === baselinePaneIndex) {
          indices.push(mapping.reverseIndex);
        } else {
          indices.push(mapping.forwardIndex, mapping.reverseIndex);
        }
      } else if (forwardMatch) {
        indices.push(mapping.forwardIndex);
      } else if (reverseMatch) {
        indices.push(mapping.reverseIndex);
      }
    }
    return indices;
  }
}
