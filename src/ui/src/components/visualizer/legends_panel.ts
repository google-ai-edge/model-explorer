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

import {CommonModule} from '@angular/common';
import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  computed,
  effect,
  inject,
  Input,
  Signal,
  signal,
  viewChildren,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';
import {MatTooltipModule} from '@angular/material/tooltip';

import {AppService} from './app_service';
import {CustomLegendItem, ShowOnEdgeItemType} from './common/types';
import {DiffStateService} from './diff_state_service';
import {SyncNavigationService} from './sync_navigation_service';

/**
 * The panel that shows the lengends.
 */
@Component({
  standalone: true,
  selector: 'legends-panel',
  imports: [CommonModule, MatIconModule, MatTooltipModule],
  templateUrl: './legends_panel.ng.html',
  styleUrls: ['./legends_panel.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LegendsPanel {
  @Input({required: true}) paneId!: string;
  readonly legendItems = viewChildren('item');

  showSelectedNodeKey = false;
  isSelectedNodeGroup = false;
  hasArtificialLayers = false;

  protected showPanel = signal<boolean>(true);
  protected showDivider = signal<boolean>(true);
  readonly diffLegendCollapsed = signal<boolean>(false);

  private readonly diffStateService = inject(DiffStateService, {
    optional: true,
  });
  private readonly syncNavigationService = inject(SyncNavigationService, {
    optional: true,
  });

  readonly showDiffLegends: Signal<boolean>;
  readonly showMappedTensorLegends: Signal<boolean>;

  constructor(
    private readonly appService: AppService,
    private readonly changeDetectorRef: ChangeDetectorRef,
  ) {
    this.showDiffLegends = computed<boolean>(() => {
      this.syncNavigationService?.mode();
      this.syncNavigationService?.mappingRevision();
      this.syncNavigationService?.matchNodeIdHighlightDiffs();
      this.appService.panes();
      return this.diffStateService?.isActive() === true;
    });
    this.showMappedTensorLegends = computed<boolean>(() => {
      const panes = this.appService.panes();
      this.syncNavigationService?.mode();
      this.syncNavigationService?.mappingRevision();
      const paneIndex = panes.findIndex((p) => p.id === this.paneId);
      const pane = paneIndex >= 0 ? panes[paneIndex] : undefined;
      const showOnEdgeItem =
        this.appService.getShowOnEdgeItem(this.paneId, this.paneId) ??
        this.appService.getSavedShowOnEdgeItem();
      if (
        showOnEdgeItem?.type !== ShowOnEdgeItemType.TENSOR_BADGES ||
        !pane?.modelGraph?.id
      ) {
        return false;
      }
      const mapped = this.syncNavigationService?.getMappedTensorRefsForPane(
        paneIndex,
        pane.modelGraph.id,
      );
      return mapped != null && mapped.size > 0;
    });
    effect(() => {
      const pane = this.appService.getPaneById(this.paneId);
      if (!pane) {
        return;
      }

      this.hasArtificialLayers = pane.hasArtificialLayers === true;
      const selectedNodeInfo = pane.selectedNodeInfo;
      if (!selectedNodeInfo) {
        this.showSelectedNodeKey = false;
        this.changeDetectorRef.markForCheck();
        return;
      }

      this.showSelectedNodeKey = selectedNodeInfo.nodeId !== '';
      this.isSelectedNodeGroup = selectedNodeInfo.isGroupNode;
      this.changeDetectorRef.markForCheck();
    });

    effect(() => {
      const legendItems = this.legendItems();
      const hasDiffLegends = this.showDiffLegends();
      this.showDivider.set(legendItems.length > 0);
      this.showPanel.set(
        legendItems.length > 0 || !this.hideShortcuts || hasDiffLegends,
      );
    });
  }

  get opLabel(): string {
    return this.appService.config()?.legendConfig?.renameOpTo ?? 'Op';
  }

  get layerLabel(): string {
    return this.appService.config()?.legendConfig?.renameLayerTo ?? 'Layer';
  }

  get inputsLabel(): string {
    return this.appService.config()?.legendConfig?.renameInputsTo ?? 'Inputs';
  }

  get outputsLabel(): string {
    return this.appService.config()?.legendConfig?.renameOutputsTo ?? 'Outputs';
  }

  get selectedItemLabel(): string {
    const config = this.appService.config();
    if (this.isSelectedNodeGroup) {
      return `Selected ${config?.legendConfig?.renameLayerTo ?? 'layer'}`;
    } else {
      return `Selected ${config?.legendConfig?.renameOpTo ?? 'op'}`;
    }
  }

  get identicalLayerLabel(): string {
    return `Identical ${this.appService.config()?.legendConfig?.renameLayerTo ?? 'layer'} (if any)`;
  }

  get hideOp(): boolean {
    return this.appService.config()?.legendConfig?.hideOp ?? false;
  }

  get hideLayer(): boolean {
    return this.appService.config()?.legendConfig?.hideLayer ?? false;
  }

  get hideArtificialLayers(): boolean {
    return (
      this.appService.config()?.legendConfig?.hideArtificialLayers ?? false
    );
  }

  get hideSelectedOp(): boolean {
    return this.appService.config()?.legendConfig?.hideSelectedOp ?? false;
  }

  get hideSelectedLayer(): boolean {
    return this.appService.config()?.legendConfig?.hideSelectedLayer ?? false;
  }

  get hideIdenticalLayers(): boolean {
    return this.appService.config()?.legendConfig?.hideIdenticalLayers ?? false;
  }

  get hideInputs(): boolean {
    return this.appService.config()?.legendConfig?.hideInputs ?? false;
  }

  get hideOutputs(): boolean {
    return this.appService.config()?.legendConfig?.hideOutputs ?? false;
  }

  get hideShortcuts(): boolean {
    return this.appService.config()?.legendConfig?.hideShortcuts ?? false;
  }

  get customLegendItems(): CustomLegendItem[] {
    return this.appService.config()?.legendConfig?.customLegendItems ?? [];
  }

  toggleDiffLegendCollapsed(): void {
    this.diffLegendCollapsed.update((collapsed) => !collapsed);
  }

  get diffAddedBorderColor(): string {
    return (
      this.syncNavigationService?.getSyncNavigationData()
        ?.newNodesBorderColor ?? 'var(--me-diff-added-color)'
    );
  }

  get diffDeletedBorderColor(): string {
    return (
      this.syncNavigationService?.getSyncNavigationData()
        ?.deletedNodesBorderColor ?? 'var(--me-diff-deleted-color)'
    );
  }
}
