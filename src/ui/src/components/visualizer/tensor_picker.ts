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

import {CommonModule, DOCUMENT} from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  linkedSignal,
  output,
  viewChild,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';
import {TensorRef} from './common/tensor_ref';

let nextTensorPickerInstanceId = 0;

/** Display row model rendered inside `#tensor-picker`. */
export interface TensorPickerRow {
  readonly ref: TensorRef;
  readonly key: string;
  readonly displayLabel: string;
  readonly shapeText: string;
  readonly badgeText?: string;
  readonly badgeBgColor?: string;
  readonly badgeTextColor?: string;
  readonly statusText?: string;
  /** Material icon ligature rendered only in DOM picker rows (never WebGL). */
  readonly actionIcon?: string;
  readonly glyphVariant: 'none' | 'hollow' | 'filled';
  /**
   * Fill color for 'filled' glyphs: the decoration's non-default
   * badgeTextColor, else outlineColor.
   */
  readonly glyphColor?: string;
  readonly disabled: boolean;
  readonly selected: boolean;
}

/**
 * Accessible Shadow-DOM-friendly `#tensor-picker` listbox popover for choosing
 * an individual tensor from a multi-tensor edge bundle.
 */
@Component({
  standalone: true,
  selector: 'tensor-picker',
  imports: [CommonModule, MatIconModule],
  templateUrl: './tensor_picker.ng.html',
  styleUrls: ['./tensor_picker.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TensorPicker {
  readonly open = input<boolean>(false);
  readonly left = input<number>(0);
  readonly top = input<number>(0);
  readonly heading = input<string>('');
  readonly rows = input<readonly TensorPickerRow[]>([]);

  readonly hasAnyGlyph = computed(() =>
    this.rows().some((r) => r.glyphVariant !== 'none'),
  );
  readonly hasAnyActionIcon = computed(() =>
    this.rows().some((r) => Boolean(r.actionIcon)),
  );

  readonly rowSelected = output<TensorPickerRow>();
  readonly rowHovered = output<TensorPickerRow | null>();
  readonly dismissed = output<'escape' | 'outside'>();

  readonly activeIndex = linkedSignal<number>(() => {
    const isOpen = this.open();
    const rows = this.rows();
    if (!isOpen || rows.length === 0) {
      return 0;
    }
    const selectedIdx = rows.findIndex((r) => r.selected && !r.disabled);
    if (selectedIdx >= 0) {
      return selectedIdx;
    }
    const firstEnabledIdx = rows.findIndex((r) => !r.disabled);
    return firstEnabledIdx >= 0 ? firstEnabledIdx : 0;
  });

  private readonly doc = inject(DOCUMENT);
  private readonly hostEl = inject(ElementRef<HTMLElement>);
  private readonly instanceId = ++nextTensorPickerInstanceId;

  readonly listboxId = `tensor-picker-${this.instanceId}`;
  readonly headingId = `tensor-picker-heading-${this.instanceId}`;

  private readonly popoverEl = viewChild<ElementRef<HTMLElement>>('popover');
  private readonly listboxEl = viewChild<ElementRef<HTMLElement>>('listbox');

  constructor() {
    effect((onCleanup) => {
      const isOpen = this.open();
      const rows = this.rows();
      if (!isOpen || rows.length === 0) {
        return;
      }
      queueMicrotask(() => {
        this.listboxEl()?.nativeElement.focus();
      });
      const onPointerDown = (event: PointerEvent) => {
        const container =
          this.popoverEl()?.nativeElement ?? this.hostEl.nativeElement;
        const path =
          typeof event.composedPath === 'function' ? event.composedPath() : [];
        if (path.includes(container)) {
          return;
        }
        if (
          path.length === 0 &&
          event.target instanceof Node &&
          container.contains(event.target)
        ) {
          return;
        }
        this.dismissed.emit('outside');
      };
      this.doc.addEventListener('pointerdown', onPointerDown, true);
      onCleanup(() => {
        this.doc.removeEventListener('pointerdown', onPointerDown, true);
      });
    });
  }

  optionId(index: number): string {
    return `tensor-picker-option-${this.instanceId}-${index}`;
  }

  get activeOptionId(): string | null {
    const rows = this.rows();
    const idx = this.activeIndex();
    if (idx < 0 || idx >= rows.length) {
      return null;
    }
    return this.optionId(idx);
  }

  handleKeyDown(event: KeyboardEvent): void {
    const rows = this.rows();
    if (rows.length === 0) {
      return;
    }

    switch (event.key) {
      case 'ArrowDown': {
        event.preventDefault();
        event.stopPropagation();
        this.moveActiveIndex(1);
        break;
      }
      case 'ArrowUp': {
        event.preventDefault();
        event.stopPropagation();
        this.moveActiveIndex(-1);
        break;
      }
      case 'Home': {
        event.preventDefault();
        event.stopPropagation();
        this.activeIndex.set(0);
        this.emitActiveHover();
        break;
      }
      case 'End': {
        event.preventDefault();
        event.stopPropagation();
        this.activeIndex.set(rows.length - 1);
        this.emitActiveHover();
        break;
      }
      case 'Enter':
      case ' ': {
        event.preventDefault();
        event.stopPropagation();
        const row = rows[this.activeIndex()];
        if (row && !row.disabled) {
          this.rowSelected.emit(row);
        }
        break;
      }
      case 'Escape': {
        event.preventDefault();
        event.stopPropagation();
        this.dismissed.emit('escape');
        break;
      }
      default:
        break;
    }
  }

  handleRowClick(row: TensorPickerRow, index: number, event: MouseEvent): void {
    event.stopPropagation();
    this.activeIndex.set(index);
    if (row.disabled) {
      return;
    }
    this.rowSelected.emit(row);
  }

  handleRowMouseEnter(row: TensorPickerRow, index: number): void {
    this.activeIndex.set(index);
    this.rowHovered.emit(row);
  }

  handleListMouseLeave(): void {
    this.rowHovered.emit(null);
  }

  private moveActiveIndex(delta: number): void {
    const rows = this.rows();
    if (rows.length === 0) {
      return;
    }
    const next = (this.activeIndex() + delta + rows.length) % rows.length;
    this.activeIndex.set(next);
    this.emitActiveHover();
  }

  private emitActiveHover(): void {
    const row = this.rows()[this.activeIndex()];
    this.rowHovered.emit(row ?? null);
  }
}
