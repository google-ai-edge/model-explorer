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

import {TensorRef} from './tensor_ref';

/** Visual styling and metadata overlay applied to a tensor by a host. */
export declare interface TensorDecoration {
  tensor: TensorRef;
  badgeText?: string;
  /** Ignored on multi-tensor (xN) badges, which use the default background. */
  badgeBgColor?: string;
  badgeTextColor?: string;
  glyphVariant?: 'hollow' | 'filled';
  outlineStyle?: 'none' | 'solid' | 'dashed';
  outlineColor?: string;
  dimmed?: boolean;
  disabled?: boolean;
  edgeHighlight?: boolean;
  edgeHighlightColor?: string;
  edgeStyle?: 'solid' | 'dashed';
  tooltip?: string;
  statusText?: string;
  /** Material icon ligature rendered only in `#tensor-picker` rows. */
  actionIcon?: string;
}

/** Interaction surface that originated a user tensor selection. */
export type TensorEventSource = 'badge' | 'picker' | 'terminal';

/** Event detail emitted when a user selects a tensor via badge, picker, or terminal stub. */
export declare interface TensorEventDetail {
  tensor: TensorRef;
  paneIndex: number;
  source: TensorEventSource;
  bundleSize: number;
}

/** Event detail emitted when pointer hover enters or leaves a tensor. */
export declare interface TensorHoveredDetail {
  paneIndex: number;
  tensor: TensorRef | null;
}

/** Event detail emitted when the user dismisses active selection via background click or Escape. */
export declare interface SelectionDismissedDetail {
  paneIndex: number;
  trigger: 'background' | 'escape';
}
