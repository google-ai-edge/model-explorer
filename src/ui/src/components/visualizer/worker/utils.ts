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

import {
  ProcessingLabel,
  UpdateProcessingProgressRequest,
  WorkerEventType,
} from '../common/worker_events';

type WorkerStageDetails = Record<string, unknown>;

/** Logs the start of a worker processing stage and returns its start time. */
export function logWorkerStageStart(
  paneId: string,
  label: string,
  details: WorkerStageDetails = {},
): number {
  const startTime = performance.now();
  console.info(`[Model Explorer worker][${paneId}] START ${label}`, details);
  return startTime;
}

/** Logs the end of a worker processing stage. */
export function logWorkerStageEnd(
  paneId: string,
  label: string,
  startTime: number,
  details: WorkerStageDetails = {},
) {
  const elapsedMs = performance.now() - startTime;
  console.info(`[Model Explorer worker][${paneId}] END ${label}`, {
    elapsedMs,
    ...details,
  });
}

/** Runs a worker processing stage with start/end logs. */
export function runLoggedWorkerStage<T>(
  paneId: string,
  label: string,
  fn: () => T,
  details: WorkerStageDetails = {},
): T {
  const startTime = logWorkerStageStart(paneId, label, details);
  try {
    return fn();
  } finally {
    logWorkerStageEnd(paneId, label, startTime);
  }
}

/** Updates processing progress. */
export function updateProcessingProgress(
  paneId: string,
  label: ProcessingLabel,
  error?: string,
) {
  const req: UpdateProcessingProgressRequest = {
    eventType: WorkerEventType.UPDATE_PROCESSING_PROGRESS,
    paneId,
    label,
    error,
  };
  postMessage(req);
}
