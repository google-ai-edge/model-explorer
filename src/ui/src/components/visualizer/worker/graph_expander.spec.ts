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

import {ModelGraph, NodeType, OpNode} from '../common/model_graph';

import {
  Dagre,
  DagreEdge,
  DagreGraphConfig,
  DagreGraphEdge,
  DagreGraphInstance,
  DagreLabel,
} from './dagre_types';
import {GraphExpander} from './graph_expander';
import {NODE_HEIGHT_FOR_TEST, NODE_WIDTH_FOR_TEST} from './graph_layout';

class FakeDagreGraph implements DagreGraphInstance {
  readonly nodes = new Map<string, DagreLabel>();

  setGraph(_config: DagreGraphConfig): DagreGraphInstance {
    return this;
  }

  setDefaultEdgeLabel(
    _callback:
      | string
      | ((v: string, w: string, name?: string) => string | DagreLabel),
  ): DagreGraphInstance {
    return this;
  }

  setNode(name: string, label: string | DagreLabel): DagreGraphInstance {
    this.nodes.set(name, label as DagreLabel);
    return this;
  }

  setEdge(
    _sourceId: string,
    _targetId: string,
    _value?: string | DagreLabel,
    _name?: string,
  ): DagreGraphInstance {
    return this;
  }

  edges(): DagreEdge[] {
    return [];
  }

  edge(_edgeObj: DagreEdge): DagreGraphEdge {
    return {points: []};
  }
}

class FakeDagre implements Dagre {
  readonly graphlib = {Graph: FakeDagreGraph};
  layoutCallCount = 0;

  layout(graph: DagreGraphInstance): void {
    this.layoutCallCount++;
    let index = 0;
    for (const node of (graph as FakeDagreGraph).nodes.values()) {
      node['x'] = NODE_WIDTH_FOR_TEST / 2 + index * 100;
      node['y'] = NODE_HEIGHT_FOR_TEST / 2;
      index++;
    }
  }
}

describe('GraphExpander', () => {
  it('re-lays out root op nodes when expanding a graph without groups', () => {
    const opNode: OpNode = {
      nodeType: NodeType.OP_NODE,
      id: 'op',
      label: 'OP',
      namespace: '',
      level: 0,
      width: 100,
      height: 40,
    };
    const modelGraph: ModelGraph = {
      id: 'graph',
      collectionLabel: '',
      nodes: [opNode],
      nodesById: {op: opNode},
      rootNodes: [opNode],
      edgesByGroupNodeIds: {},
      layoutGraphEdges: {'': {}},
      minDescendantOpNodeCount: Number.MAX_VALUE,
      maxDescendantOpNodeCount: Number.NEGATIVE_INFINITY,
    };
    const dagre = new FakeDagre();
    const expander = new GraphExpander(
      modelGraph,
      dagre,
      {},
      {},
      undefined,
      true,
    );

    expect(expander.expandAllGroups()).toEqual([]);

    expect(dagre.layoutCallCount).toBe(1);
    expect(opNode.width).toBe(NODE_WIDTH_FOR_TEST);
    expect(opNode.height).toBe(NODE_HEIGHT_FOR_TEST);
    expect(opNode.x).toBe(0);
    expect(opNode.y).toBe(0);
  });
});
