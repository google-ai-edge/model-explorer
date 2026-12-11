import {uniqueRemoteNodeDataPaths} from './node_data_provider_extension_service';

describe('uniqueRemoteNodeDataPaths', () => {
  it('keeps only the first occurrence of each path', () => {
    expect(
      uniqueRemoteNodeDataPaths([
        'node_data://placement/0',
        'node_data://checks/1',
        'node_data://placement/0',
        'node_data://advice/2',
        'node_data://checks/1',
      ]),
    ).toEqual([
      'node_data://placement/0',
      'node_data://checks/1',
      'node_data://advice/2',
    ]);
  });
});