import {getInputDisplayIndex} from './info_panel';

describe('getInputDisplayIndex', () => {
  it('preserves sparse target input ids', () => {
    expect(
      [
        {
          sourceNodeId: 'input_6',
          sourceNodeOutputId: '0',
          targetNodeInputId: '8',
        },
        {
          sourceNodeId: 'input_7',
          sourceNodeOutputId: '0',
          targetNodeInputId: '9',
        },
      ].map(getInputDisplayIndex),
    ).toEqual(['8', '9']);
  });
});