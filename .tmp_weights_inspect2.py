import zipfile
from pathlib import Path
import h5py
import os

p = Path('output/brain_tumor_model.keras')
with zipfile.ZipFile(p, 'r') as z:
    z.extract('model.weights.h5', path='.')

weights_path = Path('model.weights.h5')
with h5py.File(weights_path, 'r') as f:
    print('groups', list(f.keys()))
    print('attrs', dict(f.attrs))
    if 'layers' in f:
        layers = f['layers']
        print('layers keys', list(layers.keys())[:20])
        if 'layer_names' in layers.attrs:
            print('layer_names count', len(layers.attrs['layer_names']))
            print('layer_names sample', [x.decode() for x in layers.attrs['layer_names'][:10]])
    if 'vars' in f:
        print('vars keys count', len(list(f['vars'].keys())))

os.remove(weights_path)
