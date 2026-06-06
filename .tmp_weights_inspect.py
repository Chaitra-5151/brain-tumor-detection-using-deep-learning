import zipfile
from pathlib import Path
import h5py
import os

p = Path('output/brain_tumor_model.keras')
with zipfile.ZipFile(p, 'r') as z:
    z.extract('model.weights.h5', path='.')

weights_path = Path('model.weights.h5')
print('extracted', weights_path.exists(), weights_path.stat().st_size)
with h5py.File(weights_path, 'r') as f:
    print('top groups', list(f.keys()))
    for name in list(f.keys()):
        print(name, type(f[name]).__name__)

os.remove(weights_path)
