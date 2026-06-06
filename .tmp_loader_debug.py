import json
import zipfile
from pathlib import Path
import keras
from keras.saving import deserialize_keras_object

p = Path('output/brain_tumor_model.keras')
with zipfile.ZipFile(p, 'r') as z:
    config = json.loads(z.read('config.json').decode())
    z.extract('model.weights.h5', path='.')

removed = 0

def strip_quantization(obj):
    global removed
    if isinstance(obj, dict):
        if 'quantization_config' in obj:
            obj.pop('quantization_config')
            removed += 1
        for v in obj.values():
            strip_quantization(v)
    elif isinstance(obj, list):
        for item in obj:
            strip_quantization(item)

strip_quantization(config)
print('removed', removed)
print('config model class', config.get('class_name'))

orig_dense_from_config = keras.layers.Dense.from_config

def patched_dense_from_config(cls, config, custom_objects=None):
    config = dict(config)
    config.pop('quantization_config', None)
    return orig_dense_from_config.__func__(cls, config)

keras.layers.Dense.from_config = classmethod(patched_dense_from_config)

model = deserialize_keras_object(config, custom_objects={})
print('model type', type(model))
print('model name', model.name)
print('layers', len(model.layers))
print('layer names', [l.name for l in model.layers])
print('summary start')
try:
    model.summary()
except Exception as e:
    print('summary failed', e)

weights_path = Path('model.weights.h5')
print('weights exists', weights_path.exists(), 'size', weights_path.stat().st_size)

import h5py
with h5py.File(weights_path, 'r') as f:
    print('weights root keys', list(f.keys()))
    if 'layers' in f:
        layers = f['layers']
        print('weights layers keys count', len(list(layers.keys())))
        print('weights layer_names attr', list(layers.attrs.get('layer_names', []))[:20])

try:
    model.load_weights(weights_path)
    print('load_weights succeeded')
except Exception as e:
    import traceback
    traceback.print_exc()
    raise
