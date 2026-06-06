import keras
import tensorflow as tf
import json
import zipfile
from pathlib import Path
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

orig_dense_from_config = keras.layers.Dense.from_config

def patched_dense_from_config(cls, config, custom_objects=None):
    config = dict(config)
    config.pop('quantization_config', None)
    return orig_dense_from_config.__func__(cls, config)

keras.layers.Dense.from_config = classmethod(patched_dense_from_config)

model = deserialize_keras_object(config, custom_objects={})
print('model type', type(model), 'layers', len(model.layers))
print('loading weights...')
model.load_weights('model.weights.h5')
print('load_weights succeeded')
