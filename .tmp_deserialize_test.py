import json
import zipfile
from pathlib import Path
import keras

p = Path('output/brain_tumor_model.keras')
with zipfile.ZipFile(p, 'r') as z:
    config = json.loads(z.read('config.json').decode())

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

orig_dense_from_config = keras.layers.Dense.from_config

def patched_dense_from_config(cls, config, custom_objects=None):
    config = dict(config)
    config.pop('quantization_config', None)
    return orig_dense_from_config.__func__(cls, config, custom_objects=custom_objects)

keras.layers.Dense.from_config = classmethod(patched_dense_from_config)

from keras.saving import deserialize_keras_object
try:
    model = deserialize_keras_object(config, custom_objects={})
    print('deserialized model:', type(model), model)
except Exception as e:
    import traceback
    traceback.print_exc()
    raise
