import keras_compat
import keras
import config
from keras.saving import deserialize_keras_object
import json, zipfile, tempfile, os

print('keras file', keras.__file__)
print('keras version', getattr(keras, '__version__', None))
print('compat keras file', keras_compat.keras.__file__)
print('compat keras version', getattr(keras_compat.keras, '__version__', None))
print('Dense from_config', keras.layers.Dense.from_config)
print('Compat Dense from_config', keras_compat.keras.layers.Dense.from_config)
print('Same object?', keras.layers.Dense.from_config is keras_compat.keras.layers.Dense.from_config)

p = config.MODEL_PATH
with zipfile.ZipFile(p, 'r') as archive:
    config_json = json.loads(archive.read('config.json').decode())

keras_compat._strip_unsupported_keys(config_json)
print('stripped keys')
model = deserialize_keras_object(config_json, custom_objects={'Dense': keras_compat.CompatibleDense})
print('model type', type(model), 'layers', len(model.layers))
print('layer names', [l.name for l in model.layers])
print('model summary start')
try:
    model.summary()
except Exception as e:
    print('summary failed', e)

with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as f:
    weights_file = f.name
    with zipfile.ZipFile(p,'r') as archive:
        f.write(archive.read('model.weights.h5'))
print('weights file', weights_file)
try:
    model.load_weights(weights_file)
    print('load_weights succeeded')
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    os.remove(weights_file)
