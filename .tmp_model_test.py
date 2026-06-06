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
try:
    model = keras.models.model_from_config(config)
    print('model from config OK', type(model).__name__)
except Exception as e:
    import traceback
    traceback.print_exc()
    raise
