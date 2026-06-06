import keras_compat
import config

try:
    m = keras_compat._load_keras_archive(config.MODEL_PATH)
    print('loaded module archive', type(m), getattr(m, 'name', None), 'layers', len(m.layers))
except Exception as e:
    import traceback
    traceback.print_exc()
    raise
