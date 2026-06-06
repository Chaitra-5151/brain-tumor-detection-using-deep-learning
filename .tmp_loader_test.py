from keras_compat import load_model_compat
import config

try:
    m = load_model_compat(config.MODEL_PATH)
    print('loaded', type(m), 'built', getattr(m,'built',None), 'layers', len(m.layers))
except Exception as e:
    import traceback
    traceback.print_exc()
    raise
