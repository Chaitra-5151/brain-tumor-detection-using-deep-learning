import json
import os
import tempfile
import zipfile

import keras
import tensorflow as tf
from keras.saving import deserialize_keras_object

from logger import get_logger

logger = get_logger("keras_compat")

UNSUPPORTED_MODEL_KEYS = {"quantization_config"}


def _strip_unsupported_keys(obj):
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            if key in UNSUPPORTED_MODEL_KEYS:
                obj.pop(key, None)
            else:
                _strip_unsupported_keys(obj[key])
    elif isinstance(obj, list):
        for item in obj:
            _strip_unsupported_keys(item)


class CompatibleDense(keras.layers.Dense):
    @classmethod
    def from_config(cls, config, custom_objects=None):
        config = dict(config)
        config.pop("quantization_config", None)
        return super().from_config(config)


def _load_keras_archive(model_path):
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(model_path, "r") as archive:
            if "config.json" not in archive.namelist():
                raise ValueError("Model archive is missing config.json")

            config = json.loads(archive.read("config.json").decode())
            _strip_unsupported_keys(config)

            model = deserialize_keras_object(config, custom_objects={"Dense": CompatibleDense})

            if "model.weights.h5" in archive.namelist():
                archive.extract("model.weights.h5", path=temp_dir)
                weights_path = os.path.join(temp_dir, "model.weights.h5")
                model.load_weights(weights_path)

            return model


def load_model_compat(model_path):
    """Loads a Keras model while tolerating unsupported quantization config keys."""
    try:
        return keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        logger.warning("Standalone keras load failed, trying tf.keras: %s", str(exc))

    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        logger.warning("tf.keras load failed, trying archived model fallback: %s", str(exc))

    return _load_keras_archive(model_path)
