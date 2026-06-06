import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.regularizers import l2
from config import INPUT_SHAPE, NUM_CLASSES, LEARNING_RATE
from logger import get_logger

logger = get_logger("model")

def build_model(fine_tune_layers=0):
    """
    Builds a Transfer Learning model using VGG16 as the base.
    
    Args:
        fine_tune_layers (int): The number of layers from the end of the base model 
                                 to unfreeze for fine-tuning. Defaults to 0 (all frozen).
    """
    try:
        logger.info("Initializing VGG16 base model with ImageNet weights...")
        
        # Load pre-trained VGG16 without classification head
        base_model = VGG16(
            weights="imagenet", 
            include_top=False, 
            input_shape=INPUT_SHAPE
        )
        
        # Freeze all base model layers initially
        for layer in base_model.layers:
            layer.trainable = False
            
        # Unfreeze the last few layers if fine-tuning is specified
        if fine_tune_layers > 0:
            logger.info("Unfreezing the top %d layers of VGG16 base for fine-tuning...", fine_tune_layers)
            for layer in base_model.layers[-fine_tune_layers:]:
                layer.trainable = True
                
        # Custom classification head connected directly to base_model.output
        x = base_model.output
        
        # Feature extraction
        x = GlobalAveragePooling2D()(x)
        
        # Fully connected layer with L2 regularization and Dropout
        x = Dense(256, activation="relu", kernel_regularizer=l2(0.001))(x)
        x = Dropout(0.5)(x)
        
        # Output layer
        outputs = Dense(NUM_CLASSES, activation="softmax")(x)
        
        # Combine base model and custom head into a single flat model
        model = Model(inputs=base_model.input, outputs=outputs, name="Brain_Tumor_VGG16")
        
        # Compile model
        optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        model.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        logger.info("Model built and compiled successfully.")
        model.summary(print_fn=lambda x: logger.info(x))
        
        return model
    except Exception as e:
        logger.error("Error building model: %s", str(e), exc_info=True)
        raise

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="block5_conv3"):
    """
    Generates a Grad-CAM heatmap for a given input image.
    
    Args:
        img_array: Preprocessed image batch (shape: 1, 224, 224, 3)
        model: Trained Keras Model
        last_conv_layer_name: The last convolutional layer name of the base model
    """
    try:
        # Create a model that maps the inputs to the output of the last conv layer
        # AND the final predictions.
        grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        # Compute the gradient of the top predicted class score with respect to 
        # the output feature map of the last conv layer
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            class_channel = tf.argmax(preds[0])
            top_class_channel = preds[:, class_channel]

        # Get the gradients of the top predicted class with respect to the last conv layer output
        grads = tape.gradient(top_class_channel, last_conv_layer_output)

        # Pool the gradients: average gradient values per feature map channel
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Multiply each channel in the feature map by "how important it is"
        # then sum all channels to get the heatmap
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU (keep positive activations only) and normalize to [0, 1]
        heatmap = tf.maximum(heatmap, 0.0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()
        
    except Exception as e:
        logger.error("Error generating Grad-CAM heatmap: %s", str(e), exc_info=True)
        # Return blank heatmap on failure
        return np.zeros((14, 14), dtype=np.float32)
