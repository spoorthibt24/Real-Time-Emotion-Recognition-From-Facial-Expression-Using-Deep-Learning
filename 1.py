# ============================
# IMPORTS
# ============================
import tensorflow as tf
import numpy as np
import os

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing import image


# ============================
# SETTINGS
# ============================
BATCH_SIZE = 64
IMG_SIZE = 96
EPOCHS = 30
NUM_CLASSES = 7


# ============================
# PATHS
# ============================
base_path = r"C:\Users\HP\OneDrive\Desktop\Emotion Recognition Facial Expression\FER2013"
train_path = os.path.join(base_path, "train")
val_path   = os.path.join(base_path, "val")
test_path  = os.path.join(base_path, "test")

feature_save_path = os.path.join(base_path, "feature_maps_numeric")
os.makedirs(feature_save_path, exist_ok=True)


# ============================
# DATA GENERATORS
# ============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3]
)

val_datagen  = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_path, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    val_path, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

test_gen = test_datagen.flow_from_directory(
    test_path, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)


# ============================
# MODEL
# ============================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

for layer in base_model.layers[-60:]:
    layer.trainable = True

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=loss_fn,
    metrics=['accuracy']
)


# ============================
# CALLBACKS
# ============================
callbacks = [
    ModelCheckpoint("mobilenetv2_best.h5", monitor='val_accuracy', save_best_only=True),
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.3, patience=3),
    EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True)
]


# ============================
# TRAIN
# ============================
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)


# ============================
# SAVE MODEL
# ============================
model.save("mobilenetv2_FER2013_final.h5")


# ======================================================
# FEATURE MAP NUMERICAL EXTRACTION
# ======================================================

# Choose convolution layer
LAYER_NAME = 'block_13_expand_relu'

feature_extractor = Model(
    inputs=model.input,
    outputs=model.get_layer(LAYER_NAME).output
)


def load_and_preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


# ============================
# SAVE FEATURE MAPS (NUMBERS)
# ============================
emotion_labels = list(test_gen.class_indices.keys())

for emotion in emotion_labels:
    emotion_dir = os.path.join(test_path, emotion)
    emotion_save_dir = os.path.join(feature_save_path, emotion)
    os.makedirs(emotion_save_dir, exist_ok=True)

    # Take ONE image per emotion (can be increased)
    img_name = os.listdir(emotion_dir)[0]
    img_path = os.path.join(emotion_dir, img_name)

    img = load_and_preprocess_image(img_path)
    feature_maps = feature_extractor.predict(img)

    # Save as NumPy file
    np.save(
        os.path.join(emotion_save_dir, "feature_maps.npy"),
        feature_maps
    )

    # Print summary
    print(f"Saved feature maps for emotion: {emotion}")
    print(f"Feature map shape: {feature_maps.shape}\n")