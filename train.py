import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np

# Inject noise to stop the model from memorizing specific faces
def add_noise(image):
    noise = np.random.normal(0, 0.05, image.shape)
    return np.clip(image + noise, 0, 1)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    preprocessing_function=add_noise,
    rotation_range=20,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory('data/train', target_size=(224, 224), batch_size=8, class_mode='binary', subset='training')
val_gen = train_datagen.flow_from_directory('data/train', target_size=(224, 224), batch_size=8, class_mode='binary', subset='validation')

# Load Pre-trained Brain
base_model = InceptionResNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True
for layer in base_model.layers[:-50]: # Unfreeze last 50 layers for fine-tuning
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(learning_rate=0.00001), loss='binary_crossentropy', metrics=['accuracy'])

print("🚀 Training Hybrid Model...")
model.fit(train_gen, epochs=15, validation_data=val_gen)
model.save('models/deepfake_detector_v1.keras')
print("✅ Model Saved!")