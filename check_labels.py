import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# This checks how the folders are mapped to numbers (0 and 1)
train_datagen = ImageDataGenerator(rescale=1./255)
try:
    train_generator = train_datagen.flow_from_directory(
        'data/train', 
        target_size=(224, 224), 
        class_mode='binary'
    )
    print("\n" + "="*30)
    print(f"LABEL MAPPING: {train_generator.class_indices}")
    print("="*30)
    
    if train_generator.class_indices['fake'] == 0:
        print("Logic: 0 = FAKE, 1 = REAL")
    else:
        print("Logic: 0 = REAL, 1 = FAKE")
except Exception as e:
    print(f"Error: {e}")