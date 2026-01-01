from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Load base model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
base_model.trainable = False  # Freeze base model

# Add custom head
x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.3)(x)
output = Dense(4, activation='softmax')(x)
model = Model(base_model.input, output)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Data generators
train_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2, rotation_range=15, zoom_range=0.2)
train_data = train_gen.flow_from_directory('data', target_size=(128, 128), class_mode='categorical', subset='training')
val_data = train_gen.flow_from_directory('data', target_size=(128, 128), class_mode='categorical', subset='validation')

# Train
model.fit(train_data, validation_data=val_data, epochs=15)

# Save new model
os.makedirs('models', exist_ok=True)
model.save('models/model.h5')
print("✅ Model saved to models/model.h5")
