from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def train_and_save_model(data_dir='data', model_path='models/model.h5', input_shape=(160, 160, 3), epochs=15):
    # Load base MobileNetV2 model
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # Freeze pre-trained layers

    # Add custom classification head
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(4, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)

    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Data generators with augmentation and resizing to 160x160
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=15,
        zoom_range=0.2,
        horizontal_flip=True
    )

    train_data = datagen.flow_from_directory(
        data_dir,
        target_size=input_shape[:2],
        class_mode='categorical',
        subset='training'
    )

    val_data = datagen.flow_from_directory(
        data_dir,
        target_size=input_shape[:2],
        class_mode='categorical',
        subset='validation'
    )

    # Train the model
    model.fit(train_data, validation_data=val_data, epochs=epochs)

    # Save the model
    model.save(model_path)
    print(f"✅ Model saved to: {model_path}")
