import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pickle

# Paths
train_dir = "dataset/train"
test_dir = "dataset/test"

# Data preprocessing (with augmentation)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Load training data
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(64,64),
    batch_size=32,
    class_mode='categorical'
)

# Load validation data
val_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(64,64),
    batch_size=32,
    class_mode='categorical'
)

# Save class labels (VERY IMPORTANT)
with open("labels.pkl", "wb") as f:
    pickle.dump(train_data.class_indices, f)

print("Class indices:", train_data.class_indices)

# CNN Model
model = tf.keras.models.Sequential([

    tf.keras.layers.Input(shape=(64,64,3)),

    tf.keras.layers.Conv2D(32,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128,activation='relu'),

    tf.keras.layers.Dense(train_data.num_classes, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(
    train_data,
    validation_data=val_data,
    epochs=15
)

# Evaluate
loss, accuracy = model.evaluate(val_data)
print("Validation Accuracy:", accuracy)

# Save model
model.save("sign_model.h5")

print("Model trained and saved successfully!")