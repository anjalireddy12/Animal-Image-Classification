# Import necessary libraries
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow import keras
import kagglehub

# 📥 Step 1: Download & Verify Dataset
dataset_path = kagglehub.dataset_download('likhon148/animal-data')
print("Dataset downloaded to:", dataset_path)

# Check extracted folder structure
print("Contents:", os.listdir(dataset_path))

# Set correct dataset path
correct_path = os.path.join(dataset_path, 'animal_data')

# Verify if the dataset folder exists
if not os.path.exists(correct_path):
    raise FileNotFoundError(f"Dataset directory '{correct_path}' not found. Check dataset structure.")

# 📊 Step 2: Load Dataset
dataset = keras.utils.image_dataset_from_directory(
    directory=correct_path,
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256),
)

print("Dataset loaded successfully!")

dataset_size = len(dataset)
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size
train_ds = dataset.take(train_size)
val_ds = dataset.skip(train_size).take(val_size)

# ڈیٹا کو بہتر بنانا
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# this function is sepreted label and images
def dataset_to_tensors(dataset):
    images = []
    labels = []
    for img, lbl in dataset.unbatch():
        images.append(img.numpy())
        labels.append(lbl.numpy())
    return tf.convert_to_tensor(images), tf.convert_to_tensor(labels)
# x_train, y_train, x_test, y_test
x_train, y_train = dataset_to_tensors(train_ds) #dataset_to_tensors is function where we seprate  images and label
x_test, y_test = dataset_to_tensors(val_ds)
import os
unique, count=np.unique(y_train, return_counts=True)
plt.figure(figsize=(10, 8))
plt.pie(count, labels=unique, autopct='%.0f%%')
plt.title('Target Class Distribution')
plt.plot()
# Creating a function to visualize the images

def visualize_images(path, num_images=5):

    # Get a list of image filenames
    image_filenames = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]

    #if not image_filenames:
        #raise ValueError("No images found in the specified path")

    # Select random images
    selected_images = random.sample(image_filenames, min(num_images, len(image_filenames)))

    # Create a figure and axes
    fig, axes = plt.subplots(1, num_images, figsize=(15, 3), facecolor='white')

    # Display each image
    for i, image_filename in enumerate(selected_images):
        # Load image
        image_path = os.path.join(path, image_filename)
        image = plt.imread(image_path)

        # Display image
        axes[i].imshow(image)
        axes[i].axis('off')
        axes[i].set_title(image_filename)  # Set image filename as title

    # Adjust layout and display
    plt.tight_layout()
    plt.show()
# Extrating the class labels
classes = dataset.class_names
print(f'{classes}')
import os
import kagglehub

# 📥 Step 1: Download Dataset
dataset_path = kagglehub.dataset_download('likhon148/animal-data')
correct_path = os.path.join(dataset_path, 'animal_data')

# Check if dataset exists
if not os.path.exists(correct_path):
    raise FileNotFoundError(f"Dataset directory '{correct_path}' not found. Check dataset structure.")

# 📊 Step 2: Get Classes
classes = os.listdir(correct_path)
print("Classes Found:", classes)

# 📸 Step 3: Visualize Images
for label in classes:
    path_to_visualize = os.path.join(correct_path, label)

    if not os.path.exists(path_to_visualize):
        print(f"Skipping {label} (Path Not Found)")
        continue

    print(label.upper())
    visualize_images(path_to_visualize, num_images=5)

# Convert the data type of the images to float32
x_train = tf.cast(x_train, tf.float32)  # tf.cast is used to convert the image tensors to float32.
x_test = tf.cast(x_test, tf.float32)

# Normalize the pixel values to a range between 0 and 1
x_train /= 255.0
x_test /= 255.0  #The pixel values of the images are normalized by dividing by 255.0.

# Print the shapes of the original training data and labels
print("X_train shape: {} \nY_train shape: {}".format(x_train.shape, y_train.shape))
print("X_test shape: {} \nY_test shape: {}".format(x_test.shape, y_test.shape))
from tensorflow.keras.utils import to_categorical
# Convert class vectors to binary class matrices / one-hot encoding
y_train = to_categorical(y_train, 15)
y_test = to_categorical(y_test, 15)
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
# Define the CNN model
model = Sequential()
# Conv2D layer with 32 filters, kernel size 3x3, input shape (32, 32, 3)
# Input size: 32x32x3, Kernel size: 3x3, Number of kernels: 32, Output size: 30x30x32. [input_size-kernel]+1
model.add(Conv2D(92, (3, 3), activation='relu', input_shape=(256, 256, 3)))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 15x15x32
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

#model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 15x15x32, Kernel size: 3x3, Number of kernels: 64, Output size: 13x13x64
model.add(Conv2D(84, (3, 3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 6x6x64
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 15x15x32, Kernel size: 3x3, Number of kernels: 64, Output size: 13x13x64
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 6x6x64
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))




# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 15x15x32, Kernel size: 3x3, Number of kernels: 64, Output size: 13x13x64
model.add(Conv2D(54, (3, 3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 6x6x64
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 15x15x32, Kernel size: 3x3, Number of kernels: 64, Output size: 13x13x64
model.add(Conv2D(54, (3, 3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 6x6x64
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 15x15x32, Kernel size: 3x3, Number of kernels: 64, Output size: 13x13x64
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling2D layer with pool size 2x2
# Output size: 6x6x64
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))
# Conv2D layer with 64 filters, kernel size 3x3
# Input size: 6x6x64, Kernel size: 3x3, Number of kernels: 64, Output size: 4x4x64


# Flatten layer
# Output size: 1024
model.add(Flatten())
# Dense layer with 64 units
# Input size: 1024, Output size: 64
model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))

model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
# Dense layer with 15 units (output layer)
# Input size: 256, Output size: 15

model.add(Dense(15, activation='softmax'))
# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

#other optimizer SGD, RMSprop, Adadelta, Adagrad, Adamax etc
# other loss functions are mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, mean_squared_logarithmic_error, binary_crossentropy
# Train the model
history = model.fit(x_train, y_train, batch_size=32, epochs=120,
          validation_data=(x_test, y_test))
# Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)
print('Test accuracy:', accuracy)
pred = model.predict(x_test)


num_images_to_display = 20
num_columns = 4
num_rows = (num_images_to_display + num_columns - 1) // num_columns

fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, 10))
for i, ax in enumerate(axes.flat):
    if i < num_images_to_display:
        ax.imshow(x_test[i])
        actual_label = classes[np.argmax(y_test[i])]
        predicted_label = classes[np.argmax(pred[i])]
        ax.set_title(f"Actual: {actual_label}, Predicted: {predicted_label}")
        ax.axis('off')
    else:
        ax.axis('off')

plt.tight_layout()
plt.show()
# Plotting the graph of Accuracy and Validation Accuracy
plt.title('Training Accuracy vs Validation Accuracy')

plt.plot(history.history['accuracy'], color='red',label='Train')
plt.plot(history.history['val_accuracy'], color='blue',label='Validation')

plt.legend()
# Plotting the graph of Accuracy and Validation loss
plt.title('Training Loss vs Validation Loss')

plt.plot(history.history['loss'], color='red',label='Train')
plt.plot(history.history['val_loss'], color='blue',label='Validation')

plt.legend()
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization, Resizing
from tensorflow.keras.optimizers import Adam

# 📌 Load Pretrained MobileNetV2 (without the top layer)
# Change the input shape to (256, 256, 3) or resize your images to (224, 224, 3)
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(256, 256, 3))

# ❌ Freeze base model (initial training)
base_model.trainable = False

# ⚡ Build the Model
model2 = Sequential([
    base_model,
    Resizing(224, 224),  # Resize the output of MobileNetV2 to (224, 224)
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(15, activation='softmax')  # Change 15 to match your class count
])

# ⚙️ Compile the Model
model2.compile(optimizer=Adam(learning_rate=0.0005),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# 🔍 Model Summary
model2.summary()
loss, accuracy = model2.evaluate(x_test, y_test)
print('Test accuracy:', accuracy)
pred = model2.predict(x_test)
# Plotting the graph of Accuracy and Validation Accuracy
import matplotlib.pyplot as plt

plt.title('Training Accuracy vs Validation Accuracy')

plt.plot(history.history['accuracy'], color='red',label='Train')
plt.plot(history.history['val_accuracy'], color='blue',label='Validation')

plt.legend()
# Plotting the graph of Accuracy and Validation loss
plt.title('Training Loss vs Validation Loss')

plt.plot(history.history['loss'], color='red',label='Train')
plt.plot(history.history['val_loss'], color='blue',label='Validation')

#comparing both models accuracy
import matplotlib.pyplot as plt

# Test accuracies of two models
models = ['Model 1', 'Model 2']
accuracies = [0.8995097875595093, 0.9534313678741455]

# Plotting the accuracies
plt.bar(models, accuracies, color=['blue', 'green'])

# Adding labels and title
plt.xlabel("Models")
plt.ylabel("Test Accuracy")
plt.title("Test Accuracies of Two Models")
plt.ylim(0, 1)

# Display the plot
plt.show()
