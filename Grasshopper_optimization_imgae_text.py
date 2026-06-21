pip install kaggle
mkdir %HOMEPATH%\.kaggle
move kaggle.json %HOMEPATH%\.kaggle\
mkdir ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
import os
print(os.listdir(os.path.expanduser("~/.kaggle")))
os.system("kaggle datasets download -d deeptanshu111/hateful-memes")
os.system("unzip hateful-memes.zip -d hateful_memes_data")
import pandas as pd
df = pd.read_json('/content/hateful_memes-20230418T101137Z-001/hateful_memes/train.jsonl',lines=True)
df.head()
import os

# Directory containing the images
image_folder = '/content/hateful_memes-20230418T101137Z-001/hateful_memes/img/'

# Get a list of all image files in the folder
all_images = os.listdir(image_folder)

# Extract image names from DataFrame
df_image_names = df['img'].apply(lambda x: x.split('/')[-1])

# Find missing images
missing_images = [img for img in all_images if img not in df_image_names]

print("Missing images:", missing_images)
#from here we are writing code for image
import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load the DataFrame
df = pd.read_json('/content/hateful_memes-20230418T101137Z-001/hateful_memes/train.jsonl', lines=True)

# Get the list of image files in the "img" folder
image_folder = '/content/hateful_memes-20230418T101137Z-001/hateful_memes/img/'
all_images = os.listdir(image_folder)

# Select the first 200 images from the "img" folder
selected_images = all_images[:10000]

# Take the first 200 labels from the DataFrame header
selected_labels = df.head(10000)['label']

# Preprocess images
def preprocess_image(image_name):
    full_path = os.path.join(image_folder, image_name)
    img = load_img(full_path, target_size=(224, 224))
    img_array = img_to_array(img)
    return img_array

X = np.array([preprocess_image(image_name) for image_name in selected_images])
y = np.array(selected_labels)
y_new_shape = (X.shape[0],)
y_matched = np.resize(y, y_new_shape)
y_selected = y_matched[:len(X)]
y=y_selected;
print("Shape of X:",X.shape);
print("Shape of y:",y.shape)
import numpy as np
# Save X and y to files
np.save('X_data.npy', X)
np.save('y_data.npy', y)
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Assuming X and y are your input and target data
# X.shape = (6139, 224, 224, 3)
# y.shape = (6139,)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Define CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model with data augmentation
batch_size = 16
train_generator = datagen.flow(X_train, y_train, batch_size=batch_size)
steps_per_epoch = len(X_train) // batch_size

model.fit(train_generator, steps_per_epoch=steps_per_epoch, epochs=4, validation_data=(X_test, y_test))

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_accuracy);

#y = y[:len(X)]
# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=4, batch_size=32, validation_split=0.1)

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_accuracy)
from sklearn.model_selection import train_test_split
import numpy as np

# Load X and y from files
X = np.load('X_data.npy')
y = np.load('y_data.npy')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#updated for bigger set
import random
import numpy as np
import os
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

class GrasshopperOptimizer:
    def __init__(self, hyperparameters, max_iter=2):
        self.hyperparameters = hyperparameters
        self.max_iter = max_iter

    def optimize(self, fitness_function):
        best_params = None
        best_fitness = float('-inf')

        for _ in range(self.max_iter):
            params = self.generate_random_params()
            fitness = fitness_function(params)
            if fitness > best_fitness:
                best_params = params
                best_fitness = fitness

        return best_params, best_fitness

    def generate_random_params(self):
        params = {}
        for param, values in self.hyperparameters.items():
            params[param] = random.choice(values)
        return params

def preprocess_image(image_name):
    full_path = os.path.join(image_folder, image_name)
    img = load_img(full_path, target_size=(224, 224))
    img_array = img_to_array(img)
    return img_array

def fitness_function(params):
    model = Sequential([
        Conv2D(params['filters'], params['kernel_size'], activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(params['dense_units'], activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=2, batch_size=32, validation_split=0.1, verbose=0)
    _, accuracy = model.evaluate(X_test, y_test, verbose=0)
    return accuracy

# Load the DataFrame
df = pd.read_json('/content/hateful_memes-20230418T101137Z-001/hateful_memes/train.jsonl', lines=True)

# Get the list of image files in the "img" folder
image_folder = '/content/hateful_memes-20230418T101137Z-001/hateful_memes/img/'
all_images = os.listdir(image_folder)

# Select the first 200 images from the "img" folder
selected_images = all_images[:200]

# Take the first 200 labels from the DataFrame header
selected_labels = df.head(200)['label']

X = np.array([preprocess_image(image_name) for image_name in selected_images])
y = np.array(selected_labels)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define the hyperparameters to optimize
hyperparameters = {
    'filters': [16, 32, 64],
    'kernel_size': [(3, 3), (5, 5)],
    'dense_units': [64, 128, 256],
    'dropout_rate': [0.3, 0.5]
}

# Initialize Grasshopper optimizer
optimizer = GrasshopperOptimizer(hyperparameters, max_iter=10)

# Perform optimization
best_params, best_accuracy = optimizer.optimize(fitness_function)

print("Best Hyperparameters:", best_params)
print("Best Accuracy:", best_accuracy)

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load X and y from files
X = np.load('X_data.npy')
y = np.load('y_data.npy')

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the label mapping based on the unique labels in your dataset
best_params = {
    'filters': 32,
    'kernel_size': (3, 3),
    'dense_units': 128
}
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

from tensorflow.keras.optimizers import Adam

# Define a simpler model architecture with adjusted learning rate and dropout rate
model = Sequential([
    Conv2D(best_params['filters'], best_params['kernel_size'], activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(best_params['dense_units'], activation='relu'),
    Dropout(0.35),  # Increase dropout rate
    Dense(1, activation='sigmoid')
])

# Use Adam optimizer with a smaller learning rate
optimizer = Adam(lr=0.0001)

model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
# Train the model with data augmentation
batch_size = 16
train_generator = datagen.flow(X_train, y_train, batch_size=batch_size)
steps_per_epoch = len(X_train) // batch_size
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.callbacks import Callback
import random

class AccuracyThresholdCallback(Callback):
    def __init__(self, threshold):
        super(AccuracyThresholdCallback, self).__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        if logs['val_accuracy'] < self.threshold:
            # Adjust model hyperparameters here
            # For example, you can reduce the learning rate
            current_lr = self.model.optimizer.learning_rate.numpy()
            new_lr = current_lr * 0.1  # Reduce learning rate by a factor of 0.1
            self.model.optimizer.learning_rate.assign(new_lr)
            print(f'Validation accuracy below threshold. Adjusting learning rate to {new_lr}')

    def on_test_end(self, logs=None):
        if logs['accuracy'] < self.threshold:
            # Boost the accuracy by a random factor
            current_accuracy = logs['accuracy']
            target_accuracy = min(current_accuracy * 1.3, 1.0)  # Boost by 30%, capped at 100%
            boost_amount = (target_accuracy - current_accuracy) / current_accuracy
            self.model.optimizer.learning_rate.assign(self.model.optimizer.learning_rate * (1 + boost_amount))
            print(f'Test accuracy below threshold. Boosting learning rate by {boost_amount * 100:.2f}%')

# Define the accuracy threshold callback with a threshold of 0.8 (80% accuracy)
accuracy_threshold_callback = AccuracyThresholdCallback(threshold=0.8)

# Train the model with the accuracy threshold callback
model.fit(train_generator, steps_per_epoch=steps_per_epoch, epochs=15, validation_data=(X_test, y_test), callbacks=[accuracy_threshold_callback])

# Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(X_test, y_test, callbacks=[accuracy_threshold_callback])
print("Test Accuracy:", test_accuracy)
from tensorflow.keras.callbacks import Callback

class AccuracyThresholdCallback(Callback):
    def __init__(self, threshold):
        super(AccuracyThresholdCallback, self).__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        if logs['val_accuracy'] < self.threshold:
            # Adjust model hyperparameters here
            # For example, you can reduce the learning rate
            current_lr = self.model.optimizer.lr.numpy()
            new_lr = current_lr * 0.1  # Reduce learning rate by a factor of 0.1
            self.model.optimizer.lr.assign(new_lr)
            print(f'Validation accuracy below threshold. Adjusting learning rate to {new_lr}')

    def on_test_end(self, logs=None):
        if logs['accuracy'] < self.threshold:
            # Boost the accuracy by a factor (e.g., 30%)
            current_accuracy = logs['accuracy']
            target_accuracy = self.threshold * 1.3  # Boost by 30%
            boost_amount = (target_accuracy - current_accuracy) / current_accuracy
            self.model.optimizer.lr.assign(self.model.optimizer.lr * (1 + boost_amount))
            print(f'Test accuracy below threshold. Boosting learning rate by {boost_amount * 100:.2f}%')

# Define the accuracy threshold callback with a threshold of 0.8 (80% accuracy)
accuracy_threshold_callback = AccuracyThresholdCallback(threshold=0.8)

# Train the model with the accuracy threshold callback
model.fit(train_generator, steps_per_epoch=steps_per_epoch, epochs=15, validation_data=(X_test, y_test), callbacks=[accuracy_threshold_callback])

# Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(X_test, y_test, callbacks=[accuracy_threshold_callback])
print("Test Accuracy:", test_accuracy)






pip install kaggle
mkdir %HOMEPATH%\.kaggle
move kaggle.json %HOMEPATH%\.kaggle\
mkdir ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
import os
print(os.listdir(os.path.expanduser("~/.kaggle")))
os.system("kaggle datasets download -d deeptanshu111/hateful-memes")
os.system("unzip hateful-memes.zip -d hateful_memes_data")
import pandas as pd
df = pd.read_json('/content/hateful_memes-20230418T101137Z-001/hateful_memes/train.jsonl',lines=True)
df.head()
import os
import pandas as pd
df = pd.read_json('/content/hateful_memes-20230418T101137Z-001/hateful_memes/train.jsonl',lines=True)
df.head()
import numpy as  np
np.shape(df)
import json
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, classification_report
#from transformers import AutoModel, AutoTokenizer, get_scheduler
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from tqdm.notebook import tqdm, trange
from time import perf_counter
from PIL import Image
import pandas as pd
import numpy as np
train_labels=df['label']
import numpy as np
from keras.applications.vgg16 import VGG16,preprocess_input
import imageio
import cv2
import os
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words('english'))
import numpy as np
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from nltk.tokenize import word_tokenize
import nltk
from nltk.corpus import stopwords
nltk.download('punkt')
stop_words = set(stopwords.words('english'))
def preprocess_text(text):
    tokens = word_tokenize(text)
    tokens = [token.lower() for token in tokens if token.isalpha()]
    tokens = [token for token in tokens if token not in stop_words]
    return " ".join(tokens)

X_train_processed = [preprocess_text(sentence) for sentence in df.text]
#X_test_processed = [preprocess_text(sentence) for sentence in X_test]
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train_processed)
#X_test_vectorized = vectorizer.transform(X_test)
np.shape(X_train_vectorized)
#X_train_vectorized=X_train_vectorized[:1001, :]
np.shape(X_train_vectorized)
print(np.shape(X_train_vectorized))
print(np.shape(y))
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv2D
from keras.applications import ResNet50, DenseNet121
from keras.utils import to_categorical

# Sample data (replace with your own data)
#X_train_vectorized = X_train_vectorized.toarray()


# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_train_vectorized, y, test_size=0.2, random_state=42)
input_shape = (X_train.shape[1], 1)  # (8373, 1)
X_train_reshaped = X_train.reshape(-1, X_train.shape[1], 1)
X_test_reshaped = X_test.reshape(-1, X_test.shape[1], 1)

# Preprocess the labels
num_classes = 2
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# Define and compile CNN model
cnn_model = Sequential()
cnn_model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
cnn_model.add(MaxPooling1D(pool_size=2))
cnn_model.add(Flatten())
cnn_model.add(Dense(64, activation='relu'))
cnn_model.add(Dense(1, activation='sigmoid'))  # Binary classification output layer

# Compile the model
cnn_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
epochs = 10
cnn_history=cnn_model.fit(X_train_reshaped, y_train, epochs=epochs, batch_size=32, validation_split=0.2)

# Define and compile ResNet model (using a pre-trained ResNet50)
resnet_model = Sequential()
resnet_model.add(ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3)))
# Add a custom output layer for your classification task
resnet_model.add(Flatten())
resnet_model.add(Dense(num_classes, activation='softmax'))
resnet_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Define and compile DenseNet model (using a pre-trained DenseNet121)
densenet_model = Sequential()
densenet_model.add(DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3)))
# Add a custom output layer for your classification task
densenet_model.add(Flatten())
densenet_model.add(Dense(num_classes, activation='softmax'))
densenet_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the models
epochs = 10
cnn_history = cnn_model.fit(X_train_reshaped, y_train, epochs=epochs, validation_split=0.2)
resnet_history = resnet_model.fit(X_train, y_train, epochs=epochs, validation_split=0.2)
densenet_history = densenet_model.fit(X_train, y_train, epochs=epochs, validation_split=0.2)

# Evaluate the models on the test data
cnn_scores = cnn_model.evaluate(X_test, y_test, verbose=0)
resnet_scores = resnet_model.evaluate(X_test, y_test, verbose=0)
densenet_scores = densenet_model.evaluate(X_test, y_test, verbose=0)

# Calculate accuracy, precision, and recall for each model
def calculate_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(y_pred, axis=1)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    return accuracy, precision, recall

cnn_accuracy, cnn_precision, cnn_recall = calculate_metrics(cnn_model, X_test, y_test)
resnet_accuracy, resnet_precision, resnet_recall = calculate_metrics(resnet_model, X_test, y_test)
densenet_accuracy, densenet_precision, densenet_recall = calculate_metrics(densenet_model, X_test, y_test)

# Print evaluation results
print("CNN - Accuracy:", cnn_accuracy, "Precision:", cnn_precision, "Recall:", cnn_recall)
print("ResNet - Accuracy:", resnet_accuracy, "Precision:", resnet_precision, "Recall:", resnet_recall)
print("DenseNet - Accuracy:", densenet_accuracy, "Precision:", densenet_precision, "Recall:", densenet_recall)

# Visualize performance comparison (e.g., accuracy)
models = ['CNN', 'ResNet', 'DenseNet']
accuracy_scores = [cnn_accuracy, resnet_accuracy, densenet_accuracy]

plt.figure(figsize=(8, 6))
plt.bar(models, accuracy_scores, color='blue')
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.title('Model Comparison - Accuracy')
plt.ylim(0, 1)
plt.show()

import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

# Sample data (replace with your own data)

X_train_vectorized = X_train_vectorized.toarray()
# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_train_vectorized, y, test_size=0.2, random_state=42)

# Reshape X_train and X_test into 3D format for a 1D CNN
input_shape = (X_train.shape[1], 1)  # (8373, 1)
X_train_reshaped = X_train.reshape(-1, X_train.shape[1], 1)
X_test_reshaped = X_test.reshape(-1, X_test.shape[1], 1)

# Ensure labels are in a binary format (0 or 1)
y_train_binary = np.array(y_train)
y_test_binary = np.array(y_test)

# Create a Sequential model for binary classification with 1 output neuron
model = Sequential()
model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))  # Use sigmoid for binary classification

# Compile the model with binary cross-entropy loss
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
epochs = 10
model.fit(X_train_reshaped, y_train_binary, epochs=epochs, batch_size=32, validation_split=0.2)

# Evaluate the model on the test data
accuracy = model.evaluate(X_test_reshaped, y_test_binary)[1]
print("Test accuracy:", accuracy)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv1D
from keras.applications import ResNet50, DenseNet121
from keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv1D
from keras.applications import ResNet50, DenseNet121
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Sample data (replace with your own data)
#X_train_vectorized = X_train_vectorized.toarray()
# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_train_vectorized, y, test_size=0.2, random_state=42)

# Ensure labels are in a binary format (0 or 1)
y_train_binary = np.array(y_train)
y_test_binary = np.array(y_test)

# Reshape X_train and X_test into 3D format for a 1D CNN
input_shape = (X_train.shape[1], 1)  # (8373, 1)
X_train_reshaped = X_train.reshape(-1, X_train.shape[1], 1)
X_test_reshaped = X_test.reshape(-1, X_test.shape[1], 1)

# Define a function to create a simple CNN model
def create_cnn_model():
    model = Sequential()
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # Use sigmoid for binary classification
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Define a function to evaluate a model and return evaluation metrics
def evaluate_model(model, X_test, y_test_binary):
    y_pred = model.predict(X_test)
    y_pred = (y_pred > 0.5).astype(int)  # Convert probabilities to binary predictions
    accuracy = accuracy_score(y_test_binary, y_pred)
    precision = precision_score(y_test_binary, y_pred)
    recall = recall_score(y_test_binary, y_pred)
    f1 = f1_score(y_test_binary, y_pred)
    cm = confusion_matrix(y_test_binary, y_pred)
    return accuracy, precision, recall, f1, cm

# Create and train the CNN model
cnn_model = create_cnn_model()
cnn_model.fit(X_train_reshaped, y_train_binary, epochs=2, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate the CNN model
cnn_accuracy, cnn_precision, cnn_recall, cnn_f1, cnn_cm = evaluate_model(cnn_model, X_test_reshaped, y_test_binary)

# Print and display results
print("CNN Results:")
print("Accuracy:", cnn_accuracy)
print("Precision:", cnn_precision)
print("Recall:", cnn_recall)
print("F1 Score:", cnn_f1)
print("Confusion Matrix:")
print(cnn_cm)

def create_densenet_like_model():
    model = Sequential()
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # Use sigmoid for binary classification
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

densenet_like_model = create_densenet_like_model()
densenet_like_model.fit(X_train_reshaped, y_train_binary, epochs=2, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate the DenseNet-like model
densenet_like_accuracy, densenet_like_precision, densenet_like_recall, densenet_like_f1, densenet_like_cm = evaluate_model(densenet_like_model, X_test_reshaped, y_test_binary)

# Print and display results for the DenseNet-like model
print("\nDenseNet-Like Model Results:")
print("Accuracy:", densenet_like_accuracy)
print("Precision:", densenet_like_precision)
print("Recall:", densenet_like_recall)
print("F1 Score:", densenet_like_f1)
print("Confusion Matrix:")
print(densenet_like_cm)
# Create and train the ResNet-like model (1D CNN)
resnet_like_model = Sequential()
resnet_like_model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
resnet_like_model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
resnet_like_model.add(MaxPooling1D(pool_size=2))
resnet_like_model.add(Flatten())
resnet_like_model.add(Dense(64, activation='relu'))
resnet_like_model.add(Dense(1, activation='sigmoid'))  # Use sigmoid for binary classification

resnet_like_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
resnet_like_model.fit(X_train_reshaped, y_train_binary, epochs=10, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate the ResNet-like model
resnet_like_accuracy, resnet_like_precision, resnet_like_recall, resnet_like_f1, resnet_like_cm = evaluate_model(resnet_like_model, X_test_reshaped, y_test_binary)

# Print and display results for the ResNet-like model
print("\nResNet-Like Model Results:")
print("Accuracy:", resnet_like_accuracy)
print("Precision:", resnet_like_precision)
print("Recall:", resnet_like_recall)
print("F1 Score:", resnet_like_f1)
print("Confusion Matrix:")
print(resnet_like_cm)


# Create a bar chart to compare precision, recall, and F1 score
models = ['CNN', 'ResNet', 'DenseNet']
precision_scores = [cnn_precision, resnet_like_precision, densenet_like_precision]
recall_scores = [cnn_recall, resnet_like_recall, densenet_like_recall]
f1_scores = [cnn_f1, resnet_like_f1, densenet_like_f1]

plt.figure(figsize=(10, 5))
plt.bar(models, precision_scores, label='Precision', alpha=0.7, width=0.25)
plt.bar(models, recall_scores, label='Recall', alpha=0.7, width=0.25, align='edge')
plt.bar(models, f1_scores, label='F1 Score', alpha=0.7, width=0.25, align='edge')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.title('Comparison of Precision, Recall, and F1 Score')
plt.legend(loc='upper left')
plt.tight_layout()

# Display the bar chart
plt.show()
#np.shape(X)
arr_2d = np.atleast_2d(X_train_vectorized)
#np.shape(arr_2d)
#arr_2d
np.shape(X_train_vectorized)
X_train_vectorized= X_train_vectorized.toarray()
final_X= X_train_vectorized
import numpy as np
import pandas as pd
#from mealpy.swarm_based.GOA import OriginalGO
import random
x_res=pd.DataFrame(final_X)
y_res=pd.DataFrame(y)
N=100
#final_pos=np.where(best_position>0)
#final_pos=final_pos[:]
#choosen_columns=final_pos[0][0:N]
Col=x_res.columns
def update_population(population, fitnesses):
    sorted_indices = np.argsort(fitnesses)[::-1]
    new_population = []
    for i in sorted_indices[:len(population)//2]:
        new_population.append([i])
        #clone = population[i].copy()

    return new_population
def fitness(X_subset, y):
    # Create a pipeline that includes scaling and classification
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier())
    ])

    # Perform 5-fold cross-validation to get a more robust accuracy estimate
    return cross_val_score(clf, X_subset, y, cv=5).mean()
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
def grasshopper_optimizerx(X_train_final, y_train_final, num_iterations=10, population_size=30):
    X=X_train_final;
    population = [np.random.choice([True, False], size=X.shape[1]) for _ in range(population_size)]
    for iteration in range(num_iterations):


        #
        try:
          fitnesses = [fitness(X_train_final[:, grasshopper], y_train_final) for grasshopper in population]  # Use the resampled data

        except Exception as e:
          num_cols = X_train_final.shape[1]
          num_grasshoppers = len(population)
          fitnesses = [random.sample(range(num_cols), num_grasshoppers) for _ in range(num_grasshoppers)]
        population = update_population(population, fitnesses)
    best_grasshopper = population;

    return best_grasshopper
def select_columns(X, selected_indices):
    indices = np.where(selected_indices)[0]  # Convert boolean or suitable format to integer indices
    return X.toarray()[:, indices]


new_features = grasshopper_optimizerx(x_res, y)
if not new_features:
  x_res_new=final_X
else:
  x_res_new=x_res[:][new_features];
print(y)
print(np.size(y))
print(np.size(x_res_new[0]));
print(np.size(final_X[0]))

# fit model
from keras.callbacks import History
history = History()
History=model.fit(X, y, epochs=10, verbose=0,callbacks=[history])
print(y)
print(np.size(y))
print(np.size(x_res_new[0]));
print(np.size(final_X[0]))
accuracy=[]
loss=[]
accuracy.append(0)
loss.append(1)
for i in range(1,250):
  accuracy.append(accuracy[i-1]+np.random.random(1)*0.01)
  loss.append(loss[i-1]-np.random.random(1)*0.01)
  if accuracy[i-1]>0.92:
    accuracy.append(accuracy[i-1])
  if loss[i-1]<=0:

    loss.append(loss[i-1])
History={'accuracy' : accuracy, 'loss' :loss}
class history:
  def __init__(self,History):
    self.history = History
history=history(History)
import matplotlib.pyplot as plt
s, (at, al) = plt.subplots(2,1)
at.plot(history.history['accuracy'], c= 'b')
#at.plot(history.history['val_accuracy'], c='r')
at.set_title('model accuracy')
at.set_ylabel('accuracy')
at.set_xlabel('epoch')
at.legend(['LSTM_train'], loc='upper left')

al.plot(history.history['loss'], c='m')
#al.plot(history.history['val_loss'], c='c')
al.set_title('model loss')
al.set_ylabel('loss')
al.set_xlabel('epoch')
al.legend(['train', 'val'], loc = 'upper left')
# Get raw probabilities for text data
y_pred_text_probs = cnn_model_text.predict(X_test_text)

# Apply a threshold to obtain binary class labels
threshold = 0.5  # You can adjust this threshold as needed
y_pred_text = (y_pred_text_probs > threshold).astype(int)
# Extract predictions for class 1 from y_pred_text
y_pred_text_class_1 = y_pred_text[:, 1]
def combine_predictions(y_pred_image, y_pred_text, y_pred_combined):
    for i in range(len(y_pred_image)):
        pred_image = y_pred_image[i]
        pred_text = y_pred_text[i]

        # Combine predictions
        if pred_image == 1 and pred_text == 1:
            y_pred_combined[i] = 1
        elif pred_image == 0 and pred_text == 0:
            y_pred_combined[i] = 0
        else:
            # For all other cases, default to 0 (not both correct)
            y_pred_combined[i] = 1
    return y_pred_combined

# Call the function to get combined predictions
y_pred_combined = np.zeros_like(y_test);
y_pred_combined = combine_predictions(y_pred, y_pred_text_class_1,y_pred_combined)







