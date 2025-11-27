import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report

from landmark_bilstm import create_bilstm_classifier

# --- Configuration ---
# Build paths relative to the script's location for robustness
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'landmarks')
MODELS_PATH = os.path.join(SCRIPT_DIR, 'checkpoints')
MAX_SEQ_LENGTH = 1  # Max number of frames per sequence
NUM_FEATURES = 2 * 21 * 3  # 2 hands * 21 landmarks * 3 coordinates (x, y, z)
TEST_SPLIT_SIZE = 0.2
VALIDATION_SPLIT_SIZE = 0.2
BATCH_SIZE = 32
EPOCHS = 100

# --- 1. Load Data ---
def load_data(data_path):
    sequences, labels = [], []
    for filename in os.listdir(data_path):
        if filename.endswith('.npz'):
            file_path = os.path.join(data_path, filename)
            with np.load(file_path) as npz_file:
                sequences.append(npz_file['data'])
                labels.append(str(npz_file['label']))
    return sequences, labels

print("Loading data...")
X, y = load_data(DATA_PATH)

# --- 2. Preprocess Data ---
# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
onehot_encoder = OneHotEncoder(sparse_output=False)
y_onehot = onehot_encoder.fit_transform(y_encoded.reshape(-1, 1))
NUM_CLASSES = len(label_encoder.classes_)

# Pad sequences
X_padded = pad_sequences(X, maxlen=MAX_SEQ_LENGTH, dtype='float32', padding='post', truncating='post')

# Reshape for single-frame sequences from images
if X_padded.ndim == 2:
    # This happens with single-frame data, shape is (samples, features)
    # Reshape to (samples, 1, features) for the BiLSTM layer
    X_padded = np.reshape(X_padded, (X_padded.shape[0], 1, X_padded.shape[1]))

# Ensure the number of features matches
if X_padded.shape[2] != NUM_FEATURES:
    raise ValueError(f"Feature mismatch! Expected {NUM_FEATURES} but found {X_padded.shape[2]}. Please regenerate data.")


print(f"Data shape: {X_padded.shape}")
print(f"Labels shape: {y_onehot.shape}")
print(f"Number of classes: {NUM_CLASSES}")
np.save('label_classes.npy', label_encoder.classes_) # Save classes for later use

# --- 3. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X_padded, y_onehot, test_size=TEST_SPLIT_SIZE, random_state=42, stratify=y_onehot
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=VALIDATION_SPLIT_SIZE, random_state=42, stratify=y_train
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# --- 4. Create and Compile Model ---
model = create_bilstm_classifier(input_shape=(MAX_SEQ_LENGTH, NUM_FEATURES), num_classes=NUM_CLASSES)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 5. Train Model ---
if not os.path.exists(MODELS_PATH):
    os.makedirs(MODELS_PATH)

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
model_checkpoint = ModelCheckpoint(
    filepath=os.path.join(MODELS_PATH, 'bilstm_best_model.keras'),
    save_best_only=True,
    monitor='val_accuracy',
    mode='max'
)

print("\nStarting training...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, model_checkpoint]
)

# --- 6. Evaluate Model ---
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Detailed classification report
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Save the label encoder classes for use in the app
np.save(os.path.join(MODELS_PATH, 'label_classes.npy'), label_encoder.classes_)

report = classification_report(y_true, y_pred, target_names=label_encoder.classes_)
print("\nClassification Report:")
print(report)