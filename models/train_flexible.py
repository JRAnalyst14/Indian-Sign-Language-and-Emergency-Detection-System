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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'landmarks')
MODELS_PATH = os.path.join(SCRIPT_DIR, 'checkpoints')
MAX_SEQ_LENGTH = 1
TEST_SPLIT_SIZE = 0.2
VALIDATION_SPLIT_SIZE = 0.2
BATCH_SIZE = 32
EPOCHS = 100

def load_and_normalize_data(data_path):
    """
    Load data and normalize feature sizes to handle both single-hand and two-hand gestures.
    """
    sequences, labels = [], []
    feature_counts = []
    
    for filename in os.listdir(data_path):
        if filename.endswith('.npz'):
            file_path = os.path.join(data_path, filename)
            with np.load(file_path) as npz_file:
                data = npz_file['data']
                label = str(npz_file['label'])
                
                # Check feature count
                if len(data.shape) == 2:  # (frames, features)
                    frames, features = data.shape
                    feature_counts.append(features)
                    sequences.append(data)
                    labels.append(label)
                else:
                    print(f"Skipping {filename}: unexpected shape {data.shape}")
    
    print(f"Feature counts found: {set(feature_counts)}")
    
    # Normalize all sequences to the maximum feature count
    max_features = max(feature_counts) if feature_counts else 63
    print(f"Normalizing all sequences to {max_features} features")
    
    normalized_sequences = []
    for seq in sequences:
        if seq.shape[1] < max_features:
            # Pad with zeros for single-hand gestures
            padding = np.zeros((seq.shape[0], max_features - seq.shape[1]))
            padded_seq = np.concatenate([seq, padding], axis=1)
            normalized_sequences.append(padded_seq)
        else:
            normalized_sequences.append(seq)
    
    return normalized_sequences, labels, max_features

print("Loading data...")
X, y, NUM_FEATURES = load_and_normalize_data(DATA_PATH)

# --- 2. Preprocess Data ---
# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
onehot_encoder = OneHotEncoder(sparse_output=False)
y_onehot = onehot_encoder.fit_transform(y_encoded.reshape(-1, 1))
NUM_CLASSES = len(label_encoder.classes_)

# Pad sequences
X_padded = pad_sequences(X, maxlen=MAX_SEQ_LENGTH, dtype='float32', padding='post', truncating='post')

# Reshape for single-frame sequences
if X_padded.ndim == 2:
    X_padded = np.reshape(X_padded, (X_padded.shape[0], 1, X_padded.shape[1]))

print(f"Data shape: {X_padded.shape}")
print(f"Labels shape: {y_onehot.shape}")
print(f"Number of classes: {NUM_CLASSES}")
print(f"Features per sample: {NUM_FEATURES}")

# Save classes for later use
np.save('label_classes.npy', label_encoder.classes_)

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
    filepath=os.path.join(MODELS_PATH, 'bilstm_flexible_model.keras'),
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

print(f"\nModel saved as: {os.path.join(MODELS_PATH, 'bilstm_flexible_model.keras')}")
print(f"Features per sample: {NUM_FEATURES}")
print(f"Supports both single-hand ({63} features) and two-hand ({126} features) gestures")
