import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dense, Masking

def create_bilstm_classifier(input_shape, num_classes):
    """
    Creates a Bidirectional LSTM model for gesture classification.

    Args:
        input_shape (tuple): Shape of the input data (sequence_length, num_features).
        num_classes (int): Number of output classes.

    Returns:
        A Keras Sequential model.
    """
    model = Sequential([
        # Input layer with masking to handle variable-length sequences
        # The mask_value 0.0 assumes that padding is done with zeros.
        Input(shape=input_shape, name='input_layer'),
        Masking(mask_value=0.0, name='masking_layer'),
        
        # First BiLSTM layer
        Bidirectional(LSTM(64, return_sequences=True, name='bilstm_1'), name='bidirectional_1'),
        
        # Second BiLSTM layer
        Bidirectional(LSTM(64, return_sequences=False, name='bilstm_2'), name='bidirectional_2'),
        
        # Dense layer with ReLU activation
        Dense(64, activation='relu', name='dense_1'),
        
        # Output layer with softmax activation for classification
        Dense(num_classes, activation='softmax', name='output_layer')
    ])
    
    model.summary()
    return model

if __name__ == '__main__':
    # Example usage:
    # Define some dummy parameters
    SEQUENCE_LENGTH = 50  # Max number of frames in a sequence
    NUM_FEATURES = 21 * 3 # 21 landmarks, each with x, y, z
    NUM_CLASSES = 10      # e.g., 10 different signs

    # Create the model
    model = create_bilstm_classifier(input_shape=(SEQUENCE_LENGTH, NUM_FEATURES), num_classes=NUM_CLASSES)
    
    # You can now compile this model and train it.
    # Example compilation:
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])