from tensorflow.keras import layers, models

def create_cnn_bilstm(input_shape, num_classes):
    # CNN model
    cnn_input = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation='relu')(cnn_input)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Flatten the output from CNN
    x = layers.Flatten()(x)
    
    # Reshape for BiLSTM
    x = layers.Reshape((-1, 128))(x)  # Assuming the output shape is compatible for BiLSTM
    
    # BiLSTM layers
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    
    # Dense layer with ReLU activation
    x = layers.Dense(64, activation='relu')(x)
    
    # Output layer with softmax activation
    output = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = models.Model(inputs=cnn_input, outputs=output)
    
    return model

# Example usage
if __name__ == "__main__":
    input_shape = (64, 64, 3)  # Example input shape (height, width, channels)
    num_classes = 10  # Example number of classes
    model = create_cnn_bilstm(input_shape, num_classes)
    model.summary()  # Display the model architecture