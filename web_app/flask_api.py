from flask import Flask, request, jsonify
import numpy as np
from utils.helpers import predict_label, translate_to_sentence

app = Flask(__name__)

@app.route('/inference', methods=['POST'])
def inference():
    data = request.get_json()
    
    if 'landmarks' not in data:
        return jsonify({"error": "No landmarks provided"}), 400
    
    landmarks = np.array(data['landmarks'])
    
    # Predict the gesture label
    label = predict_label(landmarks)
    
    # Translate the label to a full sentence
    sentence = translate_to_sentence(label)
    
    return jsonify({"label": label, "sentence": sentence})

if __name__ == '__main__':
    app.run(debug=True)