from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)

# jika model ada di folder yang sama dengan server.py
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_btc.h5")
model = tf.keras.models.load_model(MODEL_PATH)

@app.route('/')
def home():
    return "✅ BTC Forecast API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        # expect {"input": [x1, x2, ...]}
        x_input = np.array(data['input']).reshape(1, -1)
        prediction = model.predict(x_input)
        return jsonify({'prediction': prediction.tolist()})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
