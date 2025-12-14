# app.py (Début)
import os
import numpy as np
from flask import Flask, request, jsonify

# IMPORTS COMPATIBLES TF 2.15 (VERSION STABLE)
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from transformers import TFGPT2LMHeadModel, GPT2Tokenizer
app = Flask(__name__)

# --- CHARGEMENT DES MODÈLES (Au démarrage) ---
print("⏳ Chargement de VGG16 (Image)...")
vgg_model = VGG16(weights='imagenet')

print("⏳ Chargement de GPT-2 (Texte)...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt_model = TFGPT2LMHeadModel.from_pretrained("gpt2", pad_token_id=tokenizer.eos_token_id, use_safetensors=False)

# --- ROUTES API ---
@app.route('/predict-image', methods=['POST'])
def predict_image():
    if 'image' not in request.files: return jsonify({'error': 'No image'}), 400
    
    file = request.files['image']
    path = os.path.join("/tmp", file.filename)
    file.save(path)
    
    # Inférence VGG16
    img = load_img(path, target_size=(224, 224))
    x = preprocess_input(np.expand_dims(img_to_array(img), axis=0))
    decoded = decode_predictions(vgg_model.predict(x), top=3)[0]
    
    os.remove(path)
    return jsonify({'top_prediction': decoded[0][1], 'confidence': float(decoded[0][2])})

@app.route('/generate-text', methods=['POST'])
def generate_text():
    prompt = request.json.get('text', 'Hello AI')
    inputs = tokenizer.encode(prompt, return_tensors='tf')
    outputs = gpt_model.generate(inputs, max_length=100, num_return_sequences=1)
    return jsonify({'generated_text': tokenizer.decode(outputs[0], skip_special_tokens=True)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)