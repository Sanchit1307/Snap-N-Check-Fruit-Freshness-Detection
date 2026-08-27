import os
import numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)


model = load_model("fruit_classifier.keras")

classes = ['fresh', 'stale', 'rotten']


UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


shelf_life_map = {
    "fresh": "5-7 days",
    "stale": "2-3 days",
    "rotten": "0-1 day (consume immediately or discard)"
}


storage_tips = {
    "fresh": "Store in refrigerator to extend freshness.",
    "stale": "Consume soon. Keep refrigerated.",
    "rotten": "Discard immediately to avoid contamination."
}


color_map = {
    "fresh": "green",
    "stale": "orange",
    "rotten": "red"
}


accuracy_data = {
    "epochs": list(range(1, 16)),
    "train_acc": [0.6353,0.7301,0.7658,0.7746,0.7981,0.7944,0.8038,0.8055,0.8183,0.8102,0.8247,0.8247,0.8247,0.8297,0.8301],
    "val_acc": [0.5029,0.5717,0.6119,0.6597,0.7132,0.7572,0.7285,0.7476,0.7801,0.7992,0.7686,0.8145,0.8260,0.8164,0.8317]
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocess
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)[0]
    probs = [round(float(p)*100,2) for p in predictions]

    index = np.argmax(predictions)
    label = classes[index]
    confidence = probs[index]

    
    expiry_info = shelf_life_map[label]
    tips = storage_tips[label]
    color = color_map[label]

    return render_template(
        'index.html',
        prediction_text=f"{label.upper()} ({confidence}%)",
        expiry_text=f"Estimated Shelf Life: {expiry_info}",
        tips_text=tips,
        color=color,
        image_path=filepath,
        probs=probs,
        accuracy_data=accuracy_data
    )


if __name__ == "__main__":
    app.run(debug=True)