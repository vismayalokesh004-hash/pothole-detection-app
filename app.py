import os
import uuid
from flask import Flask, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# Create uploads folder automatically
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO("runs/detect/train/weights/best.pt")

@app.route("/")
def home():
    return "API is running with YOLO 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save file
    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # Run YOLO prediction
    results = model(filepath)

    detections = []
    count = 0

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            detections.append({
                "class": model.names[cls],
                "confidence": round(conf, 3),
                "box": [round(x1,2), round(y1,2), round(x2,2), round(y2,2)]
            })
            count += 1

    return jsonify({
        "count": count,
        "detections": detections
    })

if __name__ == "__main__":
    app.run(debug=True)