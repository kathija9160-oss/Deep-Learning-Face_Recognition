from flask import Flask, render_template, request, jsonify
import face_recognition
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

KNOWN_FOLDER = "known_faces"
os.makedirs(KNOWN_FOLDER, exist_ok=True)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Upload 3 photos with names
@app.route("/register", methods=["POST"])
def register():

    for i in range(1, 4):
        name = request.form.get(f"name{i}", "").strip()
        photo = request.files.get(f"photo{i}")

        if not name or not photo or not photo.filename:
            return "Please enter all 3 names and upload all 3 photos."

        safe_name = secure_filename(name)

        if not safe_name:
            return "Invalid name."

        image = face_recognition.load_image_file(photo)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) == 0:
            return f"No face found in photo {i}."

        path = os.path.join(KNOWN_FOLDER, safe_name + ".jpg")
        cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    return "3 Photos Registered Successfully!"


# Face recognition
@app.route("/recognize", methods=["POST"])
def recognize():

    file = request.files["photo"]

    image = face_recognition.load_image_file(file)
    unknown_faces = face_recognition.face_encodings(image)

    if len(unknown_faces) == 0:
        return jsonify({"name": "No Face Detected"})

    unknown_encoding = unknown_faces[0]

    known_encodings = []
    known_names = []

    for filename in os.listdir(KNOWN_FOLDER):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(KNOWN_FOLDER, filename)
            known_image = face_recognition.load_image_file(path)

            encodings = face_recognition.face_encodings(known_image)

            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0])

    if not known_encodings:
        return jsonify({"name": "No Registered Photos"})

    distances = face_recognition.face_distance(
        known_encodings, unknown_encoding
    )

    best_match = np.argmin(distances)

    if distances[best_match] < 0.50:
        result = known_names[best_match]
    else:
        result = "Unknown Person"

    return jsonify({"name": result})


if __name__ == "__main__":
    app.run(debug=False,use_reloader=False)