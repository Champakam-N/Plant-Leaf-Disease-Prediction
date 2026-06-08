from flask import Flask, render_template, request, jsonify, send_from_directory
import sqlite3, time, os, json
from datetime import datetime
import numpy as np
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

from googletrans import Translator
from gtts import gTTS
import speech_recognition as sr

translator = Translator()

app = Flask(__name__)

# ================= CONFIG =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR,"crop.db")

UPLOAD_FOLDER="uploads"
os.makedirs(UPLOAD_FOLDER,exist_ok=True)

LAST_SPEECH_TEXT="Prediction not done yet"
LAST_ENGLISH_TEXT=""
LAST_DISPLAY_TEXT=""

# ================= LOAD MODEL =================
image_model=load_model(
"hybrid_cnn_vgg16_final.h5"
)

CLASS_NAMES=[
"Bacterial spot",
"Black rot",
"Common rust",
"Powdery mildew",
"Septoria leaf spot",
"Normal"
]

# ================= RECOMMENDATIONS =================
DISEASE_RECOMMENDATIONS = {
    "Bacterial spot": {
        "cause": "Bacterial infection due to warm and humid conditions",
        "prevention": [
            "Use certified disease-free seeds",
            "Avoid overhead irrigation",
            "Ensure proper field drainage"
        ],
        "treatment": [
            "Apply copper-based bactericides",
            "Remove infected plant debris",
            "Practice crop rotation"
        ]
    },

    "Black rot": {
        "cause": "Fungal infection caused by Xanthomonas bacteria",
        "prevention": [
            "Avoid planting in infected soil",
            "Maintain proper spacing between plants",
            "Use resistant crop varieties"
        ],
        "treatment": [
            "Apply appropriate fungicides",
            "Remove and destroy infected plants",
            "Avoid working in wet fields"
        ]
    },

    "Common rust": {
        "cause": "Fungal spores spread through wind",
        "prevention": [
            "Plant rust-resistant varieties",
            "Monitor crops regularly",
            "Ensure balanced fertilization"
        ],
        "treatment": [
            "Apply sulfur or triazole fungicides",
            "Remove affected leaves",
            "Improve air circulation"
        ]
    },

    "Powdery mildew": {
        "cause": "Fungal growth favored by dry days and cool nights",
        "prevention": [
            "Avoid excess nitrogen fertilizers",
            "Ensure good sunlight exposure",
            "Maintain plant spacing"
        ],
        "treatment": [
            "Apply neem oil or sulfur spray",
            "Use potassium bicarbonate solutions",
            "Remove infected leaves"
        ]
    },

    "Septoria leaf spot": {
        "cause": "Fungal disease due to prolonged leaf wetness",
        "prevention": [
            "Avoid wetting leaves during irrigation",
            "Use mulch to reduce soil splash",
            "Rotate crops yearly"
        ],
        "treatment": [
            "Apply chlorothalonil fungicide",
            "Remove infected leaves",
            "Destroy crop residues"
        ]
    },

    "Normal": {
        "cause": "Healthy crop condition",
        "prevention": [
            "Continue regular monitoring",
            "Maintain balanced irrigation",
            "Use recommended fertilizers"
        ],
        "treatment": [
            "No treatment required",
            "Maintain good agricultural practices"
        ]
    }
}


# ================= IMAGE BASED RISK =================
def risk_logic(
disease,
confidence
):

    if disease=="Normal":
        risk_category="Low"
        risk_percentage=10

    elif disease=="Black rot" and confidence>=85:
        risk_category="High"
        risk_percentage=85

    elif disease=="Bacterial spot" and confidence>=85:
        risk_category="High"
        risk_percentage=85

    elif disease=="Septoria leaf spot" and confidence>=80:
        risk_category="High"
        risk_percentage=80

    elif disease in [
      "Common rust",
      "Powdery mildew"
    ] and confidence>=75:

        risk_category="Medium"
        risk_percentage=60

    else:
        risk_category="Low"
        risk_percentage=25

    return risk_category,risk_percentage


# ================= DATABASE =================
def get_db():
    conn=sqlite3.connect(
       DB_NAME,
       check_same_thread=False
    )
    conn.row_factory=sqlite3.Row
    return conn


def init_db():

    db=get_db()

    db.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_name TEXT,
        disease TEXT,
        confidence REAL,
        risk_category TEXT,
        recommendation_text TEXT,
        risk_percentage REAL,
        time TEXT
    )
    """)

    db.commit()
    db.close()

init_db()

# ================= PREDICTION =================
def predict_disease(path):

    img=cv2.imread(path)
    img=cv2.resize(
       img,
       (128,128)
    )

    img=np.expand_dims(
       img,
       axis=0
    )

    img=preprocess_input(img)

    pred=image_model.predict(
      img,
      verbose=0
    )

    disease=CLASS_NAMES[
      np.argmax(pred)
    ]

    confidence=float(
      np.max(pred)*100
    )

    return disease,confidence


# ================= ROUTES =================
@app.route("/")
def index():
    return render_template(
      "index.html"
    )

@app.route("/prediction")
def prediction():
    return render_template(
        "prediction.html"
    )


@app.route("/predict",
methods=["POST"])
def predict():
    global LAST_SPEECH_TEXT
    global LAST_ENGLISH_TEXT
    global LAST_DISPLAY_TEXT

    image=request.files["image"]

    path=os.path.join(
      UPLOAD_FOLDER,
      image.filename
    )

    image.save(path)

    disease,confidence=\
    predict_disease(path)

    risk_category,\
    danger_risk=\
    risk_logic(
      disease,
      confidence
    )


    recommendation=\
    DISEASE_RECOMMENDATIONS.get(
      disease,
      {}
    )

    recommendation_text=json.dumps(
       recommendation
    )

    db=get_db()

    db.execute("""
    INSERT INTO predictions(
      image_name,
      disease,
      confidence,
      risk_category,
      recommendation_text,
      risk_percentage,
      time
    )
    VALUES(?,?,?,?,?,?,?)
    """,
    (
      image.filename,
      disease,
      round(confidence,2),
      risk_category,
      recommendation_text,
      danger_risk,
      datetime.now().strftime(
      "%Y-%m-%d %H:%M:%S"
      )
    ))

    db.commit()
    db.close()

    cause=\
    recommendation.get(
    "cause",""
    )

    prevention=\
    recommendation.get(
    "prevention",[]
    )

    treatment=\
    recommendation.get(
    "treatment",[]
    )

    prevention_text=". ".join(
       prevention
    )

    treatment_text=". ".join(
       treatment
    )

    LAST_ENGLISH_TEXT=(
    f"Disease detected is {disease}. "
    f"Confidence level is {round(confidence,2)} percent. "
    f"Risk category is {risk_category}. "
    f"Cause of disease is {cause}. "
    f"Prevention methods are {prevention_text}. "
    f"Treatment methods are {treatment_text}."
    )

    LAST_DISPLAY_TEXT=LAST_ENGLISH_TEXT
    LAST_SPEECH_TEXT=LAST_ENGLISH_TEXT

  
    return render_template(
"prediction.html",

image_name=image.filename,

disease=disease,
confidence=round(confidence,2),

risk_category=risk_category,
risk_percentage=danger_risk,

rec=recommendation,

filename=image.filename,

translated_text=LAST_ENGLISH_TEXT
)



@app.route("/uploads/<filename>")
def uploads(filename):

    return send_from_directory(
      UPLOAD_FOLDER,
      filename
    )

@app.route("/database")
def database():

    db=get_db()

    rows=db.execute(
    "SELECT * FROM predictions ORDER BY id DESC"
    ).fetchall()

    db.close()

    return render_template(
       "database.html",
       rows=rows
    )

if __name__=="__main__":
    app.run(debug=True)