from flask import Flask,render_template_string,request
import os
import numpy as np
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

app = Flask(__name__)

UPLOAD_FOLDER="uploads"
os.makedirs(UPLOAD_FOLDER,exist_ok=True)

# Load trained model
model = load_model("hybrid_cnn_vgg16_final.h5")

# SAME CLASS ORDER USED IN TRAINING
CLASS_NAMES = [
    "Bacterial spot",
    "Black rot",
    "Common rust",
    "Powdery mildew",
    "Septoria leaf spot",
    "Normal"
]

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Plant Disease Prediction</title>
<style>
body{
font-family:Arial;
text-align:center;
padding:40px;
background:#f5fff5;
}
.container{
background:white;
padding:30px;
width:500px;
margin:auto;
border-radius:20px;
box-shadow:0 0 20px rgba(0,0,0,.15);
}
h1{
color:green;
}
img{
width:300px;
margin-top:20px;
border-radius:15px;
}
button{
padding:12px 30px;
background:green;
color:white;
border:none;
border-radius:10px;
font-size:18px;
cursor:pointer;
}
</style>
</head>
<body>

<div class="container">
<h1>Plant Leaf Disease Prediction</h1>

<form method="POST"
enctype="multipart/form-data"
action="/predict">

<input type="file"
name="image"
required><br><br>

<button type="submit">
Predict
</button>

</form>

{% if prediction %}
<hr>
<h2>Prediction: {{prediction}}</h2>
<h3>Confidence: {{confidence}} %</h3>

<img src="{{img_path}}">
{% endif %}

</div>

</body>
</html>
"""

def predict_leaf(path):

    img=cv2.imread(path)
    img=cv2.resize(img,(128,128))

    img=np.expand_dims(img,axis=0)
    img=preprocess_input(img)

    pred=model.predict(img,verbose=0)

    class_index=np.argmax(pred)
    confidence=float(np.max(pred)*100)

    disease=CLASS_NAMES[class_index]

    return disease,round(confidence,2)


@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/predict",methods=["POST"])
def predict():

    file=request.files["image"]

    filepath=os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    disease,confidence= predict_leaf(filepath)

    return render_template_string(
        HTML,
        prediction=disease,
        confidence=confidence,
        img_path=filepath
    )


if __name__=="__main__":
    app.run(debug=True)