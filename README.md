# Hybrid CNN-VGG16 Based Crop Disease Detection and Risk Assessment System

## Overview

This project is a deep learning-based web application developed using Flask and TensorFlow for automatic crop leaf disease detection. The system combines a custom Convolutional Neural Network (CNN) with the VGG16 architecture to improve classification accuracy.

After uploading a crop leaf image, the application predicts the disease type, calculates the confidence score, estimates the crop risk level, and provides recommendations including disease causes, prevention methods, and treatment suggestions.

The prediction history is stored in a SQLite database for future reference.

---

## Features

* Hybrid CNN + VGG16 Deep Learning Model
* Flask-based Web Interface
* Crop Leaf Disease Classification
* Disease Confidence Score
* Risk Level Prediction
* Prevention and Treatment Recommendations
* Prediction History Storage using SQLite
* Image Upload and Display
* Automatic Database Logging

---

## Diseases Supported

1. Bacterial spot
2. Black rot
3. Common rust
4. Powdery mildew
5. Septoria leaf spot
6. Normal (Healthy Leaf)

---

## Project Structure

```
Crop_Disease_Detection/
│
├── app.py
├── crop.db
├── hybrid_cnn_vgg16_final.h5
├── vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── Bacterial spot/
│   ├── Black rot/
│   ├── Common rust/
│   ├── Powdery mildew/
│   ├── Septoria leaf spot/
│   └── Normal/
│
├── uploads/
│
├── templates/
│   ├── index.html
│   ├── prediction.html
│   └── database.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── training/
    └── train.py
```

---

## System Requirements

### Software

* Python 3.10 or above
* Flask
* TensorFlow / Keras
* OpenCV
* NumPy
* Matplotlib
* Scikit-learn
* SQLite3

### Hardware

* Intel i5 Processor or above
* 8 GB RAM (Minimum)
* 20 GB Free Storage
* GPU (Optional for Training)

---

## Model Architecture

### Custom CNN Branch

* Conv2D (32 Filters)
* MaxPooling2D
* Conv2D (64 Filters)
* MaxPooling2D
* Conv2D (128 Filters)
* MaxPooling2D
* Flatten Layer

### VGG16 Branch

* Pre-trained VGG16 Feature Extractor
* ImageNet Weights (without top layers)
* Frozen Layers

### Feature Fusion

* Concatenation Layer
* Dense (512)
* Dense (256)
* Softmax Output Layer

---

## Training Procedure

1. Dataset Loading
2. Data Augmentation
3. CNN Feature Extraction
4. VGG16 Feature Extraction
5. Feature Fusion
6. Model Training
7. Validation
8. Model Saving
9. Performance Evaluation

The final trained model is saved as:

```
hybrid_cnn_vgg16_final.h5
```

---

## Running the Application

### Step 1

Install required libraries:

```
pip install -r requirements.txt
```

### Step 2

Place the trained model file:

```
hybrid_cnn_vgg16_final.h5
```

inside the project directory.

### Step 3

Run the Flask server:

```
python app.py
```

### Step 4

Open your browser and navigate to:

```
http://127.0.0.1:5000
```

---

## Database


The application stores every prediction in SQLite.

Table Name:

```
predictions
```

Fields:

* id
* image_name
* disease
* confidence
* risk_category
* recommendation_text
* risk_percentage
* time

---

## Risk Assessment Logic

For Dataset contact to this mail champareddy19@gmail.com

| Disease            | Confidence      | Risk   |
| ------------------ | --------------- | ------ |
| Normal             | Any             | Low    |
| Black rot          | ≥ 85%           | High   |
| Bacterial spot     | ≥ 85%           | High   |
| Septoria leaf spot | ≥ 80%           | High   |
| Common rust        | ≥ 75%           | Medium |
| Powdery mildew     | ≥ 75%           | Medium |
| Others             | Below Threshold | Low    |

---

## Libraries Used

* Flask
* TensorFlow
* Keras
* NumPy
* OpenCV
* Matplotlib
* Scikit-learn
* SQLite3
* Googletrans
* gTTS
* SpeechRecognition

---

## Future Enhancements

* Real-time camera detection
* Mobile application support
* Multi-language voice output
* Cloud deployment
* Farmer advisory chatbot
* Disease severity estimation

---

## Authors

Developed as an academic deep learning project for intelligent crop disease diagnosis and agricultural risk assessment using Hybrid CNN and VGG16 architectures.

Champakam N