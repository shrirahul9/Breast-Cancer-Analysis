# Breast-Cancer-Analysis

An AI-powered web application that detects **Invasive Ductal Carcinoma (IDC)** in breast histopathology images using Deep Learning. The application allows users to upload histopathology images and receive cancer detection predictions with confidence scores through an interactive Flask-based web interface.

## 📌 Project Overview

Breast cancer is one of the most common cancers worldwide, and early detection plays an important role in improving patient outcomes.

This project uses a deep learning-based image classification approach to analyze breast histopathology images and classify them into two categories:

- **IDC (Cancerous):** Images containing invasive ductal carcinoma.
- **Non-IDC (Healthy):** Images without invasive ductal carcinoma.

The trained model is integrated into a Flask web application, enabling users to upload images and obtain predictions along with class probabilities and confidence scores.

## ✨ Key Features

- **Deep Learning-Based Classification:** Identifies cancerous and non-cancerous histopathology images.
- **Image Upload:** Supports PNG, JPG, JPEG, BMP, and TIFF formats.
- **Real-Time Prediction:** Generates predictions through a web interface.
- **Confidence Scores:** Displays prediction confidence and class-wise probabilities.
- **Flask Web Integration:** Provides an accessible interface for interacting with the trained model.
- **Health Check Endpoint:** Includes an endpoint to check application and model status.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep Learning model |
| Flask | Web application and API |
| Pillow (PIL) | Image processing |
| NumPy | Numerical operations |
| HTML, CSS, JavaScript | Frontend interface |

## 📂 Project Structure

```text
Breast-Cancer-Detection/
│
├── app/
│   ├── app.py                 # Flask web application
│   └── templates/
│       └── index.html         # Web interface
│
├── src/
│   └── predict.py             # Model prediction logic
│
├── models/
│   └── breast_cancer_model.pth
│                               # Trained model weights
│
├── uploads/                    # Uploaded images
│
├── train.py                    # Model training script
├── requirements.txt            # Project dependencies
└── README.md
```

*Note: The structure above represents the expected project organization.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Breast-Cancer-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Breast-Cancer-Detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app/app.py
```

### 5. Access the Web Application

Open your browser and visit:

```text
http://localhost:5000
```

Upload a breast histopathology image to receive a prediction.

## 🔍 Prediction Output

The application returns a structured prediction containing:

| Output | Description |
|---|---|
| Classification | IDC or Non-IDC |
| Confidence Score | Confidence percentage of the predicted class |
| Healthy Probability | Probability of the Non-IDC class |
| Cancer Probability | Probability of the IDC class |

## 🔗 API Endpoint

**POST `/predict`**

Accepts an uploaded histopathology image and returns a JSON response containing the prediction.

Example response:

```json
{
  "success": true,
  "prediction": {
    "is_cancer": true,
    "class_name": "IDC",
    "confidence": 96.45,
    "probabilities": {
      "healthy": 3.55,
      "cancer": 96.45
    }
  }
}
```

**GET `/health`**

Checks application health and model availability.

## 🎯 Project Objective

The primary objective of this project is to explore the application of Artificial Intelligence and Deep Learning in medical image analysis by developing an accessible image classification system for breast cancer detection.

It demonstrates the integration of machine learning models with web technologies to build an end-to-end AI application.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a clinically validated diagnostic tool and should not be used as a substitute for professional medical evaluation or diagnosis.

## 👨‍💻 Author

**Rahul Rabha**

Computer Science & Engineering

GitHub: [Your GitHub Profile](https://github.com/shrirahul9)

---

⭐ If you find this project interesting, consider giving the repository a star!
