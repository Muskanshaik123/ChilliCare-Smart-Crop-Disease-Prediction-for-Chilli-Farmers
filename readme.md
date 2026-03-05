# 🌶️ Smart Crop Disease Prediction (Chilli Farmers)

## 📌 Project Overview
Smart Crop Disease Prediction is a deep learning-based system that helps farmers detect diseases in chilli plant leaves using image analysis.

The project uses a **hybrid CNN architecture combining MobileNetV2 and EfficientNet-B0** to classify chilli leaf diseases. The model was trained using **transfer learning and hyperparameter tuning**, achieving **95.8% accuracy**.

A **Streamlit-based web application** allows users to upload leaf images and receive real-time disease predictions.

---

## 🚀 Key Features
- Automatic chilli leaf disease detection
- Hybrid CNN model (MobileNetV2 + EfficientNet-B0)
- Real-time prediction through web application
- Image upload interface
- High accuracy disease classification
- Lightweight and fast inference

---

## 🧠 Model Workflow
1. User uploads a chilli leaf image.
2. Image is resized to **224 × 224 pixels**.
3. **Stage 1 – MobileNetV2 Classifier**
   - Performs initial disease classification.
4. **Stage 2 – EfficientNet-B0 Detector**
   - Refines predictions for improved accuracy.
5. Final disease prediction is displayed to the user.

---

## 🛠️ Technologies Used
- **Python**
- **Deep Learning**
- **CNN (Convolutional Neural Networks)**
- **TensorFlow / Keras**
- **MobileNetV2**
- **EfficientNet-B0**
- **Streamlit**
- **NumPy**
---

## 📂 Project Structure

```
Smart-Crop-Disease-Prediction
│
├── chilli.py                      # Streamlit application
├── anomaly_detector.joblib        # Anomaly detection model
├── stage1_mobilenet_classifier.h5 # MobileNetV2 model
├── stage2_efficientnet_detector.h5# EfficientNet-B0 model
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/smart-crop-disease-prediction.git
```

Navigate to the project folder

```bash
cd smart-crop-disease-prediction
```

Install required dependencies

```bash
pip install streamlit tensorflow numpy opencv-python joblib
```

---

## ▶️ Run the Application

Run the Streamlit app

```bash
streamlit run chilli.py
```

Open the browser and go to

```
http://localhost:8501
```

Upload a chilli leaf image to get the disease prediction.

---

## 📊 Model Performance

| Metric | Value |
|------|------|
| Accuracy | **95.8%** |
| Architecture | MobileNetV2 + EfficientNet-B0 |
| Approach | Transfer Learning + Hyperparameter Tuning |

---

## 🌱 Future Improvements
- Add more crop disease datasets
- Deploy the application on cloud
- Mobile application integration
- Multi-language farmer interface

---

## 👩‍💻 Author
**Muskan Shaik**

---

## 📜 License
This project is created for educational and research purposes.
