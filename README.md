# 🎯 Action Recognition using CNN + LSTM

An **image-based action recognition system** using a **CNN + LSTM architecture**, trained on the Stanford-40 Action Dataset. This project includes a trained deep learning model, a REST API deployed on Modal.com, and a modern React frontend.

---

## 👤 Author

- **Name:** Syed Mozamil Shah  
- **Registration ID:** 221418

---

## 📌 Project Overview

This project implements an end-to-end action recognition pipeline that:

1. Takes a **single image as input**
2. Extracts spatial features using **CNN (ResNet50)**
3. Processes features through **LSTM** for classification
4. Predicts the **human action** being performed in the image

The model is deployed as a **REST API** on Modal.com with GPU acceleration and includes a **React frontend** for easy interaction.

---

## 🎯 Model Performance

| Metric | Value |
|--------|-------|
| **Architecture** | CNN (ResNet50) + LSTM |
| **Test Accuracy** | ~85% |
| **Number of Classes** | 8 |
| **Input Size** | 224 × 224 pixels |
| **Training Epochs** | 40-50 (with Early Stopping) |
| **Optimizer** | Adam |
| **Loss Function** | Categorical Cross-Entropy |

---

## 🗂 Dataset

- **Dataset:** Stanford-40 Action Recognition Dataset
- **Type:** Image-based (single frame classification)
- **Selected Actions (8 classes):**

| Action | Description |
|--------|-------------|
| 🏃 **running** | Person running |
| 🧗 **climbing** | Person climbing |
| 📖 **reading** | Person reading |
| 🥤 **drinking** | Person drinking |
| 👏 **applauding** | Person clapping/applauding |
| 👋 **waving_hands** | Person waving |
| 🪥 **brushing_teeth** | Person brushing teeth |
| 🚴 **riding_a_bike** | Person riding a bicycle |

> A subset of 8 actions was selected to improve model generalization and achieve higher accuracy.

---

## ⚙️ Model Architecture

```
Input Image (224x224x3)
        ↓
┌─────────────────────────────┐
│   CNN Feature Extractor     │
│   (ResNet50 - Pre-trained)  │
│   - ImageNet weights        │
│   - Frozen base layers      │
└─────────────────────────────┘
        ↓
    Feature Vector
        ↓
┌─────────────────────────────┐
│   Reshape to Sequence       │
│   (for LSTM input)          │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│   LSTM Layer                │
│   - 128 units               │
│   - Sequence modeling       │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│   Dense Layers              │
│   - Dropout (0.5)           │
│   - Softmax (8 classes)     │
└─────────────────────────────┘
        ↓
    Predicted Action
```

---

## 📁 Project Structure

```
Action Recognition using CNN and LSTM/
├── main.ipynb                              # Training notebook (Google Colab)
├── modal_app.py                            # Modal.com deployment script
├── test_api.py                             # API testing script
├── README.md                               # This file
├── istockphoto-1420515189-612x612.jpg      # Sample test image
│
├── action_recognition_modal_package/       # Model package
│   ├── action_cnn_lstm.h5                  # Trained model weights
│   ├── class_names.json                    # Class label mappings
│   └── requirements.txt                    # Python dependencies
│
└── frontend/                               # React frontend
    ├── package.json
    ├── public/
    │   └── index.html
    └── src/
        ├── index.js
        ├── App.js
        └── App.css
```

---

## 🚀 Quick Start

### Option 1: Use the Live API

The model is deployed and ready to use:

**API Endpoint:** `https://syedmozamilsherazi--action-recognition-api-web-app.modal.run`

#### Test with cURL:
```bash
curl -X POST "https://syedmozamilsherazi--action-recognition-api-web-app.modal.run/predict" \
  -F "file=@your_image.jpg"
```

#### Response:
```json
{
  "success": true,
  "predicted_action": "running",
  "confidence": 0.945,
  "all_predictions": {
    "running": 0.945,
    "climbing": 0.023,
    ...
  }
}
```

### Option 2: Run the Frontend Locally

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start development server
npm start
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/classes` | List available action classes |
| `POST` | `/predict` | Upload image for prediction |
| `POST` | `/predict/base64` | Send base64-encoded image |

### POST /predict

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` (image file)

**Response:**
```json
{
  "success": true,
  "predicted_action": "running",
  "confidence": 0.9453,
  "all_predictions": {
    "running": 0.9453,
    "drinking": 0.0234,
    "climbing": 0.0156,
    ...
  }
}
```

---

## 🔧 Deployment

### Deploy to Modal.com

1. Install Modal CLI:
   ```bash
   pip install modal
   modal token new
   ```

2. Deploy the app:
   ```bash
   modal deploy modal_app.py
   ```

The deployment uses:
- **GPU:** NVIDIA T4
- **Python:** 3.11
- **Framework:** TensorFlow 2.18.0 with CUDA

---

## 📊 Training Details

### Data Split
| Set | Percentage |
|-----|------------|
| Training | 70% |
| Validation | 10% |
| Testing | 20% |

### Training Configuration
- **Batch Size:** 32
- **Initial Learning Rate:** 0.001
- **Optimizer:** Adam with learning rate reduction
- **Early Stopping:** Patience of 6 epochs on validation accuracy
- **Image Augmentation:** Normalization (1/255)

### Callbacks Used
1. **EarlyStopping** - Prevents overfitting
2. **ReduceLROnPlateau** - Adaptive learning rate

---

## 🛠 Technologies Used

### Backend
- **TensorFlow 2.18.0** - Deep learning framework
- **Keras 3.7.0** - High-level neural network API
- **FastAPI** - REST API framework
- **Modal.com** - Serverless GPU deployment

### Frontend
- **React 18** - UI library
- **CSS3** - Styling with modern design

### Model
- **ResNet50** - Pre-trained CNN for feature extraction
- **LSTM** - Sequence modeling layer
- **ImageNet** - Pre-trained weights

---

## 📝 Notebook Workflow

The `main.ipynb` notebook includes:

1. **Data Loading** - Mount Google Drive and copy dataset
2. **Data Filtering** - Select 8 action classes from Stanford-40
3. **Data Preprocessing** - Image normalization and splitting
4. **Model Building** - CNN (ResNet50) + LSTM architecture
5. **Training** - With early stopping and LR reduction
6. **Evaluation** - Test set accuracy and metrics
7. **Visualization** - Loss and accuracy plots
8. **Model Export** - Save as `.h5` file
9. **Packaging** - Create deployment ZIP

---

## 🎓 Key Learning Outcomes

- ✅ CNN + LSTM integration for image classification
- ✅ Transfer learning with pre-trained ResNet50
- ✅ Handling overfitting with early stopping and dropout
- ✅ REST API development with FastAPI
- ✅ Cloud deployment with GPU acceleration
- ✅ React frontend development

---

## 📄 License

This project is created for educational purposes as part of coursework.

---

## 🙏 Acknowledgments

- **Stanford-40 Dataset** - Stanford Vision Lab
- **TensorFlow/Keras** - Google Brain Team
- **Modal.com** - Serverless GPU infrastructure
- **ResNet50** - Microsoft Research

---

## 📞 Contact

For questions or feedback, please reach out to the author.

**Syed Mozamil Shah** | 221418@students.au.edu.pk | syedmozamilshah99@gmail.com
