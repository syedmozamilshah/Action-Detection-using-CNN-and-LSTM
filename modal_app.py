"""
Action Recognition API deployed on Modal.com
Uses CNN + LSTM model trained on Stanford-40 dataset
"""

import modal
from pathlib import Path

# Create Modal App
app = modal.App("action-recognition-api")

# Get the directory where modal_app.py is located
LOCAL_DIR = Path(__file__).parent

# Define the container image with required dependencies - using GPU
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libhdf5-dev")
    .pip_install(
        "tf_keras",
        "keras==3.7.0",
        "tensorflow[and-cuda]==2.18.0",
        "numpy<2.0",
        "pillow",
        "fastapi[standard]",
        "python-multipart",
        "h5py",
    )
    .env({
        "TF_CPP_MIN_LOG_LEVEL": "2",
        "TF_USE_LEGACY_KERAS": "1"
    })
    .add_local_file(
        str(LOCAL_DIR / "action_recognition_modal_package" / "action_cnn_lstm.h5"),
        remote_path="/root/action_cnn_lstm.h5",
        copy=True
    )
    .add_local_file(
        str(LOCAL_DIR / "action_recognition_modal_package" / "class_names.json"),
        remote_path="/root/class_names.json",
        copy=True
    )
)


@app.function(
    image=image,
    gpu="T4",  # Use NVIDIA T4 GPU
    scaledown_window=300,
    timeout=600,
)
@modal.asgi_app()
def web_app():
    """FastAPI web application for frontend integration"""
    from fastapi import FastAPI, File, UploadFile, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    import json
    import numpy as np
    from PIL import Image
    import io
    import os
    
    # Suppress TensorFlow warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_USE_LEGACY_KERAS'] = '1'
    
    # Use Keras 3 for loading models saved with Keras 3
    import keras

    # Load model and class names at startup
    print("Loading model for web endpoint...")
    
    # Load model - Keras 3 should handle the new format
    model = keras.models.load_model("/root/action_cnn_lstm.h5", compile=False)
    
    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    with open("/root/class_names.json", "r") as f:
        class_names = json.load(f)
    print(f"Model loaded! Classes: {class_names}")

    fastapi_app = FastAPI(
        title="Action Recognition API",
        description="Predict human actions from images using CNN + LSTM",
        version="1.0.0"
    )

    # Enable CORS for frontend integration
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/")
    async def root():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "message": "Action Recognition API is running",
            "available_actions": class_names
        }

    @fastapi_app.get("/classes")
    async def get_classes():
        """Get available action classes"""
        return {"classes": class_names}

    @fastapi_app.post("/predict")
    async def predict_action(file: UploadFile = File(...)):
        """
        Predict action from uploaded image

        - **file**: Image file (JPEG, PNG, etc.)

        Returns:
        - **predicted_action**: The predicted action class
        - **confidence**: Confidence score (0-1)
        - **all_predictions**: Probabilities for all classes
        """
        try:
            # Validate file type
            if file.content_type and not file.content_type.startswith("image/"):
                raise HTTPException(
                    status_code=400,
                    detail="File must be an image"
                )

            # Read image
            contents = await file.read()
            img = Image.open(io.BytesIO(contents))
            img = img.convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            predictions = model.predict(img_array, verbose=0)
            predicted_idx = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_idx])
            predicted_class = class_names[predicted_idx]

            # All predictions sorted by confidence
            all_predictions = {
                class_names[i]: round(float(predictions[0][i]), 4)
                for i in range(len(class_names))
            }
            sorted_predictions = dict(
                sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
            )

            return JSONResponse({
                "success": True,
                "predicted_action": predicted_class,
                "confidence": round(confidence, 4),
                "all_predictions": sorted_predictions
            })

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @fastapi_app.post("/predict/base64")
    async def predict_from_base64(data: dict):
        """
        Predict action from base64-encoded image

        - **image**: Base64-encoded image string

        Returns:
        - **predicted_action**: The predicted action class
        - **confidence**: Confidence score (0-1)
        - **all_predictions**: Probabilities for all classes
        """
        import base64

        try:
            image_data = data.get("image")
            if not image_data:
                raise HTTPException(status_code=400, detail="No image data provided")

            # Remove data URL prefix if present
            if "," in image_data:
                image_data = image_data.split(",")[1]

            # Decode base64
            image_bytes = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(image_bytes))
            img = img.convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            predictions = model.predict(img_array, verbose=0)
            predicted_idx = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_idx])
            predicted_class = class_names[predicted_idx]

            all_predictions = {
                class_names[i]: round(float(predictions[0][i]), 4)
                for i in range(len(class_names))
            }
            sorted_predictions = dict(
                sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
            )

            return JSONResponse({
                "success": True,
                "predicted_action": predicted_class,
                "confidence": round(confidence, 4),
                "all_predictions": sorted_predictions
            })

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    return fastapi_app


# Local testing function
@app.local_entrypoint()
def main():
    """Test the model locally"""
    print("Action Recognition Modal App")
    print("=" * 40)
    print("\nTo deploy: modal deploy modal_app.py")
    print("To serve locally: modal serve modal_app.py")
    print("\nEndpoints available after deployment:")
    print("  GET  /         - Health check")
    print("  GET  /classes  - List available actions")
    print("  POST /predict  - Upload image for prediction")
    print("  POST /predict/base64 - Send base64 image for prediction")
