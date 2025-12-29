"""
Test script for the deployed Action Recognition API
"""
import requests
import sys

# API endpoint
API_URL = "https://syedmozamilsherazi--action-recognition-api-web-app.modal.run"

def test_health():
    """Test the health check endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f"{API_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_classes():
    """Test the classes endpoint"""
    print("Testing classes endpoint...")
    response = requests.get(f"{API_URL}/classes")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_prediction(image_path):
    """Test the prediction endpoint with an image"""
    print(f"Testing prediction with image: {image_path}")
    
    with open(image_path, "rb") as f:
        files = {"file": (image_path, f, "image/jpeg")}
        response = requests.post(f"{API_URL}/predict", files=files, timeout=120)
    
    print(f"Status: {response.status_code}")
    result = response.json()
    
    if result.get("success"):
        print(f"\n✅ Prediction successful!")
        print(f"   Predicted Action: {result['predicted_action']}")
        print(f"   Confidence: {result['confidence']:.2%}")
        print(f"\n   All predictions:")
        for action, prob in result['all_predictions'].items():
            bar = "█" * int(prob * 20)
            print(f"      {action:20s}: {prob:.4f} {bar}")
    else:
        print(f"❌ Prediction failed: {result}")

if __name__ == "__main__":
    # Test health check
    test_health()
    
    # Test classes
    test_classes()
    
    # Test prediction with the sample image
    image_path = "istockphoto-1420515189-612x612.jpg"
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    test_prediction(image_path)
