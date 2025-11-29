"""
Download Haar Cascade for face detection
"""
import requests
import os

def download_haar_cascade():
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    output_path = "haarcascades/haarcascade_frontalface_default.xml"
    
    if os.path.exists(output_path):
        print(f"✓ Haar Cascade already exists at {output_path}")
        return
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print("Downloading Haar Cascade...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        print(f"✓ Downloaded successfully to {output_path}")
    except Exception as e:
        print(f"✗ Error: {e}")

if __name__ == "__main__":
    download_haar_cascade()
