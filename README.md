# Emotion Detection System
Real-time facial emotion detection using CNN and OpenCV.

## To get repo
1. Open terminal
2. `cd Downloads` (go to any folder you want to save the program in)
3. Run: `git clone https://github.com/KeoMins/emotion-detector.git`
4. Open VSCode & open 'emotion-detector' folder

## Training Model (only follow if there isn't a model in the "models" folder)
1. Download fer2013_training_onehot.csv (https://drive.google.com/drive/folders/15EozdYlGeO3d-ny8nbqFM3ojTGsj2hdE)
2. Add fer2013_training_onehot.csv to 'emotion-detector' folder
3. Open terminal
4. cd path/to/emotion-detector
5. Create virtual environment: `python3 -m venv emotion_detector_env`
6. Activate: `source emotion_detector_env/bin/activate` (Mac/Linux) or `emotion_detector_env\Scripts\activate` (Windows)
7. Run: `python3 train_model.py`

## To Run Program
1. cd into directory: `cd path/to/emotion-detector`
2. Create virtual environment: `python3 -m venv emotion_detector_env`
3. Activate: `source emotion_detector_env/bin/activate` (Mac/Linux) or `emotion_detector_env\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `cd src && python3 main.py`
6. To quit press 'q'

## Team Members
- Keo Minato
- Antwan Nguyen
- Chris Sapiens
- Isaac Blanco
