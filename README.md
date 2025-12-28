# Audio Speech Sentiment AI Backend

This directory contains the AI logic and deployment code for the Audio Speech Sentiment project.

## Components
- **`model.ipynb`**: Research and development notebook for training the sentiment analysis model.
- **`deploy/`**: Contains the production-ready Flask API.
    - **`api.py`**: The main entry point for the REST API.
    - **`methods.py`**: Handles audio processing, feature extraction, and model inference.
    - **`load_model.py`**: Utility to load the trained model.
    - **`Conv1D_Model.h5`**: The trained deep learning model.
    - **`scaler.pkl` & `encoder_label.pkl`**: Preprocessing assets for feature scaling and label decoding.

## Core Logic
1.  **Feature Extraction**: Uses `librosa` to extract MFCCs, Mel Spectrogram, and other spectral features.
2.  **Inference**: Processes incoming WAV files through the `Conv1D` model to predict sentiment.
3.  **API**: Exposes a POST endpoint at `/uploader` to receive audio files.

For full project documentation, please refer to the `README.md` in the `application` directory.
