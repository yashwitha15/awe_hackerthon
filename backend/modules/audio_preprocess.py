import librosa
import soundfile as sf
import numpy as np
from pydub import AudioSegment
from scipy import signal

def preprocess_audio(audio_path):
    """
    Preprocess audio: normalize, denoise, and enhance quality.
    Returns path to preprocessed audio file.
    """
    try:
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Normalize audio
        audio = audio / np.max(np.abs(audio))
        
        # Apply basic noise reduction using spectral gating
        audio = reduce_noise(audio, sr)
        
        # Save preprocessed audio
        output_path = audio_path.replace('.wav', '_preprocessed.wav')
        sf.write(output_path, audio, sr)
        
        return output_path
        
    except Exception as e:
        print(f"Error in audio preprocessing: {e}")
        # Return original path if preprocessing fails
        return audio_path

def reduce_noise(audio, sr):
    """Apply basic noise reduction."""
    # Simple high-pass filter to remove low-frequency noise
    b, a = signal.butter(4, 80, btype='high', fs=sr)
    audio_filtered = signal.filtfilt(b, a, audio)
    return audio_filtered
