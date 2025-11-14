import whisper

def transcribe_audio(audio_path):
    """
    Transcribe audio to text using Whisper.
    Returns transcription text and segments.
    """
    try:
        # Load Whisper model
        model = whisper.load_model("base")
        
        # Transcribe
        result = model.transcribe(audio_path)
        
        return result
        
    except Exception as e:
        print(f"Error in ASR: {e}")
        return {"text": "", "segments": []}
