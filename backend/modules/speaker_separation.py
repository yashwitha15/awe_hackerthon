import torch
import torchaudio
from speechbrain.pretrained import SepformerSeparation
import numpy as np

def separate_target_speaker(mixture_path, target_sample_path, output_path):
    """
    Separate target speaker from mixture audio using reference sample.
    """
    try:
        # Load pretrained separation model
        model = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-wham",
            savedir="pretrained_models/sepformer"
        )
        
        # Separate speakers
        est_sources = model.separate_file(path=mixture_path)
        
        # Load target sample for comparison
        target_audio, sr = torchaudio.load(target_sample_path)
        
        # Find best matching separated source
        best_match_idx = 0
        best_similarity = -1
        
        for idx, source in enumerate(est_sources):
            # Simple correlation-based matching
            similarity = compute_similarity(source, target_audio)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_idx = idx
        
        # Save the target speaker audio
        torchaudio.save(output_path, est_sources[best_match_idx].cpu(), sr)
        
        return output_path
        
    except Exception as e:
        print(f"Error in speaker separation: {e}")
        # Fallback: just copy mixture as output
        import shutil
        shutil.copy(mixture_path, output_path)
        return output_path

def compute_similarity(source1, source2):
    """Compute cosine similarity between two audio signals."""
    s1 = source1.flatten().cpu().numpy()
    s2 = source2.flatten().cpu().numpy()
    
    # Resize to same length
    min_len = min(len(s1), len(s2))
    s1 = s1[:min_len]
    s2 = s2[:min_len]
    
    # Cosine similarity
    similarity = np.dot(s1, s2) / (np.linalg.norm(s1) * np.linalg.norm(s2))
    return similarity
