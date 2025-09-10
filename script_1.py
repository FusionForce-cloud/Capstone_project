# Create the inference script
inference_code = '''
"""
Inference Script for Trained Multilingual ASR Model
Handles audio transcription with proper error handling
"""

import torch
import librosa
import soundfile as sf
import numpy as np
import json
import logging
from pathlib import Path
from typing import Union, List

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import the model (will need the main file)
try:
    from multilingual_asr_complete import MultilingualASRModel, DataAugmentation
    MODEL_AVAILABLE = True
except ImportError:
    logger.error("Could not import MultilingualASRModel. Make sure multilingual_asr_complete.py is in the same directory.")
    MODEL_AVAILABLE = False

class ASRInference:
    """Inference pipeline for trained multilingual ASR models"""
    
    def __init__(self, model_path: str, config_path: str, device="auto"):
        
        if not MODEL_AVAILABLE:
            raise ImportError("MultilingualASRModel not available")
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load configuration
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            logger.info("Configuration loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
        
        # Load vocabulary
        self.vocab_dict = self.config.get('vocab_dict', {})
        self.id_to_char = {v: k for k, v in self.vocab_dict.items()}
        
        # Load model
        self.model = self._load_model(model_path)
        
        logger.info(f"✅ Model loaded for {self.config.get('language', 'unknown')} language")
        logger.info(f"📊 Vocabulary size: {len(self.vocab_dict)}")
    
    def _load_model(self, model_path: str):
        """Load the trained model"""
        
        try:
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Initialize model with same configuration
            model = MultilingualASRModel(
                vocab_size=len(self.vocab_dict),
                num_transformer_layers=4,
                dropout=0.0  # No dropout for inference
            )
            
            # Load state dict
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            model.eval()
            
            logger.info("Model weights loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def preprocess_audio(self, audio_path: Union[str, np.ndarray], target_sr: int = 16000):
        """Preprocess audio file for inference"""
        
        try:
            # Load audio
            if isinstance(audio_path, str):
                audio, sr = librosa.load(audio_path, sr=target_sr)
                logger.info(f"Loaded audio: {audio_path}")
            else:
                audio = np.array(audio_path, dtype=np.float32)
                sr = target_sr
                logger.info("Using provided audio array")
            
            # Normalize audio
            if len(audio) > 0:
                audio = audio / (np.max(np.abs(audio)) + 1e-8)
            
            # Limit length (30 seconds max for inference)
            max_length = target_sr * 30
            if len(audio) > max_length:
                audio = audio[:max_length]
                logger.warning(f"Audio truncated to {max_length/target_sr} seconds")
            
            # Convert to torch tensor
            audio_tensor = torch.FloatTensor(audio).unsqueeze(0)  # Add batch dimension
            
            return audio_tensor
            
        except Exception as e:
            logger.error(f"Error preprocessing audio: {e}")
            raise
    
    def decode_predictions(self, predictions):
        """Decode model predictions to text"""
        
        try:
            # Get most likely tokens
            predicted_ids = torch.argmax(predictions, dim=-1)
            predicted_ids = predicted_ids.cpu().numpy().squeeze()
            
            # Handle single timestep case
            if predicted_ids.ndim == 0:
                predicted_ids = [predicted_ids.item()]
            
            # Decode to characters using CTC collapse
            decoded_chars = []
            prev_id = -1
            
            blank_id = self.vocab_dict.get("[CTC]", 2)
            pad_id = self.vocab_dict.get("[PAD]", 0)
            unk_id = self.vocab_dict.get("[UNK]", 1)
            
            for token_id in predicted_ids:
                # CTC: collapse repeated tokens and remove blanks
                if token_id != prev_id and token_id != blank_id:
                    if token_id in self.id_to_char:
                        char = self.id_to_char[token_id]
                        if char not in ["[PAD]", "[UNK]", "[CTC]"]:
                            decoded_chars.append(char)
                prev_id = token_id
            
            # Join characters
            decoded_text = "".join(decoded_chars).strip()
            
            return decoded_text
            
        except Exception as e:
            logger.error(f"Error decoding predictions: {e}")
            return ""
    
    def transcribe(self, audio_path: Union[str, np.ndarray], return_confidence: bool = False):
        """Transcribe audio file or array"""
        
        try:
            # Preprocess audio
            audio_tensor = self.preprocess_audio(audio_path)
            audio_tensor = audio_tensor.to(self.device)
            
            # Inference
            with torch.no_grad():
                logits = self.model(input_values=audio_tensor)
            
            # Decode
            transcription = self.decode_predictions(logits)
            
            if return_confidence:
                # Calculate average confidence
                probs = torch.softmax(logits, dim=-1)
                max_probs = torch.max(probs, dim=-1)[0]
                confidence = torch.mean(max_probs).item()
                
                return transcription, confidence
            
            return transcription
            
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            return ""
    
    def transcribe_batch(self, audio_paths: List[Union[str, np.ndarray]]):
        """Transcribe multiple audio files"""
        
        results = []
        
        for i, audio_path in enumerate(audio_paths):
            try:
                logger.info(f"Processing {i+1}/{len(audio_paths)}")
                transcription, confidence = self.transcribe(audio_path, return_confidence=True)
                results.append({
                    "file": str(audio_path) if isinstance(audio_path, str) else f"audio_array_{i}",
                    "transcription": transcription,
                    "confidence": confidence,
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "file": str(audio_path) if isinstance(audio_path, str) else f"audio_array_{i}",
                    "transcription": "",
                    "confidence": 0.0,
                    "status": f"error: {str(e)}"
                })
        
        return results

def create_sample_audio(filename="sample_bengali.wav", duration=3, sample_rate=16000):
    """Create a sample audio file for testing"""
    
    try:
        # Generate a simple sine wave
        t = np.linspace(0, duration, int(sample_rate * duration))
        frequency = 440  # A4 note
        audio = 0.3 * np.sin(2 * np.pi * frequency * t)
        
        # Add some variation
        audio += 0.1 * np.sin(2 * np.pi * frequency * 2 * t)
        
        # Save audio file
        sf.write(filename, audio, sample_rate)
        logger.info(f"Sample audio created: {filename}")
        
        return filename
        
    except Exception as e:
        logger.error(f"Failed to create sample audio: {e}")
        return None

def main():
    """Example usage"""
    
    print("🎙️ Multilingual ASR Inference System")
    print("=" * 50)
    
    # Check if model files exist
    model_path = "bn_asr_model.pth"
    config_path = "bn_training_info.json"
    
    if not Path(model_path).exists():
        print(f"❌ Model file not found: {model_path}")
        print("💡 Please train a model first using:")
        print("   python multilingual_asr_complete.py")
        return
    
    if not Path(config_path).exists():
        print(f"❌ Config file not found: {config_path}")
        print("💡 Please train a model first to generate config file")
        return
    
    try:
        # Initialize inference
        print("🔧 Loading model...")
        inference = ASRInference(model_path, config_path)
        
        # Create sample audio for testing
        print("🎵 Creating sample audio...")
        sample_file = create_sample_audio()
        
        if sample_file:
            # Test single file transcription
            print(f"🎯 Transcribing: {sample_file}")
            transcription, confidence = inference.transcribe(sample_file, return_confidence=True)
            
            print(f"📝 Transcription: '{transcription}'")
            print(f"📊 Confidence: {confidence:.3f}")
            
            # Test batch transcription
            print("\\n🔄 Testing batch transcription...")
            batch_files = [sample_file]  # Add more files here if available
            
            results = inference.transcribe_batch(batch_files)
            
            print("\\n📋 Batch Results:")
            for result in results:
                print(f"  File: {result['file']}")
                print(f"  Transcription: '{result['transcription']}'")
                print(f"  Status: {result['status']}")
                print()
        
        print("✅ Inference testing completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
'''

# Create requirements.txt
requirements_txt = '''torch>=2.0.0
torchaudio>=2.0.0
transformers>=4.30.0
datasets>=2.10.0
librosa>=0.10.0
soundfile>=0.12.0
jiwer>=3.0.0
numpy>=1.21.0
pandas>=1.5.0
tqdm>=4.64.0
scipy>=1.9.0
'''

# Write files
with open("asr_inference_complete.py", "w", encoding="utf-8") as f:
    f.write(inference_code)

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write(requirements_txt)

print("✅ Inference script created!")
print("📁 File: asr_inference_complete.py")
print("📁 Requirements: requirements.txt")
print("📊 Inference code size:", len(inference_code), "characters")