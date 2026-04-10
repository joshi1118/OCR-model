import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import easyocr
from PIL import Image
import numpy as np

class OCRRecognitionEnsemble:
    """
    Hybrid OCR system using TrOCR and EasyOCR with a weighted ensemble decision logic.
    """
    def __init__(self, trocr_model_path='microsoft/trocr-base-handwritten', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # 1. Initialize TrOCR (Fine-tuned on medical handwriting)
        self.trocr_processor = TrOCRProcessor.from_pretrained(trocr_model_path)
        self.trocr_model = VisionEncoderDecoderModel.from_pretrained(trocr_model_path).to(self.device)
        
        # 2. Initialize EasyOCR (Fallback for symbols/numbers)
        self.easyocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        
        # 3. Medical Vocabulary for context scoring (Mock)
        self.medical_vocab = {"mg", "ml", "tab", "cap", "daily", "twice", "prescription", "paracetamol", "amoxicillin"}

    def get_context_score(self, text):
        """
        Computes a score based on relevance to medical vocabulary.
        """
        text = text.lower().strip()
        if text in self.medical_vocab:
            return 1.0
        # Check for numeric patterns (common in dosages)
        if any(char.isdigit() for char in text):
            return 0.8
        return 0.2

    def recognize_trocr(self, image_crop):
        """
        Performs recognition using TrOCR.
        """
        pixel_values = self.trocr_processor(images=image_crop, return_tensors="pt").pixel_values.to(self.device)
        generated_ids = self.trocr_model.generate(
            pixel_values, 
            num_beams=10, 
            max_length=128, 
            early_stopping=True,
            return_dict_in_generate=True, 
            output_scores=True
        )
        
        # Decode text
        text = self.trocr_processor.batch_decode(generated_ids.sequences, skip_special_tokens=True)[0]
        
        # Compute confidence (simplified average of token probabilities)
        # In a real implementation, you'd extract probabilities from 'scores'
        confidence = 0.9  # Placeholder for demonstration
        
        return text, confidence

    def recognize_easyocr(self, image_crop):
        """
        Performs recognition using EasyOCR.
        """
        # Convert PIL to numpy for EasyOCR
        img_np = np.array(image_crop)
        results = self.easyocr_reader.recognize(img_np)
        
        if not results:
            return "", 0.0
            
        text = results[0][1]
        confidence = results[0][2]
        return text, confidence

    def ensemble_decision(self, image_crop):
        """
        Runs both models and selects the best output based on a weighted score.
        """
        # Run models
        trocr_text, trocr_conf = self.recognize_trocr(image_crop)
        easyocr_text, easyocr_conf = self.recognize_easyocr(image_crop)
        
        # Calculate context scores
        trocr_context = self.get_context_score(trocr_text)
        easyocr_context = self.get_context_score(easyocr_text)
        
        # Weighted Ensemble Formula:
        # final_score = (0.5 * model_score) + (0.3 * fallback_score) + (0.2 * context_score)
        trocr_final = (0.5 * trocr_conf) + (0.3 * 0.5) + (0.2 * trocr_context)
        easyocr_final = (0.5 * easyocr_conf) + (0.3 * 0.5) + (0.2 * easyocr_context)
        
        if trocr_final >= easyocr_final:
            return {
                "text": trocr_text,
                "confidence": trocr_conf,
                "model": "TrOCR",
                "score": trocr_final
            }
        else:
            return {
                "text": easyocr_text,
                "confidence": easyocr_conf,
                "model": "EasyOCR",
                "score": easyocr_final
            }

# Technical Strategy:
# - TrOCR: Uses a Vision Transformer (ViT) encoder and a RoBERTa decoder. It's state-of-the-art 
#   for handwriting because it treats the entire sequence as a single visual-to-text task.
# - Ensemble Logic: By combining model confidence with domain-specific 'context_score', 
#   we prioritize medical terms even if the visual confidence is slightly lower.
