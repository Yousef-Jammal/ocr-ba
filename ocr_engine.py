"""
OCR Engine using DocFormer-v2 Style Models (LayoutLMv3)
=======================================================
Handles document image processing and text extraction with layout understanding.

The tester only needs to:
1. pip install -r requirements.txt
2. Run the code - models will download automatically from HuggingFace

Or for offline use:
1. Download the model manually
2. Set DOCFORMER_MODEL_PATH environment variable
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, TYPE_CHECKING
from pathlib import Path
from dataclasses import dataclass
import io

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Result from OCR processing"""
    text: str
    words: List[Dict[str, Any]]  # word, bbox, confidence
    layout: Dict[str, Any]  # detected layout elements
    page_number: int = 1


class DocFormerOCR:
    """
    Document OCR using DocFormer-v2 style models (LayoutLMv3/LayoutLMv2)
    
    This class handles:
    - PDF to image conversion
    - Text extraction with layout understanding
    - Bounding box detection for signatures/initials
    """
    
    def __init__(self, model_path: str = None, device: str = "auto"):
        """
        Initialize the OCR engine.
        
        Args:
            model_path: Path to local model or HuggingFace model name.
                       If None, uses default: microsoft/layoutlmv3-base
            device: "auto", "cuda", or "cpu"
        """
        self.model_path = model_path
        self.device = self._resolve_device(device)
        
        # Models loaded lazily on first use
        self._processor = None
        self._model = None
        self._is_loaded = False
        
        logger.info(f"DocFormer OCR initialized (device: {self.device})")
    
    def _resolve_device(self, device: str) -> str:
        """Resolve device setting"""
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device
    
    def load_model(self):
        """
        Load the OCR model. Called automatically on first use.
        
        The model will be downloaded from HuggingFace if not found locally.
        Set DOCFORMER_MODEL_PATH environment variable for custom model location.
        """
        if self._is_loaded:
            return
        
        import os
        model_name = self.model_path or os.environ.get(
            "DOCFORMER_MODEL_PATH", 
            "microsoft/layoutlmv3-base"
        )
        
        logger.info(f"Loading DocFormer OCR model: {model_name}")
        logger.info("(This may take a moment on first run as the model downloads)")
        
        try:
            import torch
            from transformers import (
                AutoProcessor, 
                AutoModelForTokenClassification,
                LayoutLMv3Processor,
                LayoutLMv3ForTokenClassification
            )
            
            # Try LayoutLMv3 first (most DocFormer-v2 like)
            try:
                self._processor = LayoutLMv3Processor.from_pretrained(
                    model_name, 
                    apply_ocr=True  # Built-in OCR with Tesseract
                )
                self._model = LayoutLMv3ForTokenClassification.from_pretrained(model_name)
            except Exception:
                # Fallback to generic auto classes
                self._processor = AutoProcessor.from_pretrained(model_name)
                self._model = AutoModelForTokenClassification.from_pretrained(model_name)
            
            self._model.to(self.device)
            self._model.eval()
            self._is_loaded = True
            
            logger.info("DocFormer OCR model loaded successfully!")
            
        except Exception as e:
            logger.warning(f"Could not load transformer model: {e}")
            logger.info("Falling back to EasyOCR")
            self._is_loaded = True  # Mark as loaded, will use fallback
    
    def pdf_to_images(self, pdf_bytes: bytes) -> List['Image.Image']:
        """Convert PDF bytes to list of PIL Images"""
        try:
            import pdf2image
            import os
            from config import get_config
            
            cfg = get_config()
            
            # Find poppler path - check for local installation first
            poppler_path = None
            backend_dir = Path(__file__).parent
            
            # Check common locations for poppler on Windows
            possible_paths = [
                backend_dir / "poppler-24.08.0" / "Library" / "bin",
                backend_dir / "poppler" / "Library" / "bin",
                backend_dir / "poppler-24.08.0" / "bin",
                backend_dir / "poppler" / "bin",
                Path("C:/Program Files/poppler/Library/bin"),
                Path("C:/Program Files/poppler/bin"),
            ]
            
            for p in possible_paths:
                if p.exists():
                    poppler_path = str(p)
                    logger.info(f"Found poppler at: {poppler_path}")
                    break
            
            # Convert PDF with poppler path if found
            if poppler_path:
                images = pdf2image.convert_from_bytes(
                    pdf_bytes, 
                    dpi=cfg.extraction.pdf_dpi,
                    poppler_path=poppler_path
                )
            else:
                # Try without path (relies on PATH environment variable)
                images = pdf2image.convert_from_bytes(
                    pdf_bytes, 
                    dpi=cfg.extraction.pdf_dpi
                )
            
            return images[:cfg.extraction.max_pages]
            
        except Exception as e:
            logger.error(f"PDF conversion failed: {e}")
            raise RuntimeError(f"Could not convert PDF: {e}")
    
    def extract_from_image(self, image: 'Image.Image', page_number: int = 1) -> OCRResult:
        """
        Extract text and layout from a document image.
        
        Uses EasyOCR for text extraction (no Tesseract dependency).
        LayoutLMv3 could be used but requires Tesseract.
        
        Args:
            image: PIL Image of the document
            page_number: Page number for tracking
            
        Returns:
            OCRResult with text, words, and layout info
        """
        # Use EasyOCR directly - fast, GPU-accelerated, no Tesseract needed
        return self._extract_with_easyocr(image, page_number)
    
    def _extract_with_transformer(self, image: 'Image.Image', page_number: int) -> OCRResult:
        """Extract using LayoutLMv3/DocFormer model"""
        import torch
        
        # Process image
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Get words and boxes from processor's OCR
        if hasattr(self._processor, 'tokenizer'):
            words = inputs.get('input_ids', [])
            boxes = inputs.get('bbox', [])
        
        # Build OCR result
        ocr_text = self._get_text_from_image(image)
        word_data = self._extract_word_data(image)
        
        return OCRResult(
            text=ocr_text,
            words=word_data,
            layout=self._detect_layout_elements(image),
            page_number=page_number
        )
    
    def _extract_with_easyocr(self, image: 'Image.Image', page_number: int) -> OCRResult:
        """Fallback extraction using EasyOCR (pure Python, no Tesseract needed)"""
        try:
            import easyocr
            import numpy as np
            
            # Initialize EasyOCR reader (lazy loading)
            if not hasattr(self, '_easyocr_reader'):
                logger.info("Initializing EasyOCR reader...")
                self._easyocr_reader = easyocr.Reader(['en'], gpu=self.device == 'cuda')
                logger.info("EasyOCR reader initialized!")
            
            # Convert PIL to numpy array
            img_array = np.array(image)
            
            # Run OCR
            results = self._easyocr_reader.readtext(img_array)
            
            # Build text and word data
            text_parts = []
            words = []
            
            for bbox, text, confidence in results:
                text_parts.append(text)
                # EasyOCR bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
                x_coords = [p[0] for p in bbox]
                y_coords = [p[1] for p in bbox]
                words.append({
                    'word': text,
                    'bbox': [
                        int(min(x_coords)),
                        int(min(y_coords)),
                        int(max(x_coords)),
                        int(max(y_coords))
                    ],
                    'confidence': float(confidence)
                })
            
            full_text = ' '.join(text_parts)
            
            return OCRResult(
                text=full_text,
                words=words,
                layout=self._detect_layout_elements(image),
                page_number=page_number
            )
            
        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            # Try Tesseract as last resort
            return self._extract_with_tesseract(image, page_number)
    
    def _extract_with_tesseract(self, image: 'Image.Image', page_number: int) -> OCRResult:
        """Last resort extraction using Tesseract OCR"""
        try:
            import pytesseract
            
            # Get text
            text = pytesseract.image_to_string(image)
            
            # Get word-level data with bounding boxes
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            
            words = []
            for i in range(len(data['text'])):
                if data['text'][i].strip():
                    words.append({
                        'word': data['text'][i],
                        'bbox': [
                            data['left'][i],
                            data['top'][i],
                            data['left'][i] + data['width'][i],
                            data['top'][i] + data['height'][i]
                        ],
                        'confidence': data['conf'][i] / 100.0
                    })
            
            return OCRResult(
                text=text,
                words=words,
                layout=self._detect_layout_elements(image),
                page_number=page_number
            )
            
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return OCRResult(
                text="",
                words=[],
                layout={},
                page_number=page_number
            )
    
    def _get_text_from_image(self, image: 'Image.Image') -> str:
        """Get plain text from image using EasyOCR"""
        try:
            import easyocr
            import numpy as np
            
            # Initialize EasyOCR reader (lazy loading)
            if not hasattr(self, '_easyocr_reader'):
                self._easyocr_reader = easyocr.Reader(['en'], gpu=self.device == 'cuda')
            
            img_array = np.array(image)
            results = self._easyocr_reader.readtext(img_array)
            return ' '.join([text for _, text, _ in results])
        except Exception:
            return ""
    
    def _extract_word_data(self, image: 'Image.Image') -> List[Dict[str, Any]]:
        """Extract word-level data with bounding boxes using EasyOCR"""
        try:
            import easyocr
            import numpy as np
            
            # Initialize EasyOCR reader (lazy loading)
            if not hasattr(self, '_easyocr_reader'):
                self._easyocr_reader = easyocr.Reader(['en'], gpu=self.device == 'cuda')
            
            img_array = np.array(image)
            results = self._easyocr_reader.readtext(img_array)
            
            words = []
            for bbox, text, confidence in results:
                if text.strip():
                    # EasyOCR bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
                    x_coords = [p[0] for p in bbox]
                    y_coords = [p[1] for p in bbox]
                    words.append({
                        'word': text,
                        'bbox': [
                            int(min(x_coords)),
                            int(min(y_coords)),
                            int(max(x_coords)),
                            int(max(y_coords))
                        ],
                        'confidence': float(confidence)
                    })
            return words
        except Exception:
            return []
    
    def _detect_layout_elements(self, image: 'Image.Image') -> Dict[str, Any]:
        """Detect layout elements like signature lines, checkboxes, tables"""
        layout = {
            'signature_lines': [],
            'initial_boxes': [],
            'checkboxes': [],
            'tables': []
        }
        
        try:
            import cv2
            import numpy as np
            
            # Convert PIL to OpenCV
            img_array = np.array(image)
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array
            
            # Detect horizontal lines (signature lines)
            layout['signature_lines'] = self._detect_signature_lines(gray)
            
            # Detect small boxes (initials boxes)
            layout['initial_boxes'] = self._detect_boxes(gray, min_size=20, max_size=60)
            
            # Detect checkboxes
            layout['checkboxes'] = self._detect_boxes(gray, min_size=10, max_size=25)
            
        except Exception as e:
            logger.warning(f"Layout detection failed: {e}")
        
        return layout
    
    def _detect_signature_lines(self, gray_image) -> List[Dict]:
        """Detect horizontal signature lines"""
        import cv2
        
        signature_lines = []
        
        try:
            edges = cv2.Canny(gray_image, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, 3.14159/180, 100, minLineLength=100, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # Check if nearly horizontal
                    if abs(y2 - y1) < 10:
                        signature_lines.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'type': 'signature_line',
                            'confidence': 0.8
                        })
        except Exception:
            pass
        
        return signature_lines
    
    def _detect_boxes(self, gray_image, min_size: int, max_size: int) -> List[Dict]:
        """Detect rectangular boxes of specified size range"""
        import cv2
        
        boxes = []
        
        try:
            _, thresh = cv2.threshold(gray_image, 200, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if min_size < w < max_size and min_size < h < max_size:
                    # Check if it's filled
                    roi = gray_image[y:y+h, x:x+w]
                    fill_ratio = cv2.countNonZero(255 - roi) / (w * h) if w * h > 0 else 0
                    
                    boxes.append({
                        'bbox': [int(x), int(y), int(x+w), int(y+h)],
                        'is_filled': fill_ratio > 0.1,
                        'fill_ratio': float(fill_ratio)
                    })
        except Exception:
            pass
        
        return boxes
    
    def extract_document(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """
        Extract all data from a PDF document.
        
        Args:
            pdf_bytes: Raw PDF file bytes
            
        Returns:
            Dictionary with extracted data from all pages
        """
        logger.info("Starting document extraction with DocFormer OCR...")
        
        # Convert PDF to images
        images = self.pdf_to_images(pdf_bytes)
        logger.info(f"Processing {len(images)} pages...")
        
        # Extract from each page
        all_pages = []
        full_text = []
        
        for idx, image in enumerate(images):
            logger.info(f"Processing page {idx + 1}...")
            result = self.extract_from_image(image, page_number=idx + 1)
            
            all_pages.append({
                'page_number': result.page_number,
                'text': result.text,
                'words': result.words,
                'layout': result.layout
            })
            full_text.append(result.text)
        
        logger.info("Document extraction complete!")
        
        return {
            'full_text': '\n\n--- PAGE BREAK ---\n\n'.join(full_text),
            'pages': all_pages,
            'page_count': len(all_pages)
        }


# Factory function for easy instantiation
def create_ocr_engine(model_path: str = None, device: str = "auto") -> DocFormerOCR:
    """
    Create an OCR engine instance.
    
    Args:
        model_path: Optional custom model path. If None, uses default or env var.
        device: "auto", "cuda", or "cpu"
    
    Returns:
        Configured DocFormerOCR instance
    """
    return DocFormerOCR(model_path=model_path, device=device)
