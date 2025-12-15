"""
Configuration for Car Deal Document Intelligence System
=======================================================
DocFormer-v2 (OCR) + Qwen2.5 (Reasoning)

SETUP INSTRUCTIONS:
1. Install dependencies: pip install -r requirements.txt
2. Download models (will auto-download on first run):
   - OCR Model: microsoft/layoutlmv3-base (DocFormer-v2 style)
   - Reasoning Model: Qwen/Qwen2.5-1.5B-Instruct
   
3. Or set custom model paths via environment variables:
   - DOCFORMER_MODEL_PATH: Path to local DocFormer/LayoutLM model
   - QWEN_MODEL_PATH: Path to local Qwen model
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Model configuration settings"""
    
    # DocFormer-v2 / LayoutLMv3 for OCR and document understanding
    # This is the actual available model that performs DocFormer-v2 style tasks
    ocr_model_name: str = "microsoft/layoutlmv3-base"
    ocr_model_path: Optional[str] = None  # Set for local model
    
    # Qwen2.5 for reasoning about car contracts
    reasoning_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    reasoning_model_path: Optional[str] = None  # Set for local model
    
    # Device settings
    device: str = "auto"  # "auto", "cuda", "cpu"
    use_fp16: bool = True  # Use float16 for faster inference
    
    def __post_init__(self):
        # Override from environment if set
        self.ocr_model_path = os.environ.get("DOCFORMER_MODEL_PATH", self.ocr_model_path)
        self.reasoning_model_path = os.environ.get("QWEN_MODEL_PATH", self.reasoning_model_path)
        
        if os.environ.get("DEVICE"):
            self.device = os.environ.get("DEVICE")


@dataclass
class ExtractionConfig:
    """Configuration for document extraction"""
    
    # PDF processing
    pdf_dpi: int = 300
    max_pages: int = 20
    
    # OCR settings
    use_tesseract_fallback: bool = True
    tesseract_lang: str = "eng"
    
    # Image processing
    image_size: tuple = (224, 224)
    
    # Car deal specific fields to extract
    extraction_schema: dict = field(default_factory=lambda: {
        "buyer_info": ["name", "address", "city", "state", "zip", "phone", "email"],
        "cobuyer_info": ["name", "address", "phone"],
        "vehicle_info": ["year", "make", "model", "vin", "mileage", "color", "stock_no"],
        "financial": ["cash_price", "down_payment", "trade_allowance", "total_balance", 
                      "sales_tax", "title_fee", "registration_fee"],
        "signatures": ["buyer_signature", "cobuyer_signature", "dealer_signature"],
        "initials": ["buyer_initials", "cobuyer_initials"],
        "dates": ["contract_date", "delivery_date", "sale_date"],
        "dealer_info": ["dealer_name", "salesperson", "dealer_address"],
        "insurance": ["insurance_company", "policy_number", "effective_date"]
    })


@dataclass
class AppConfig:
    """Main application configuration"""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False
    
    # Paths
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent / "output")
    
    def __post_init__(self):
        self.output_dir.mkdir(exist_ok=True)


# Global config instance
config = AppConfig()


def get_config() -> AppConfig:
    """Get the global configuration"""
    return config


def update_model_paths(ocr_path: str = None, reasoning_path: str = None):
    """Update model paths (for testing or custom deployments)"""
    if ocr_path:
        config.model.ocr_model_path = ocr_path
    if reasoning_path:
        config.model.reasoning_model_path = reasoning_path
