"""
Reasoning Engine using Qwen2.5
==============================
Handles car contract analysis, validation, and insight generation.

The tester only needs to:
1. pip install -r requirements.txt
2. Run the code - model will download automatically from HuggingFace

Or for offline use:
1. Download Qwen2.5-1.5B-Instruct model
2. Set QWEN_MODEL_PATH environment variable
"""

import logging
import json
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Result from reasoning analysis"""
    validation: Dict[str, Any]
    financial_check: Dict[str, Any]
    signatures: Dict[str, Any]
    missing_items: List[str]
    warnings: List[str]
    recommendations: List[str]
    insights: str
    raw_response: str


class QwenReasoningEngine:
    """
    Reasoning engine using Qwen2.5 for car contract analysis.
    
    This handles:
    - Field validation and normalization
    - Financial calculation verification
    - Signature completeness checking
    - Anomaly detection
    - Actionable recommendations
    """
    
    def __init__(self, model_path: str = None, device: str = "auto"):
        """
        Initialize the reasoning engine.
        
        Args:
            model_path: Path to local Qwen model or HuggingFace model name.
                       If None, uses default: Qwen/Qwen2.5-1.5B-Instruct
            device: "auto", "cuda", or "cpu"
        """
        self.model_path = model_path
        self.device = self._resolve_device(device)
        
        # Models loaded lazily
        self._model = None
        self._tokenizer = None
        self._is_loaded = False
        
        logger.info(f"Qwen Reasoning Engine initialized (device: {self.device})")
    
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
        Load the Qwen model. Called automatically on first use.
        
        The model will be downloaded from HuggingFace if not found locally.
        Set QWEN_MODEL_PATH environment variable for custom model location.
        """
        if self._is_loaded:
            return
        
        import os
        model_name = self.model_path or os.environ.get(
            "QWEN_MODEL_PATH",
            "Qwen/Qwen2.5-1.5B-Instruct"
        )
        
        logger.info(f"Loading Qwen reasoning model: {model_name}")
        logger.info("(This may take a moment on first run as the model downloads)")
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # Determine dtype based on device
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            
            if self.device == "cpu":
                self._model.to(self.device)
            
            self._is_loaded = True
            logger.info("Qwen reasoning model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load Qwen model: {e}")
            raise RuntimeError(f"Could not load Qwen model: {e}")
    
    def analyze(self, extracted_data: Dict[str, Any], query: str = None) -> AnalysisResult:
        """
        Analyze extracted car contract data.
        
        Args:
            extracted_data: Dictionary with extracted text and fields
            query: Optional specific question to answer
            
        Returns:
            AnalysisResult with validation, insights, and recommendations
        """
        self.load_model()
        
        # Build the analysis prompt
        prompt = self._build_analysis_prompt(extracted_data, query)
        
        # Generate reasoning
        response = self._generate(prompt)
        
        # Parse the response into structured format
        return self._parse_response(response, extracted_data)
    
    def _build_analysis_prompt(self, data: Dict, query: Optional[str]) -> str:
        """Build the prompt for Qwen analysis"""
        
        # Extract text content
        full_text = data.get('full_text', '')
        if not full_text and 'pages' in data:
            full_text = '\n'.join(p.get('text', '') for p in data['pages'])
        
        prompt = f"""You are an expert at analyzing car dealership contracts. Analyze this contract document and provide a detailed assessment.

DOCUMENT TEXT:
{full_text[:8000]}  # Limit to prevent token overflow

ANALYSIS TASKS:
1. BUYER INFORMATION: Extract buyer name, address, phone, email
2. VEHICLE INFORMATION: Extract year, make, model, VIN, mileage
3. FINANCIAL DETAILS: Extract prices, payments, fees, totals
4. VALIDATION: Check for missing required fields
5. SIGNATURES: Identify required signatures and if they appear present
6. CALCULATIONS: Verify if financial totals appear correct
7. WARNINGS: Flag any anomalies or concerns

"""
        if query:
            prompt += f"\nSPECIFIC QUESTION: {query}\n"
        
        prompt += """
Respond in this exact JSON format:
{
    "buyer_info": {"name": "...", "address": "...", "phone": "...", "email": "..."},
    "vehicle_info": {"year": "...", "make": "...", "model": "...", "vin": "...", "mileage": "..."},
    "financial": {"cash_price": "...", "down_payment": "...", "total": "..."},
    "validation": {
        "is_complete": true/false,
        "missing_fields": ["list", "of", "missing"],
        "errors": ["list", "of", "errors"]
    },
    "signatures": {
        "required": ["buyer", "cobuyer", "dealer"],
        "detected": ["list", "found"],
        "missing": ["list", "missing"]
    },
    "financial_check": {
        "calculations_valid": true/false,
        "anomalies": ["list", "any", "issues"]
    },
    "warnings": ["list", "of", "warnings"],
    "recommendations": ["actionable", "recommendations"],
    "summary": "Brief summary of the contract"
}

Output ONLY valid JSON, no additional text."""

        return prompt
    
    def _generate(self, prompt: str, max_tokens: int = 2048) -> str:
        """Generate response from Qwen model"""
        import torch
        
        messages = [
            {"role": "system", "content": "You are an expert car dealership contract analyst. Always respond with valid JSON."},
            {"role": "user", "content": prompt}
        ]
        
        # Apply chat template
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self._tokenizer([text], return_tensors="pt")
        
        if self.device != "cpu":
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id
            )
        
        # Decode only the new tokens
        response = self._tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response
    
    def _parse_response(self, response: str, original_data: Dict) -> AnalysisResult:
        """Parse Qwen's JSON response into AnalysisResult"""
        
        # Try to extract JSON from response
        parsed = {}
        try:
            # Find JSON in response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            logger.warning("Could not parse JSON from response, using defaults")
        
        # Build result with defaults for missing fields
        validation = parsed.get('validation', {})
        financial_check = parsed.get('financial_check', {})
        signatures = parsed.get('signatures', {})
        
        return AnalysisResult(
            validation={
                'is_complete': validation.get('is_complete', False),
                'missing_fields': validation.get('missing_fields', []),
                'errors': validation.get('errors', []),
                'extracted_buyer': parsed.get('buyer_info', {}),
                'extracted_vehicle': parsed.get('vehicle_info', {}),
                'extracted_financial': parsed.get('financial', {})
            },
            financial_check={
                'calculations_valid': financial_check.get('calculations_valid', True),
                'anomalies': financial_check.get('anomalies', [])
            },
            signatures={
                'required': signatures.get('required', ['buyer', 'dealer']),
                'detected': signatures.get('detected', []),
                'missing': signatures.get('missing', [])
            },
            missing_items=validation.get('missing_fields', []) + signatures.get('missing', []),
            warnings=parsed.get('warnings', []),
            recommendations=parsed.get('recommendations', []),
            insights=parsed.get('summary', ''),
            raw_response=response
        )
    
    def validate_fields(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and normalize extracted fields using Qwen.
        
        Args:
            fields: Dictionary of extracted field values
            
        Returns:
            Dictionary with validated/normalized values
        """
        self.load_model()
        
        prompt = f"""Validate and normalize these extracted car contract fields.
For each field, check if valid and normalize format (phone: (XXX) XXX-XXXX, VIN: 17 chars, etc.)

Fields:
{json.dumps(fields, indent=2)}

Respond with JSON:
{{
    "field_name": {{
        "original": "...",
        "normalized": "...",
        "valid": true/false,
        "note": "optional explanation"
    }}
}}

Output ONLY valid JSON."""

        response = self._generate(prompt, max_tokens=1024)
        
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
        except Exception:
            pass
        
        return {"error": "Could not parse validation response", "raw": response}
    
    def answer_question(self, extracted_data: Dict, question: str) -> str:
        """
        Answer a specific question about the contract.
        
        Args:
            extracted_data: The extracted contract data
            question: User's question
            
        Returns:
            Answer string
        """
        self.load_model()
        
        full_text = extracted_data.get('full_text', '')
        if not full_text and 'pages' in extracted_data:
            full_text = '\n'.join(p.get('text', '') for p in extracted_data['pages'])
        
        prompt = f"""Based on this car contract document, answer the question.

DOCUMENT:
{full_text[:6000]}

QUESTION: {question}

Provide a clear, concise answer based only on the document content."""

        return self._generate(prompt, max_tokens=512)


# Factory function
def create_reasoning_engine(model_path: str = None, device: str = "auto") -> QwenReasoningEngine:
    """
    Create a reasoning engine instance.
    
    Args:
        model_path: Optional custom model path. If None, uses default or env var.
        device: "auto", "cuda", or "cpu"
    
    Returns:
        Configured QwenReasoningEngine instance
    """
    return QwenReasoningEngine(model_path=model_path, device=device)
