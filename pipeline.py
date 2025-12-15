"""
Car Deal Document Intelligence Pipeline
=======================================
Combines DocFormer-v2 (OCR) + Qwen2.5 (Reasoning)

This is the main orchestrator that:
1. Takes a PDF document
2. Extracts text using DocFormer-style OCR
3. Extracts structured fields using rules
4. Analyzes with Qwen2.5 for validation and insights
"""

import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

from ocr_engine import DocFormerOCR, create_ocr_engine
from reasoning_engine import QwenReasoningEngine, create_reasoning_engine
from field_extractor import CarContractFieldExtractor, extract_car_contract_fields

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete result from the document processing pipeline"""
    # OCR results
    ocr_data: Dict[str, Any]
    
    # Extracted fields
    extracted_fields: Dict[str, Any]
    
    # Qwen analysis
    analysis: Dict[str, Any]
    
    # Summary
    summary: Dict[str, Any]
    
    # Metadata
    page_count: int
    pipeline_version: str = "2.0.0"
    models: Dict[str, str] = None
    
    def __post_init__(self):
        if self.models is None:
            self.models = {
                "ocr": "DocFormer-v2 (LayoutLMv3)",
                "reasoning": "Qwen2.5-1.5B-Instruct"
            }
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CarDealDocumentPipeline:
    """
    Main pipeline for processing car dealership documents.
    
    Architecture:
    - Stage 1: DocFormer OCR extracts text and layout
    - Stage 2: Rule-based field extraction
    - Stage 3: Qwen2.5 reasoning for validation and analysis
    
    Usage:
        pipeline = CarDealDocumentPipeline()
        result = pipeline.process(pdf_bytes)
    """
    
    def __init__(
        self,
        ocr_model_path: str = None,
        reasoning_model_path: str = None,
        device: str = "auto"
    ):
        """
        Initialize the pipeline.
        
        Args:
            ocr_model_path: Custom path for OCR model (or uses default/env)
            reasoning_model_path: Custom path for Qwen model (or uses default/env)
            device: "auto", "cuda", or "cpu"
        """
        logger.info("Initializing Car Deal Document Pipeline...")
        
        self.ocr_engine = create_ocr_engine(
            model_path=ocr_model_path,
            device=device
        )
        
        self.reasoning_engine = create_reasoning_engine(
            model_path=reasoning_model_path,
            device=device
        )
        
        self.field_extractor = CarContractFieldExtractor()
        
        logger.info("Pipeline initialized successfully!")
    
    def process(
        self,
        pdf_bytes: bytes,
        query: Optional[str] = None,
        skip_reasoning: bool = False
    ) -> PipelineResult:
        """
        Process a PDF document through the full pipeline.
        
        Args:
            pdf_bytes: Raw PDF file bytes
            query: Optional specific question to answer
            skip_reasoning: If True, skip Qwen analysis (faster)
            
        Returns:
            PipelineResult with all extracted and analyzed data
        """
        logger.info("=" * 60)
        logger.info("STARTING DOCUMENT PROCESSING PIPELINE")
        logger.info("=" * 60)
        
        # Stage 1: OCR Extraction
        logger.info("\n📄 Stage 1: DocFormer OCR Extraction...")
        ocr_data = self.ocr_engine.extract_document(pdf_bytes)
        logger.info(f"   ✓ Extracted {ocr_data['page_count']} pages")
        
        # Stage 2: Field Extraction
        logger.info("\n🔍 Stage 2: Field Extraction...")
        full_text = ocr_data.get('full_text', '')
        extracted_fields = self.field_extractor.extract_all(full_text)
        extraction_summary = self.field_extractor.get_summary()
        logger.info(f"   ✓ Extracted {extraction_summary['extracted']}/{extraction_summary['total_fields']} fields")
        
        # Stage 3: Qwen Reasoning (optional)
        analysis = {}
        if not skip_reasoning:
            logger.info("\n🧠 Stage 3: Qwen2.5 Analysis...")
            analysis_result = self.reasoning_engine.analyze(ocr_data, query)
            analysis = {
                'validation': analysis_result.validation,
                'financial_check': analysis_result.financial_check,
                'signatures': analysis_result.signatures,
                'missing_items': analysis_result.missing_items,
                'warnings': analysis_result.warnings,
                'recommendations': analysis_result.recommendations,
                'insights': analysis_result.insights
            }
            logger.info(f"   ✓ Analysis complete")
        else:
            logger.info("\n⏭️ Stage 3: Skipped (skip_reasoning=True)")
        
        # Build summary
        summary = self._build_summary(extracted_fields, analysis)
        
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)
        
        return PipelineResult(
            ocr_data=ocr_data,
            extracted_fields=extracted_fields,
            analysis=analysis,
            summary=summary,
            page_count=ocr_data['page_count']
        )
    
    def extract_only(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """
        Run only OCR and field extraction (no Qwen reasoning).
        Faster for when you just need the data extracted.
        """
        return self.process(pdf_bytes, skip_reasoning=True).to_dict()
    
    def analyze_text(self, text: str, query: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze already-extracted text with Qwen.
        Use when you already have OCR output.
        """
        # Extract fields
        extracted_fields = self.field_extractor.extract_all(text)
        
        # Analyze with Qwen
        analysis_result = self.reasoning_engine.analyze(
            {'full_text': text},
            query
        )
        
        return {
            'extracted_fields': extracted_fields,
            'analysis': {
                'validation': analysis_result.validation,
                'financial_check': analysis_result.financial_check,
                'signatures': analysis_result.signatures,
                'warnings': analysis_result.warnings,
                'recommendations': analysis_result.recommendations
            }
        }
    
    def answer_question(self, pdf_bytes: bytes, question: str) -> str:
        """
        Answer a specific question about a document.
        """
        # Extract text
        ocr_data = self.ocr_engine.extract_document(pdf_bytes)
        
        # Answer with Qwen
        return self.reasoning_engine.answer_question(ocr_data, question)
    
    def _build_summary(
        self,
        extracted: Dict[str, Any],
        analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build a human-readable summary"""
        
        buyer = extracted.get('buyer_info', {})
        vehicle = extracted.get('vehicle_info', {})
        financial = extracted.get('financial', {})
        
        return {
            'buyer_name': buyer.get('name', 'Not found'),
            'vehicle': f"{vehicle.get('year', '?')} {vehicle.get('make', '?')} {vehicle.get('model', '?')}".strip(),
            'vin': vehicle.get('vin', 'Not found'),
            'price': financial.get('cash_price', 'Not found'),
            'is_complete': analysis.get('validation', {}).get('is_complete', False),
            'missing_count': len(extracted.get('missing_required', [])),
            'warning_count': len(analysis.get('warnings', [])),
            'needs_attention': bool(
                extracted.get('missing_required') or 
                analysis.get('warnings') or
                analysis.get('missing_items')
            )
        }


def create_pipeline(
    ocr_model: str = None,
    reasoning_model: str = None,
    device: str = "auto"
) -> CarDealDocumentPipeline:
    """
    Factory function to create a pipeline instance.
    
    Args:
        ocr_model: Custom OCR model path (optional)
        reasoning_model: Custom Qwen model path (optional)
        device: "auto", "cuda", or "cpu"
        
    Returns:
        Configured CarDealDocumentPipeline
    """
    return CarDealDocumentPipeline(
        ocr_model_path=ocr_model,
        reasoning_model_path=reasoning_model,
        device=device
    )
