"""
Car Deal Document Intelligence API
==================================
FastAPI server for processing car dealership contracts.

DocFormer-v2 (OCR) + Qwen2.5 (Reasoning) Pipeline

SETUP FOR TESTERS:
1. Install: pip install -r requirements.txt
2. Run: python app.py
3. Models will auto-download on first request

Or with custom models:
  DOCFORMER_MODEL_PATH=/path/to/model QWEN_MODEL_PATH=/path/to/qwen python app.py
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import logging
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Car Deal Document Intelligence",
    description="DocFormer-v2 OCR + Qwen2.5 Reasoning for car contract analysis",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Pipeline Initialization (Lazy Loading)
# ============================================================================

_pipeline = None

def get_pipeline():
    """Get or create the pipeline instance (lazy loading)"""
    global _pipeline
    if _pipeline is None:
        logger.info("Initializing document processing pipeline...")
        from pipeline import create_pipeline
        _pipeline = create_pipeline()
        logger.info("Pipeline ready!")
    return _pipeline


# ============================================================================
# Request/Response Models
# ============================================================================

class AnalyzeRequest(BaseModel):
    query: Optional[str] = None


class TextAnalyzeRequest(BaseModel):
    text: str
    query: Optional[str] = None


class QuestionRequest(BaseModel):
    question: str


class ValidateFieldsRequest(BaseModel):
    fields: Dict[str, Any]


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """API information"""
    return {
        "name": "Car Deal Document Intelligence API",
        "version": "2.0.0",
        "models": {
            "ocr": "DocFormer-v2 (LayoutLMv3)",
            "reasoning": "Qwen2.5-1.5B-Instruct"
        },
        "endpoints": {
            "/analyze": "POST - Full analysis (PDF upload)",
            "/extract": "POST - OCR extraction only (PDF upload)",
            "/analyze-text": "POST - Analyze pre-extracted text",
            "/question": "POST - Answer question about document",
            "/validate-fields": "POST - Validate extracted fields",
            "/health": "GET - Health check"
        }
    }


@app.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    query: Optional[str] = None
):
    """
    Full document analysis: OCR + Field Extraction + Qwen Analysis
    
    Upload a PDF and get complete analysis including:
    - Extracted text and layout
    - Structured fields (buyer, vehicle, financial)
    - Validation results
    - Warnings and recommendations
    """
    try:
        logger.info(f"Analyzing document: {file.filename}")
        
        # Read PDF
        pdf_bytes = await file.read()
        
        # Process through pipeline
        pipeline = get_pipeline()
        result = pipeline.process(pdf_bytes, query=query)
        
        return JSONResponse(content=result.to_dict())
        
    except Exception as e:
        logger.error(f"Error analyzing document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract")
async def extract_only(file: UploadFile = File(...)):
    """
    OCR extraction only (faster, no Qwen reasoning)
    
    Use this when you just need the text and fields extracted,
    without the AI analysis.
    """
    try:
        logger.info(f"Extracting document: {file.filename}")
        
        pdf_bytes = await file.read()
        pipeline = get_pipeline()
        result = pipeline.extract_only(pdf_bytes)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error extracting document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-text")
async def analyze_text(request: TextAnalyzeRequest):
    """
    Analyze pre-extracted text
    
    Use this when you already have OCR output and just want
    field extraction and Qwen analysis.
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.analyze_text(request.text, request.query)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error analyzing text: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/question")
async def answer_question(
    file: UploadFile = File(...),
    question: str = Body(..., embed=True)
):
    """
    Answer a specific question about the document
    
    Upload a PDF and ask any question about its contents.
    """
    try:
        logger.info(f"Answering question about: {file.filename}")
        
        pdf_bytes = await file.read()
        pipeline = get_pipeline()
        answer = pipeline.answer_question(pdf_bytes, question)
        
        return JSONResponse(content={
            "question": question,
            "answer": answer
        })
        
    except Exception as e:
        logger.error(f"Error answering question: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/validate-fields")
async def validate_fields(request: ValidateFieldsRequest):
    """
    Validate and normalize extracted fields
    
    Send a dictionary of fields to validate phone numbers,
    emails, VINs, dates, and currency values.
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.reasoning_engine.validate_fields(request.fields)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error validating fields: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """
    Health check endpoint
    
    Returns status and model information.
    """
    return {
        "status": "healthy",
        "models": {
            "ocr": "DocFormer-v2 (LayoutLMv3)",
            "reasoning": "Qwen2.5-1.5B-Instruct"
        },
        "pipeline_loaded": _pipeline is not None
    }


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Run the API server"""
    import uvicorn
    
    print("\n" + "=" * 60)
    print("🚗 CAR DEAL DOCUMENT INTELLIGENCE API")
    print("=" * 60)
    print("\nModels:")
    print("  📄 OCR: DocFormer-v2 (LayoutLMv3)")
    print("  🧠 Reasoning: Qwen2.5-1.5B-Instruct")
    print("\nModels will download automatically on first use.")
    print("Set DOCFORMER_MODEL_PATH and QWEN_MODEL_PATH for custom models.")
    print("\n" + "=" * 60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
