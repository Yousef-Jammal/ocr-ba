# Car Deal Document Intelligence System
## DocFormer-v2 (OCR) + Qwen2.5 (Reasoning)

A document processing pipeline for analyzing car dealership contracts using state-of-the-art AI models.

## 🏗️ Architecture

```
PDF Document
     │
     ▼
┌─────────────────────────────────────────────┐
│  Stage 1: DocFormer-v2 OCR                  │
│  (LayoutLMv3 - microsoft/layoutlmv3-base)   │
│  - PDF to image conversion                   │
│  - Text extraction with layout              │
│  - Signature/checkbox detection             │
└─────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────┐
│  EasyOCR + Tesseract fallbacks               │
│  - EasyOCR (CUDA/CPU) handles OCR w/out HF   │
│  - Tesseract OCR backs up when transformers fail
└─────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────┐
│  Stage 2: Field Extraction                  │
│  - Buyer info (name, address, phone)        │
│  - Vehicle info (VIN, make, model, year)    │
│  - Financial data (price, payments, fees)   │
│  - Dates and signatures                     │
└─────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────┐
│  Stage 3: Qwen2.5 Reasoning                 │
│  (Qwen/Qwen2.5-1.5B-Instruct)              │
│  - Validation & normalization               │
│  - Financial calculation checks             │
│  - Missing field detection                  │
│  - Warnings & recommendations               │
└─────────────────────────────────────────────┘
     │
     ▼
Structured Analysis Result
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

Installing the requirements also brings in `easyocr` and `numpy`, which keep the OCR engine running when the transformer-backed extractor needs a fallback.

### 2. Install External Tools

**EASYOCR OCR** (fallback OCR):
- Windows: Download from **
- Linux: `sudo apt install tesseract-ocr`
- Mac: `brew install tesseract`

**Poppler** (PDF processing):
- Windows: Download from [oschwartz10612](https://github.com/oschwartz10612/poppler-windows/releases)
- Linux: `sudo apt install poppler-utils`
- Mac: `brew install poppler`

**EasyOCR** (optional GPU/CPU OCR engine):
- Already included in `requirements.txt` so no extra install step is needed
- Used by `ocr_engine.py` when the transformer model or Tesseract cannot produce reliable text

### 3. Run the Server

```bash
python app.py
```

**First run will download models automatically:**
- `microsoft/layoutlmv3-base` (~400MB) - OCR model
- `Qwen/Qwen2.5-1.5B-Instruct` (~3GB) - Reasoning model

### 4. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Analyze a document
curl -X POST http://localhost:8000/analyze \
  -F "file=@contract.pdf"

# Extract only (no reasoning)
curl -X POST http://localhost:8000/extract \
  -F "file=@contract.pdf"
```

## 📁 Project Structure

```
backend/
├── app.py              # FastAPI server
├── pipeline.py         # Main processing pipeline
├── ocr_engine.py       # DocFormer-v2 OCR engine
├── reasoning_engine.py # Qwen2.5 reasoning engine
├── field_extractor.py  # Rule-based field extraction
├── validators.py       # Field validation utilities
├── config.py           # Configuration settings
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DOCFORMER_MODEL_PATH` | Path to custom OCR model | `microsoft/layoutlmv3-base` |
| `QWEN_MODEL_PATH` | Path to custom Qwen model | `Qwen/Qwen2.5-1.5B-Instruct` |
| `DEVICE` | Compute device | `auto` (cuda if available) |

### Using Local Models

```bash
# Set custom model paths
export DOCFORMER_MODEL_PATH=/path/to/your/ocr/model
export QWEN_MODEL_PATH=/path/to/your/qwen/model

# Run server
python app.py
```

## 📡 API Endpoints

### `POST /analyze`
Full document analysis with OCR + reasoning.

**Request:** Multipart form with PDF file
**Response:** Complete analysis with extracted fields, validation, warnings

### `POST /extract`
OCR extraction only (faster, no Qwen reasoning).

**Request:** Multipart form with PDF file
**Response:** Extracted text and fields

### `POST /analyze-text`
Analyze pre-extracted text.

**Request:** JSON with `text` and optional `query`
**Response:** Field extraction and analysis

### `POST /question`
Answer a specific question about a document.

**Request:** Multipart form with PDF + question
**Response:** Answer based on document content

### `GET /health`
Health check endpoint.

## 🎯 Extracted Fields

### Buyer Information
- Name, Address, City, State, ZIP
- Phone, Email

### Vehicle Information
- Year, Make, Model
- VIN (17-character validation)
- Mileage, Color, Stock Number

### Financial Information
- Cash Price, Down Payment
- Trade-In Value, Sales Tax
- Total Amount Due

### Document Elements
- Contract Date, Delivery Date
- Signatures (buyer, co-buyer, dealer)
- Initials and checkboxes

## 💡 Usage Examples

### Python Client

```python
import requests

# Analyze document
with open("contract.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/analyze",
        files={"file": f}
    )
    result = response.json()

# Access results
print("Buyer:", result["summary"]["buyer_name"])
print("Vehicle:", result["summary"]["vehicle"])
print("Warnings:", result["analysis"]["warnings"])
```

### Direct Pipeline Usage

```python
from pipeline import create_pipeline

# Create pipeline
pipeline = create_pipeline()

# Process document
with open("contract.pdf", "rb") as f:
    result = pipeline.process(f.read())

# Access structured data
print(result.extracted_fields["buyer_info"])
print(result.analysis["recommendations"])
```

## 🔒 Notes

- Models download automatically from HuggingFace on first use
- GPU (CUDA) is used automatically if available
- Tesseract serves as fallback when transformer models fail
- All processing happens locally - no data sent to external services

## 📝 License

MIT License
