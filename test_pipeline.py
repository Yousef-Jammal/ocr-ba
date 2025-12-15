"""
Test Script for Car Deal Document Intelligence
==============================================
Use this to test the pipeline without running the API server.

Usage:
    python test_pipeline.py path/to/contract.pdf
    
Or test with sample text:
    python test_pipeline.py --sample
"""

import sys
import json
from pathlib import Path


def test_with_pdf(pdf_path: str):
    """Test the pipeline with a PDF file"""
    from pipeline import create_pipeline
    
    print("=" * 60)
    print("CAR DEAL DOCUMENT INTELLIGENCE - TEST")
    print("=" * 60)
    
    # Create pipeline
    print("\n📦 Creating pipeline...")
    pipeline = create_pipeline()
    
    # Read PDF
    print(f"\n📄 Processing: {pdf_path}")
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    # Process
    result = pipeline.process(pdf_bytes)
    
    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print("\n📋 SUMMARY:")
    print(f"   Buyer: {result.summary['buyer_name']}")
    print(f"   Vehicle: {result.summary['vehicle']}")
    print(f"   VIN: {result.summary['vin']}")
    print(f"   Price: {result.summary['price']}")
    print(f"   Complete: {result.summary['is_complete']}")
    
    print("\n📝 EXTRACTED FIELDS:")
    print(f"   Buyer Info: {json.dumps(result.extracted_fields.get('buyer_info', {}), indent=6)}")
    print(f"   Vehicle Info: {json.dumps(result.extracted_fields.get('vehicle_info', {}), indent=6)}")
    print(f"   Financial: {json.dumps(result.extracted_fields.get('financial', {}), indent=6)}")
    
    if result.extracted_fields.get('missing_required'):
        print(f"\n⚠️ MISSING REQUIRED FIELDS:")
        for field in result.extracted_fields['missing_required']:
            print(f"   - {field}")
    
    if result.analysis.get('warnings'):
        print(f"\n⚠️ WARNINGS:")
        for warning in result.analysis['warnings']:
            print(f"   - {warning}")
    
    if result.analysis.get('recommendations'):
        print(f"\n💡 RECOMMENDATIONS:")
        for rec in result.analysis['recommendations']:
            print(f"   - {rec}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
    return result


def test_with_sample_text():
    """Test with sample contract text"""
    from pipeline import create_pipeline
    
    sample_text = """
    BUYER'S ORDER
    
    Date: 12/14/2025
    
    Buyer: John Michael Smith
    Address: 123 Main Street
    City: Denver State: CO ZIP: 80202
    Phone: (303) 555-1234
    Email: john.smith@email.com
    
    VEHICLE INFORMATION:
    Year: 2024
    Make: Toyota
    Model: Camry
    VIN: 1HGBH41JXMN109186
    Mileage: 15,234
    Color: Silver
    Stock #: T12345
    
    FINANCIAL SUMMARY:
    Cash Price: $28,500.00
    Down Payment: $5,000.00
    Trade-In Allowance: $8,000.00
    Sales Tax: $1,425.00
    Title Fee: $50.00
    Registration: $150.00
    Total Amount Due: $17,125.00
    
    DEALER: Mountain View Auto Sales
    Salesperson: Jane Doe
    
    _________________________
    Buyer Signature
    
    _________________________
    Dealer Signature
    """
    
    print("=" * 60)
    print("TESTING WITH SAMPLE TEXT")
    print("=" * 60)
    
    pipeline = create_pipeline()
    result = pipeline.analyze_text(sample_text)
    
    print("\n📝 EXTRACTED FIELDS:")
    print(json.dumps(result['extracted_fields'], indent=2))
    
    print("\n🧠 ANALYSIS:")
    print(json.dumps(result['analysis'], indent=2))
    
    return result


def test_ocr_only(pdf_path: str):
    """Test just the OCR extraction"""
    from ocr_engine import create_ocr_engine
    
    print("=" * 60)
    print("OCR EXTRACTION TEST")
    print("=" * 60)
    
    ocr = create_ocr_engine()
    
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    result = ocr.extract_document(pdf_bytes)
    
    print(f"\n📄 Pages: {result['page_count']}")
    print(f"\n📝 Text Preview (first 500 chars):")
    print(result['full_text'][:500])
    
    return result


def test_field_extraction(text: str):
    """Test field extraction from text"""
    from field_extractor import extract_car_contract_fields
    
    print("=" * 60)
    print("FIELD EXTRACTION TEST")
    print("=" * 60)
    
    result = extract_car_contract_fields(text)
    
    print(json.dumps(result, indent=2))
    
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python test_pipeline.py <pdf_path>     - Test with PDF")
        print("  python test_pipeline.py --sample       - Test with sample text")
        print("  python test_pipeline.py --ocr <pdf>    - Test OCR only")
        sys.exit(1)
    
    arg = sys.argv[1]
    
    if arg == "--sample":
        test_with_sample_text()
    elif arg == "--ocr" and len(sys.argv) > 2:
        test_ocr_only(sys.argv[2])
    elif Path(arg).exists():
        test_with_pdf(arg)
    else:
        print(f"File not found: {arg}")
        sys.exit(1)
