"""
Model Download Script
=====================
Downloads the required models from HuggingFace.

Run this script ONCE before using the system to pre-download models.
This is optional - models will download automatically on first use.

Usage:
    python download_models.py
    
Or download specific model:
    python download_models.py --ocr-only
    python download_models.py --qwen-only
"""

import sys
import os


def download_ocr_model(model_name: str = "microsoft/layoutlmv3-base"):
    """Download the OCR model (LayoutLMv3 / DocFormer-v2 style)"""
    print(f"\n📥 Downloading OCR model: {model_name}")
    print("   This is the DocFormer-v2 style model for document understanding")
    print("   Size: ~400MB\n")
    
    try:
        from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
        
        print("   Downloading processor...")
        processor = LayoutLMv3Processor.from_pretrained(model_name, apply_ocr=True)
        
        print("   Downloading model...")
        model = LayoutLMv3ForTokenClassification.from_pretrained(model_name)
        
        print(f"   ✅ OCR model downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"   ❌ Failed to download OCR model: {e}")
        return False


def download_qwen_model(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    """Download the Qwen reasoning model"""
    print(f"\n📥 Downloading Qwen model: {model_name}")
    print("   This is the reasoning model for contract analysis")
    print("   Size: ~3GB\n")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print("   Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        print("   Downloading model (this may take several minutes)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        print(f"   ✅ Qwen model downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"   ❌ Failed to download Qwen model: {e}")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print("\n🔍 Checking dependencies...")
    
    required = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('PIL', 'Pillow'),
        ('cv2', 'OpenCV')
    ]
    
    missing = []
    for module, name in required:
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - NOT INSTALLED")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False
    
    return True


def main():
    print("=" * 60)
    print("🤖 CAR DEAL DOCUMENT INTELLIGENCE - MODEL DOWNLOAD")
    print("=" * 60)
    
    # Check dependencies first
    if not check_dependencies():
        sys.exit(1)
    
    # Parse arguments
    ocr_only = "--ocr-only" in sys.argv
    qwen_only = "--qwen-only" in sys.argv
    
    # Use custom paths if provided via environment
    ocr_model = os.environ.get("DOCFORMER_MODEL_PATH", "microsoft/layoutlmv3-base")
    qwen_model = os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen2.5-1.5B-Instruct")
    
    results = []
    
    if not qwen_only:
        results.append(("OCR", download_ocr_model(ocr_model)))
    
    if not ocr_only:
        results.append(("Qwen", download_qwen_model(qwen_model)))
    
    # Summary
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    
    all_success = True
    for name, success in results:
        status = "✅ Success" if success else "❌ Failed"
        print(f"   {name}: {status}")
        if not success:
            all_success = False
    
    if all_success:
        print("\n🎉 All models downloaded! Ready to use.")
        print("\nStart the server with: python app.py")
    else:
        print("\n⚠️ Some downloads failed. Check your internet connection.")
        print("Models will retry download on first use.")
    
    return 0 if all_success else 1


if __name__ == "__main__":
    sys.exit(main())
