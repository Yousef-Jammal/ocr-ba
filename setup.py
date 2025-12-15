"""
Setup Script for Car Deal Document Intelligence
===============================================
Run this script to set up the environment and download models.

Usage:
    python setup.py
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n🔧 {description}...")
    try:
        subprocess.run(cmd, check=True, shell=True)
        print(f"   ✅ Done!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed: {e}")
        return False


def check_python_version():
    """Check Python version"""
    print("\n🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("   ⚠️ Warning: Python 3.9+ recommended")
        return False
    
    print("   ✅ Python version OK")
    return True


def check_gpu():
    """Check for GPU availability"""
    print("\n🎮 Checking GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"   ✅ GPU detected: {gpu_name}")
            return True
        else:
            print("   ℹ️ No GPU detected - will use CPU (slower)")
            return False
    except ImportError:
        print("   ℹ️ PyTorch not installed yet")
        return False


def install_requirements():
    """Install Python requirements"""
    return run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python packages"
    )


def check_external_tools():
    """Check for Tesseract and Poppler"""
    print("\n🔍 Checking external tools...")
    
    # Check Tesseract
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        print("   ✅ Tesseract OCR found")
    except Exception:
        print("   ⚠️ Tesseract OCR not found")
        print("      Install from: https://github.com/UB-Mannheim/tesseract/wiki")
    
    # Check Poppler (pdf2image)
    try:
        from pdf2image import convert_from_bytes
        print("   ✅ Poppler (pdf2image) ready")
    except Exception:
        print("   ⚠️ Poppler not configured")
        print("      Install from: https://github.com/oschwartz10612/poppler-windows/releases")


def download_models():
    """Download AI models"""
    print("\n📥 Would you like to download the AI models now?")
    print("   This requires ~3.5GB of disk space and internet connection.")
    print("   Models: LayoutLMv3 (~400MB) + Qwen2.5-1.5B (~3GB)")
    
    response = input("\n   Download now? (y/n): ").strip().lower()
    
    if response == 'y':
        return run_command(
            f"{sys.executable} download_models.py",
            "Downloading models"
        )
    else:
        print("   ℹ️ Skipped - models will download on first use")
        return True


def create_env_file():
    """Create .env file from example if it doesn't exist"""
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists() and env_example.exists():
        print("\n📄 Creating .env file from example...")
        env_file.write_text(env_example.read_text())
        print("   ✅ Created .env file")


def main():
    print("=" * 60)
    print("🚗 CAR DEAL DOCUMENT INTELLIGENCE - SETUP")
    print("=" * 60)
    
    # Change to script directory
    os.chdir(Path(__file__).parent)
    
    # Run checks and setup
    check_python_version()
    
    # Install requirements
    print("\n📦 Installing dependencies...")
    if not install_requirements():
        print("\n❌ Failed to install requirements")
        print("   Try manually: pip install -r requirements.txt")
        return 1
    
    # Check GPU
    check_gpu()
    
    # Check external tools
    check_external_tools()
    
    # Create .env file
    create_env_file()
    
    # Download models
    download_models()
    
    # Summary
    print("\n" + "=" * 60)
    print("SETUP COMPLETE")
    print("=" * 60)
    
    print("\n🚀 To start the server:")
    print("   python app.py")
    
    print("\n📖 API will be available at:")
    print("   http://localhost:8000")
    print("   http://localhost:8000/docs (Swagger UI)")
    
    print("\n🧪 To test with a PDF:")
    print("   python test_pipeline.py your_contract.pdf")
    
    print("\n🧪 To test with sample data:")
    print("   python test_pipeline.py --sample")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
