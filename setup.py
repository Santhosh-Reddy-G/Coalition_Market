#!/usr/bin/env python3
"""
Setup and verification script for Coalition Market project
Run this to check if everything is ready before training
"""
import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
ENV_FILE = PROJECT_ROOT / ".env"

def check_env_file():
    """Verify .env file exists and has all required keys"""
    print("\n📋 Checking .env file...")
    if not ENV_FILE.exists():
        print(f"  ❌ .env file not found at {ENV_FILE}")
        return False
    
    with open(ENV_FILE) as f:
        env_vars = {}
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, value = line.strip().split("=", 1)
                env_vars[key] = value
    
    required = ["HF_TOKEN", "HF_USERNAME", "OPENAI_API_KEY", "ENV_SPACE_URL"]
    missing = [k for k in required if k not in env_vars]
    
    if missing:
        print(f"  ❌ Missing keys in .env: {missing}")
        return False
    
    # Check for placeholders
    placeholders = [k for k in required if k in env_vars and env_vars[k].startswith(("hf_YOUR", "your_", "sk-YOUR", "https://YOUR"))]
    if placeholders:
        print(f"  ❌ Placeholder values found: {placeholders}")
        return False
    
    print(f"  ✓ .env file is valid")
    print(f"    • HF_USERNAME = {env_vars['HF_USERNAME']}")
    print(f"    • ENV_SPACE_URL = {env_vars['ENV_SPACE_URL']}")
    return True

def check_dependencies():
    """Verify Python dependencies are installed"""
    print("\n📦 Checking dependencies...")
    required_packages = [
        "fastapi", "uvicorn", "httpx",
        "openai", "huggingface_hub", "datasets",
        "torch", "transformers", "peft", "trl"
    ]
    
    missing = []
    for pkg in required_packages:
        try:
            __import__(pkg.replace("-", "_"))
            print(f"  ✓ {pkg}")
        except Exception as e:
            print(f"  ❌ {pkg} — {e}")
            missing.append(pkg)
    
    if missing:
        print(f"\n  Install missing packages with:")
        print(f"    pip install {' '.join(missing)}")
        return False
    return True

def check_environment_server():
    """Check if environment server can be started"""
    print("\n🌐 Checking environment server...")
    server_path = PROJECT_ROOT / "environment" / "server.py"
    if not server_path.exists():
        print(f"  ❌ server.py not found at {server_path}")
        return False
    print(f"  ✓ server.py found")
    
    # Check dependencies for server
    try:
        import uvicorn
        from fastapi import FastAPI
        print(f"  ✓ FastAPI/Uvicorn dependencies available")
    except ImportError as e:
        print(f"  ❌ Missing server dependencies: {e}")
        return False
    
    return True

def check_notebook():
    """Check if notebook exists and is valid"""
    print("\n📓 Checking notebook...")
    notebook_path = PROJECT_ROOT / "training" / "train.ipynb"
    if not notebook_path.exists():
        print(f"  ❌ train.ipynb not found at {notebook_path}")
        return False
    print(f"  ✓ train.ipynb found")
    return True

def main():
    print("=" * 60)
    print("🚀 Coalition Market — Project Setup Checker")
    print("=" * 60)
    
    checks = [
        ("Environment (.env)", check_env_file),
        ("Python Dependencies", check_dependencies),
        ("Environment Server", check_environment_server),
        ("Notebook", check_notebook),
    ]
    
    results = []
    for name, check_fn in checks:
        try:
            results.append((name, check_fn()))
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    for name, passed in results:
        status = "✓" if passed else "❌"
        print(f"  {status} {name}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        print("\n✅ All checks passed! You're ready to:")
        print("   1. Start the environment server: python -m uvicorn environment.server:app --reload")
        print("   2. Open training/train.ipynb and run all cells")
    else:
        print("\n⚠️  Fix the issues above before continuing.")
        sys.exit(1)

if __name__ == "__main__":
    main()
