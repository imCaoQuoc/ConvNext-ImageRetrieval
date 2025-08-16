#!/usr/bin/env python
"""
Simple script to run the ConvNext Image Retrieval application
"""

import os
import sys
import subprocess

def main():
    """Run the Streamlit application"""
    print("="*50)
    print("ConvNext Image Retrieval System")
    print("="*50)
    print()
    
    # Check if streamlit is installed
    try:
        import streamlit
        print("✅ Streamlit is installed")
    except ImportError:
        print("❌ Streamlit is not installed")
        print("Please run: pip install -r requirements.txt")
        return 1
    
    # Check if other dependencies are installed
    try:
        import torch
        import faiss
        import PIL
        print("✅ Core dependencies are installed")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return 1
    
    # Run the application
    print()
    print("Starting Streamlit application...")
    print("The app will open in your browser automatically.")
    print("If not, navigate to: http://localhost:8501")
    print()
    print("Press Ctrl+C to stop the server")
    print("-"*50)
    
    try:
        # Run streamlit
        subprocess.run(["streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\n\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())