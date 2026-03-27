import os
import sys

def main():
    """Alias for run.py"""
    print("Starting Retail Intelligence Assistant via start.py...")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.system("streamlit run app.py")

if __name__ == "__main__":
    main()
