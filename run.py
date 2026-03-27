import os
import sys

def main():
    """Entry point for the Streamlit application."""
    print("Starting Retail Intelligence Assistant...")
    # Add the current directory to python path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    # Run the streamlit app
    os.system("streamlit run app.py")

if __name__ == "__main__":
    main()
