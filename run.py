import os
import sys
import subprocess
import time
import threading
import webbrowser

def install_dependencies():
    print("Checking dependencies...")
    try:
        import fastapi
        import uvicorn
        import requests
    except ImportError:
        print("Missing core dependencies. Installing from requirements.txt...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed.")

def run_server():
    print("Starting TrustRAG-CDSS Backend Server...")
    # Change directory to backend so relative imports work
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))
    
    # We use subprocess instead of direct uvicorn.run to allow the script to continue and open the browser
    subprocess.run([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"])

if __name__ == "__main__":
    print("==================================================")
    print("    TrustRAG-CDSS Prototype Setup & Launcher      ")
    print("==================================================")
    
    install_dependencies()
    
    # Start server in background thread
    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()
    
    print("Waiting for server to start...")
    time.sleep(3) # Give uvicorn a moment to bind to the port
    
    url = "http://127.0.0.1:8000"
    print(f"Launching Clinician Dashboard at {url}")
    webbrowser.open(url)
    
    print("\nServer is running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down server...")
