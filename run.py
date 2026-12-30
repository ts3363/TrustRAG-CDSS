import os
import subprocess
import sys
import time
import urllib.request
import webbrowser


def install_dependencies():
    print("Checking dependencies...")
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
        import requests  # noqa: F401
    except ImportError:
        print("Missing core dependencies. Installing from requirements.txt...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed.")


def wait_for_server(health_url: str, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


if __name__ == "__main__":
    print("==================================================")
    print("    TrustRAG-CDSS Prototype Setup & Launcher      ")
    print("==================================================")

    install_dependencies()

    port = os.getenv("PORT", "8080")
    backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
    print(f"Starting TrustRAG-CDSS Backend Server on http://127.0.0.1:{port} ...")

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=backend_dir,
    )

    url = f"http://127.0.0.1:{port}"
    print("Waiting for server readiness (/api/health)...")
    if wait_for_server(f"{url}/api/health", timeout_s=60.0):
        print(f"Launching Clinician Dashboard at {url}")
        webbrowser.open(url)
    else:
        print(f"Server did not respond within 60s. Check logs above or open {url} manually.")

    print("\nServer is running. Press Ctrl+C to stop.")
    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
