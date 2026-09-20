from pathlib import Path
import subprocess, sys

root_dir = Path(__file__).parent
app_path = (root_dir / "src" / "script_from_scratch" / "calculus_modules" / "app.py")

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=app_path.parent)