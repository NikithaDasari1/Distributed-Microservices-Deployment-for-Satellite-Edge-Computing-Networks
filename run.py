import os
import subprocess
import sys

def check_setup():
    print("🚀 Initializing Satellite Edge Mission Control Pre-flight...")

    # 1. Check for Folders
    for folder in ['templates', 'static']:
        if not os.path.exists(folder):
            print(f"❌ Error: '{folder}' directory missing.")
            return False

    # 2. Check for Dataset
    if not os.path.exists('satellite_data.csv'):
        print("⚠️ Warning: 'satellite_data.csv' not found. Generating sample data...")
        try:
            import generate_data
            generate_data.generate_satellite_dataset()
        except ImportError:
            print("❌ Error: 'generate_data.py' script missing.")
            return False

    # 3. Check for Trained Model (The Brain)
    if not os.path.exists('satellite_model.pth'):
        print("⚠️ Warning: 'satellite_model.pth' missing. Training MADRL agents...")
        try:
            # Running training as a subprocess to ensure clean environment
            subprocess.run([sys.executable, 'train_madrl.py'], check=True)
        except Exception as e:
            print(f"❌ Training Failed: {e}")
            return False

    print("✅ All systems nominal. Launching Flask Server...\n")
    return True

if __name__ == "__main__":
    if check_setup():
        # Start the Flask app
        subprocess.run([sys.executable, 'app.py'])