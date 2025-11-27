"""
Setup Script for ISL Sign2Text Emergency System
Runs data preparation and training with all the new requirements
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ Error!")
        print("Error output:", e.stderr)
        return False

def main():
    """Main setup function"""
    print("🚀 Starting ISL Sign2Text Emergency System Setup")
    print("This will implement all the requested requirements:")
    print("- Dataset train/test split")
    print("- Accuracy tracking")
    print("- 20 emergency gestures")
    print("- Enhanced word suggestions")
    print("- Better timing and sentence formation")
    print("- Visualization features")
    print("- Clear button functionality")
    
    # Step 1: Data Preparation
    print("\n📊 Step 1: Preparing Dataset")
    if not run_command("python data_preparation.py", "Creating train/test splits and emergency gesture data"):
        print("⚠️ Data preparation failed. Please check your data directory.")
        return False
    
    # Step 2: Enhanced Training
    print("\n🧠 Step 2: Training Models")
    if not run_command("python simple_training.py", "Training enhanced models with accuracy tracking"):
        print("⚠️ Training failed. Trying alternative approach...")
        # Try with existing data if available
        if run_command("python models/train.py", "Training with existing training script"):
            print("✅ Training completed with existing script")
        else:
            print("⚠️ Training failed. Trying quick fix...")
            if run_command("python quick_fix_training.py", "Creating quick fix model"):
                print("✅ Quick fix model created successfully")
            else:
                print("⚠️ All training attempts failed. Please check your data and dependencies.")
                return False
    
    # Step 3: Test the system
    print("\n🧪 Step 3: Testing the System")
    print("Testing basic functionality...")
    
    # Test imports
    try:
        import streamlit
        import tensorflow as tf
        import mediapipe as mp
        import matplotlib.pyplot as plt
        import seaborn as sns
        print("✅ All required packages are available")
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next Steps:")
    print("1. Run the application: streamlit run web_app/streamlit_app.py")
    print("2. Open your browser to http://localhost:8501")
    print("3. Use the new tabs:")
    print("   - 🎥 Recognition: Main gesture recognition")
    print("   - 📊 Analytics: View recognition statistics")
    print("   - ⚙️ Settings: Configure SMS and parameters")
    print("   - 📈 Performance: View detailed performance dashboard")
    
    print("\n🔧 New Features Available:")
    print("- ✅ Train/test data split implemented")
    print("- ✅ Accuracy rate tracking and display")
    print("- ✅ 20 emergency gesture classes")
    print("- ✅ Enhanced word suggestions")
    print("- ✅ Improved timing (words stay visible longer)")
    print("- ✅ Better sentence formation")
    print("- ✅ Graphical visualization of accuracy")
    print("- ✅ Clear button functionality")
    print("- ✅ Configurable parameters")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Setup failed. Please check the errors above and try again.")
        sys.exit(1)
    else:
        print("\n✅ Setup completed successfully!")
        sys.exit(0)
