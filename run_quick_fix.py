"""
Quick Fix Script for ISL Sign2Text System
Creates a working model quickly without complex setup
"""

import subprocess
import sys

def run_quick_fix():
    """Run the quick fix training"""
    print("Running Quick Fix for ISL Sign2Text System")
    print("=" * 50)
    print("This will create a working model that allows you to test all the new features.")
    print()
    
    try:
        # Run the quick fix training
        result = subprocess.run([sys.executable, "quick_fix_training.py"], 
                              capture_output=True, text=True, check=True)
        
        print("Quick fix completed successfully!")
        print()
        print("Your system is now ready!")
        print()
        print("Next Steps:")
        print("1. Run: streamlit run web_app/streamlit_app.py")
        print("2. Open your browser to http://localhost:8501")
        print("3. Test the new features in all tabs:")
        print("   - Recognition: Main gesture recognition")
        print("   - Analytics: View recognition statistics") 
        print("   - Settings: Configure SMS and parameters")
        print("   - Performance: View detailed performance dashboard")
        print()
        print("New Features Available:")
        print("- Real-time accuracy tracking")
        print("- Enhanced word suggestions")
        print("- Better timing (words stay visible longer)")
        print("- Clear button functionality")
        print("- Graphical visualization")
        print("- Configurable parameters")
        print("- Emergency gesture support")
        print()
        print("Note: This uses a simplified model for testing. For production use,")
        print("train with your actual gesture data using the full training scripts.")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print("Quick fix failed!")
        print("Error output:", e.stderr)
        return False

if __name__ == "__main__":
    success = run_quick_fix()
    if not success:
        print("\nQuick fix failed. Please check the errors above.")
        sys.exit(1)
    else:
        print("\nQuick fix completed successfully!")
        sys.exit(0)
