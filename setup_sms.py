#!/usr/bin/env python3
"""
SMS Setup Script for Sign2Text-ISL
This script helps you set up your Fast2SMS API key for the application.
"""

import os
import sys

def setup_sms_api():
    print("🔧 SMS Setup for Sign2Text-ISL")
    print("=" * 40)
    
    # Get API key from user
    api_key = input("Enter your Fast2SMS API key: ").strip()
    
    if not api_key:
        print("❌ No API key provided. Exiting.")
        return False
    
    # Set environment variable for current session
    os.environ["FAST2SMS_API_KEY"] = api_key
    
    # Create a .env file for persistence
    env_content = f"FAST2SMS_API_KEY={api_key}\n"
    
    try:
        with open(".env", "w") as f:
            f.write(env_content)
        print("✅ API key saved to .env file")
    except Exception as e:
        print(f"⚠️  Could not save to .env file: {e}")
        print("You can manually set the environment variable:")
        print(f"set FAST2SMS_API_KEY={api_key}")
    
    # Test the SMS function
    print("\n🧪 Testing SMS functionality...")
    
    try:
        # Add the current directory to Python path
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        
        from utils.helpers import send_sms
        
        # Get test phone number (without +91)
        test_phone = input("Enter a test phone number (10 digits only): ").strip()
        if not test_phone:
            print("⚠️  No test phone number provided. Skipping test.")
            return True
        
        # Send test SMS
        result = send_sms(
            "Test message from Sign2Text-ISL setup script", 
            [test_phone], 
            api_key=api_key, 
            use_mock=False
        )
        
        if result:
            print("✅ Test SMS sent successfully!")
        else:
            print("❌ Test SMS failed. Please check your API key and phone number.")
            
    except ImportError as e:
        print(f"❌ Could not import SMS function: {e}")
        print("Make sure you're running this script from the project root directory.")
        return False
    except Exception as e:
        print(f"❌ Error during test: {e}")
        return False
    
    print("\n🎉 Setup complete! You can now run the Streamlit app.")
    return True

if __name__ == "__main__":
    setup_sms_api()
