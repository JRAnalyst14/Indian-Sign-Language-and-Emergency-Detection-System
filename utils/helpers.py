import numpy as np
import os
import requests

# --- Landmark Normalization ---
def _normalize_single_hand(landmarks_list):
    """Normalizes landmarks for a single hand."""
    landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in landmarks_list.landmark])
    origin = landmarks_np[0].copy() # Wrist as origin
    landmarks_translated = landmarks_np - origin
    
    max_val = np.max(np.abs(landmarks_translated))
    if max_val == 0:
        return landmarks_translated.flatten()
        
    landmarks_normalized = landmarks_translated / max_val
    return landmarks_normalized.flatten()

def normalize_landmarks_for_inference(mp_results):
    """
    Extracts, normalizes, and combines landmarks for both single and two-hand gestures.
    Dynamically handles both 1-hand (63 features) and 2-hand (126 features) configurations.
    """
    num_features_per_hand = 21 * 3
    num_hands_detected = len(mp_results.multi_hand_landmarks) if mp_results.multi_hand_landmarks else 0
    
    # Determine output size based on number of hands detected
    if num_hands_detected == 0:
        # No hands detected, return zeros for single hand
        return np.zeros(num_features_per_hand, dtype=np.float32)
    elif num_hands_detected == 1:
        # Single hand detected, return 63 features
        hand_landmarks = mp_results.multi_hand_landmarks[0]
        return _normalize_single_hand(hand_landmarks)
    else:
        # Two hands detected, return 126 features
        num_total_features = 2 * num_features_per_hand
        frame_landmarks = np.zeros(num_total_features, dtype=np.float32)
        
        for hand_idx, hand_landmarks in enumerate(mp_results.multi_hand_landmarks):
            if hand_idx >= 2:  # Only process first 2 hands
                break
                
            normalized_landmarks = _normalize_single_hand(hand_landmarks)
            
            # Get handedness (Left vs. Right)
            if hasattr(mp_results, 'multi_handedness') and mp_results.multi_handedness:
                handedness = mp_results.multi_handedness[hand_idx].classification[0].label
                
                # Place landmarks in the correct part of the array
                if handedness == 'Left':
                    frame_landmarks[:num_features_per_hand] = normalized_landmarks
                elif handedness == 'Right':
                    frame_landmarks[num_features_per_hand:] = normalized_landmarks
            else:
                # If no handedness info, place in order
                if hand_idx == 0:
                    frame_landmarks[:num_features_per_hand] = normalized_landmarks
                elif hand_idx == 1:
                    frame_landmarks[num_features_per_hand:] = normalized_landmarks
                
        return frame_landmarks


# --- SMS Notification ---
def send_sms(message_body, recipient_numbers, api_key=None, use_mock=False):
    """
    Sends an SMS using the Fast2SMS API.

    Args:
        message_body (str): The message to send.
        recipient_numbers (list[str]): A list of phone numbers to send the SMS to.
        api_key (str, optional): Your Fast2SMS API key. Defaults to None.
        use_mock (bool, optional): If True, prints the message instead of sending. Defaults to True.
    """
    if use_mock:
        print("--- MOCK SMS ---")
        print(f"To: {', '.join(recipient_numbers)}")
        print(f"Message: {message_body}")
        print("------------------")
        return True

    # --- Real SMS Sending Logic ---
    # Retrieve API key from environment variables if not provided
    if api_key is None:
        api_key = os.getenv("FAST2SMS_API_KEY")

    if not api_key:
        print("Error: Fast2SMS API key not found. Set the FAST2SMS_API_KEY environment variable.")
        return False

    try:
        # Build headers and payload for Fast2SMS
        headers = {
            "authorization": api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "route": "q",
            "language": "english",
            "flash": 0,
            "numbers": ",".join(recipient_numbers) if isinstance(recipient_numbers, (list, tuple)) else recipient_numbers,
            "message": message_body
        }
        # POST to Fast2SMS URL (ensure FAST2SMS_URL is defined or use default dev endpoint)
        FAST2SMS_URL = os.getenv('FAST2SMS_URL', 'https://www.fast2sms.com/dev/bulkV2')

        response = requests.post(FAST2SMS_URL, json=payload, headers=headers, timeout=10)
        response.raise_for_status()  # Raise an exception for bad status codes
        
        response_data = response.json()
        print(f"SMS API Response: {response_data}")
        
        if response_data.get("return") is True:
            print("SMS sent successfully!")
            return True
        else:
            error_msg = response_data.get('message', 'Unknown error')
            print(f"Error sending SMS: {error_msg}")
            print(f"Full response: {response_data}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"Network error while sending SMS: {e}")
        return False
    except Exception as e:
        print(f"Unexpected error while sending SMS: {e}")
        return False

if __name__ == '__main__':
    # Example usage
    EMERGENCY_MESSAGE = "EMERGENCY ALERT: A person needs help at [Location]. Please respond immediately."
    RECIPIENT_NUMBERS = ["9888157811", "9888157810"] # Replace with real numbers

    # # Mock call (for testing without sending)
    # send_sms(EMERGENCY_MESSAGE, RECIPIENT_NUMBERS, use_mock=True)

    # Real call (uncomment to use)
    # Make sure to set your API key as an environment variable:
    # send_sms(EMERGENCY_MESSAGE, RECIPIENT_NUMBERS, use_mock=False)
