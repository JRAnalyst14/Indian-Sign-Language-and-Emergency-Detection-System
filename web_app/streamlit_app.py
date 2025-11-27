import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import time
from collections import deque
import sys
import os
import pandas as pd

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If python-dotenv is not installed, try to load .env manually
    if os.path.exists('.env'):
        with open('.env', 'r') as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

# Add parent directory to path to import helper functions
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.helpers import normalize_landmarks_for_inference, send_sms
from utils.sentence_generator import form_sentence_from_gestures, get_word_suggestions, is_emergency_gesture, get_emergency_priority
from utils.visualization import update_recognition_accuracy, update_emergency_detection, get_current_accuracy_rate, create_performance_dashboard, get_performance_summary
try:
    from utils.yolo_integration import load_yolo_model
except ImportError:
    from utils.yolo_simple import load_yolo_model

# --- Configuration ---
# Build paths relative to the script's location for robustness
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Model Paths
CLASSIFIER_MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'unified_model.keras')
T5_MODEL_PATH = os.path.join(PROJECT_ROOT, 'nlp', 'checkpoints', 't5_finetuned')
YOLO_MODEL_PATH = os.path.join(PROJECT_ROOT, 'yolo_weights', 'yolov5s.pt')  # Updated to use our weights
LABEL_CLASSES_PATH = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'unified_label_classes.npy')

# Parameters
NUM_FEATURES_SINGLE_HAND = 21 * 3  # 1 hand * 21 landmarks * 3 coords
NUM_FEATURES_TWO_HANDS = 2 * 21 * 3  # 2 hands * 21 landmarks * 3 coords
MODEL_FEATURES = NUM_FEATURES_SINGLE_HAND  # Model expects 63 features (single hand)
PREDICTION_THRESHOLD = 0.5  # Lowered threshold for better recognition
SENTENCE_BUFFER_SIZE = 15 # Number of words to buffer for sentence generation
WORD_DISPLAY_DURATION = 3.0  # Words stay visible for 3 seconds
SENTENCE_TIMEOUT = 8.0  # Complete sentence timeout
LETTER_COOLDOWN = 2.0  # Minimum time between any letter detections (increased for single letter detection)

# --- Word Suggestions and Sentence Generation ---
# Now handled by the dedicated sentence_generator module

# --- Load Models ---
@st.cache_resource
def load_models():
    """Load all models and tokenizers."""
    # Gesture Classifier
    try:
        classifier_model = tf.keras.models.load_model(CLASSIFIER_MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading classifier model: {e}")
        classifier_model = None

    # T5 Sentence Generator
    try:
        # Check if the T5 model directory exists and has content
        if os.path.exists(T5_MODEL_PATH) and os.listdir(T5_MODEL_PATH):
            t5_tokenizer = T5Tokenizer.from_pretrained(T5_MODEL_PATH)
            t5_model = T5ForConditionalGeneration.from_pretrained(T5_MODEL_PATH)
        else:
            # Use a pre-trained T5 model as fallback
            st.warning("T5 model not found locally. Using pre-trained model from Hugging Face.")
            t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
            t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
    except Exception as e:
        st.warning(f"Could not load T5 model: {e}. T5 sentence generation will be disabled.")
        t5_tokenizer, t5_model = None, None

    # YOLOv5 Emergency Detector
    try:
        if os.path.exists(YOLO_MODEL_PATH):
            yolo_model = load_yolo_model(weights_path=YOLO_MODEL_PATH, device='cpu')
            st.success("YOLOv5 model loaded successfully!")
        else:
            st.warning("YOLOv5 model not found. Emergency detection will be disabled.")
            yolo_model = None
    except Exception as e:
        st.warning(f"Could not load YOLOv5 model: {e}. Emergency detection will be disabled.")
        yolo_model = None
        
    # Label Classes
    try:
        label_classes = np.load(LABEL_CLASSES_PATH)
    except Exception as e:
        st.error(f"Error loading label classes: {e}")
        label_classes = []

    return classifier_model, t5_tokenizer, t5_model, yolo_model, label_classes

classifier_model, t5_tokenizer, t5_model, yolo_model, label_classes = load_models()

# --- MediaPipe Initialization ---
mp_hands = mp.solutions.hands.Hands(
    max_num_hands=2, # Support both single and two-hand gestures
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# --- Streamlit App UI ---
st.title("🖐️ Indian Sign Language to Text & Emergency Detection")
st.markdown("This app uses your webcam to translate ISL gestures into text and detect emergencies.")

# --- App State Management (Initialize First) ---
if 'sentence' not in st.session_state:
    st.session_state.sentence = deque(maxlen=SENTENCE_BUFFER_SIZE)
if 'last_prediction_time' not in st.session_state:
    st.session_state.last_prediction_time = time.time()
if 'last_emergency_time' not in st.session_state:
    st.session_state.last_emergency_time = 0
if 'word_suggestions' not in st.session_state:
    st.session_state.word_suggestions = []
if 'sentence_formed' not in st.session_state:
    st.session_state.sentence_formed = ""
if 'emergency_detected' not in st.session_state:
    st.session_state.emergency_detected = False
if 'emergency_word' not in st.session_state:
    st.session_state.emergency_word = ""
if 'last_letter_time' not in st.session_state:
    st.session_state.last_letter_time = {}
if 'last_added_letter' not in st.session_state:
    st.session_state.last_added_letter = None
if 'last_any_letter_time' not in st.session_state:
    st.session_state.last_any_letter_time = 0

# Add tabs for different features
tab1, tab2, tab3 = st.tabs(["🎥 Recognition", "📊 Analytics", "⚙️ Settings"])

with tab1:
    # Main recognition interface
    st.markdown("### 🎥 Live Recognition")
    
    run = st.checkbox('Run Webcam', key='main_webcam')
    
    # Create sidebar for emergency gesture images
    with st.sidebar:
        st.markdown("### 🚨 **Emergency Gestures Reference**")
        
        # Define emergency gesture images path
        emergency_images_path = os.path.join(PROJECT_ROOT, "Emergency Gestures For Website")
        
        # Create tabs for different gesture categories
        gesture_tab1, gesture_tab2 = st.tabs(["🚨 Emergency", "🆘 Help"])
        
        with gesture_tab1:
            emergency_images = [
                ("EMERGENCY", "EMERGENCY.png"),
                ("FIRE", "FIRE.png"),
                ("POLICE", "POLICE.png"),
                ("DANGER", "DANGER.png"),
                ("ACCIDENT", "ACCIDENT.png")
            ]
            
            for gesture_name, image_file in emergency_images:
                image_path = os.path.join(emergency_images_path, image_file)
                if os.path.exists(image_path):
                    st.image(image_path, caption=gesture_name, use_container_width=True)
                else:
                    st.warning(f"Image not found: {image_file}")
        
        with gesture_tab2:
            help_images = [
                ("HELP", "HELP.png"),
                ("DOCTOR", "DOCTOR.png"),
                ("AMBULANCE", "AMBU;LANCE.png")
            ]
            
            for gesture_name, image_file in help_images:
                image_path = os.path.join(emergency_images_path, image_file)
                if os.path.exists(image_path):
                    st.image(image_path, caption=gesture_name, use_container_width=True)
                else:
                    st.warning(f"Image not found: {image_file}")
    
    # Main content area - wider layout
    col_camera, col_features = st.columns([7, 3])

    with col_camera:
        st.markdown("### 🎥 **Live Camera Feed**")
        FRAME_WINDOW = st.image([])
        
        col1, col2 = st.columns(2)
        predicted_label_display = col1.empty()
        predicted_sentence_display = col2.empty()
        emergency_alert_display = st.empty()
        
        # Add hand detection status
        hand_status_display = st.empty()
        
        # Add clear button and accuracy feedback
        col_clear, col_feedback = st.columns(2)
        
        with col_clear:
            if st.button("🗑️ Clear Recognition", key='clear_recognition'):
                st.session_state.sentence.clear()
                st.session_state.word_suggestions = []
                st.session_state.sentence_formed = ""
                st.session_state.emergency_detected = False
                st.session_state.emergency_word = ""
                st.session_state.last_any_letter_time = 0
                st.session_state.last_letter_time = {}
                st.session_state.last_added_letter = None
                st.rerun()
        
        with col_feedback:
            if len(st.session_state.sentence) > 0:
                last_prediction = st.session_state.sentence[-1] if st.session_state.sentence else ""
                if last_prediction:
                    st.write(f"Last prediction: **{last_prediction}**")
                    feedback_col1, feedback_col2 = st.columns(2)
                    with feedback_col1:
                        if st.button("✓ Correct", key='feedback_correct'):
                            # Update accuracy with correct prediction
                            update_recognition_accuracy(last_prediction, 1.0, is_correct=True)
                            st.success("Feedback recorded!")
                    with feedback_col2:
                        if st.button("✗ Incorrect", key='feedback_incorrect'):
                            # Update accuracy with incorrect prediction
                            update_recognition_accuracy(last_prediction, 0.5, is_correct=False)
                            st.error("Feedback recorded!")

    with col_features:
        st.markdown("### 📝 **Communication Features**")
        word_suggestions_display = st.empty()
        sentence_formed_display = st.empty()

with tab2:
    # Analytics tab
    st.markdown("### 📊 Recognition Analytics")
    
    # Performance summary
    summary = get_performance_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Gestures", summary['total_gestures'])
    with col2:
        st.metric("Accuracy Rate", f"{summary['accuracy_rate']:.1%}")
    with col3:
        st.metric("Emergency Detections", summary['emergency_detections'])
    with col4:
        st.metric("Avg Confidence", f"{summary['confidence_stats']['mean']:.3f}")
    
    # Top gestures
    if summary['top_gestures']:
        st.markdown("#### Most Recognized Gestures")
        top_gestures_df = pd.DataFrame(list(summary['top_gestures'].items()), columns=['Gesture', 'Count'])
        st.bar_chart(top_gestures_df.set_index('Gesture'))

with tab3:
    # Settings tab
    st.markdown("### ⚙️ Configuration Settings")
    
    with st.expander("🔧 SMS Configuration", expanded=False):
        st.markdown("Configure emergency SMS settings:")
        
        # API Key input
        api_key_input = st.text_input(
            "Fast2SMS API Key", 
            value=os.getenv("FAST2SMS_API_KEY", ""),
            type="password",
            help="Enter your Fast2SMS API key"
        )
        
        # Phone number input
        phone_number = st.text_input(
            "Emergency Contact Number", 
            value="9999999999",
            help="Enter the phone number to receive emergency alerts (with country code, e.g., +919999999999)"
        )
        
        # Update environment variable if API key is provided
        if api_key_input:
            os.environ["FAST2SMS_API_KEY"] = api_key_input
            st.success("API key updated!")
        
        # Test SMS button - Now sends actual emergency messages
        if st.button("Test SMS"):
            if api_key_input and phone_number:
                # Build emergency message from current session state
                emergency_message = ""

                # Check if there are any gestures/emergencies detected
                if len(st.session_state.sentence) > 0:
                    # Check if it's an emergency gesture
                    is_emergency = is_emergency_gesture(list(st.session_state.sentence))

                    if is_emergency:
                        # Use the emergency sentence formation
                        emergency_message = form_sentence_from_gestures(st.session_state.sentence)
                        emergency_priority = get_emergency_priority(list(st.session_state.sentence))
                        if emergency_priority > 1:
                            emergency_message = f"{emergency_message} (Priority {emergency_priority})"
                    else:
                        # Form sentence from current gestures
                        emergency_message = form_sentence_from_gestures(st.session_state.sentence)

                        # If no meaningful sentence, use raw gestures
                        if not emergency_message or emergency_message.strip() == "":
                            raw_gestures = " ".join(list(st.session_state.sentence)).strip()
                            if raw_gestures:
                                emergency_message = f"Detected gestures: {raw_gestures}"

                # If no gestures detected, send a test emergency message
                if not emergency_message:
                    emergency_message = "🚨 EMERGENCY TEST: Fire detected - immediate assistance required!"

                # Add timestamp and app identifier
                timestamp = time.strftime("%H:%M:%S")
                full_message = f"Sign2Text-ISL Alert [{timestamp}]: {emergency_message}"

                test_result = send_sms(full_message, [phone_number], api_key=api_key_input, use_mock=False)
                if test_result:
                    st.success(f"Emergency SMS sent successfully! Message: '{full_message}'")
                else:
                    st.error("Failed to send emergency SMS. Please check your API key and phone number.")
            else:
                st.error("Please provide both API key and phone number.")
    
    with st.expander("🎛️ Recognition Settings", expanded=False):
        st.markdown("Adjust recognition parameters:")
        
        # Adjustable parameters
        new_threshold = st.slider("Prediction Threshold", 0.1, 1.0, PREDICTION_THRESHOLD, 0.1)
        word_duration = st.slider("Word Display Duration (seconds)", 1.0, 10.0, WORD_DISPLAY_DURATION, 0.5)
        sentence_timeout = st.slider("Sentence Timeout (seconds)", 3.0, 15.0, SENTENCE_TIMEOUT, 0.5)
        
        # Test mode for automatic accuracy feedback
        test_mode = st.checkbox("Enable Test Mode", value=False, 
                               help="Automatically estimate accuracy based on confidence scores")
        
        if st.button("Apply Settings"):
            st.session_state.prediction_threshold = new_threshold
            st.session_state.word_display_duration = word_duration
            st.session_state.sentence_timeout = sentence_timeout
            st.session_state.test_mode = test_mode
            st.success("Settings applied!")
            
        if test_mode:
            st.info("Test Mode: Accuracy will be automatically estimated based on confidence scores. Use manual feedback buttons for more accurate results.")


# --- App State Management (Already initialized above) ---

# --- Main Loop ---
if run:
    cap = cv2.VideoCapture(0)
    
    while run:
        ret, frame = cap.read()
        if not ret:
            st.write("Failed to grab frame from webcam.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # --- YOLOv5 Emergency Detection ---
        # Emergency gestures are detected as complete words/phrases, not individual letters
        # This allows for immediate emergency alerts without letter-by-letter processing
        emergency_detected_this_frame = False
        if yolo_model:
            try:
                # Use our YOLOv5 integration for detection
                yolo_results = yolo_model.detect(frame_rgb, return_annotated=True)
                yolo_frame = yolo_results.get('annotated_image', frame_rgb)
                
                # Check for emergency detections
                emergency_detections = yolo_model.detect_emergency_gestures(frame_rgb)
                emergency_detected_this_frame = emergency_detections['emergency_detected']
                
                if emergency_detected_this_frame:
                    # Cooldown to prevent spamming alerts
                    if time.time() - st.session_state.last_emergency_time > 30:
                        emergency_alert_display.error("🚨 EMERGENCY DETECTED! 🚨")
                        # Get API key and phone number for SMS
                        api_key = os.getenv("FAST2SMS_API_KEY")
                        emergency_phone = phone_number if 'phone_number' in locals() else "9999999999"
                        
                        if api_key and emergency_phone:
                            # Build emergency message with detected words
                            emergency_message = ""

                            # Use emergency word from YOLO detection first
                            if emergency_detections['detections']:
                                emergency_word = emergency_detections['detections'][0]['class_name'].upper()
                                emergency_message = f"🚨 {emergency_word} EMERGENCY detected!"

                            # Add any additional context from letter gestures
                            if len(st.session_state.sentence) > 0:
                                try:
                                    formed_sentence = form_sentence_from_gestures(st.session_state.sentence)
                                    if formed_sentence and formed_sentence.strip():
                                        # If we have both YOLO and letter gestures, combine them
                                        if emergency_message:
                                            emergency_message = f"{emergency_message} Additional info: {formed_sentence.strip()}"
                                        else:
                                            emergency_message = formed_sentence.strip()
                                except Exception:
                                    pass

                            # If still no message, use raw gestures
                            if not emergency_message and len(st.session_state.sentence) > 0:
                                raw_gestures = " ".join(list(st.session_state.sentence)).strip()
                                if raw_gestures:
                                    emergency_message = f"🚨 EMERGENCY: Detected gestures - {raw_gestures}"

                            # Final fallback
                            if not emergency_message:
                                emergency_message = "🚨 EMERGENCY ALERT: A person needs immediate assistance!"

                            # Add timestamp
                            timestamp = time.strftime("%H:%M:%S")
                            full_message = f"Sign2Text-ISL Alert [{timestamp}]: {emergency_message}"

                            sms_result = send_sms(full_message, [emergency_phone], api_key=api_key, use_mock=False)
                            if sms_result:
                                st.success("Emergency SMS sent successfully!")
                            else:
                                st.error("Failed to send emergency SMS. Please check your configuration.")
                        else:
                            st.error("Please configure your API key and phone number in the SMS Configuration section.")
                        st.session_state.last_emergency_time = time.time()
                    
                    # Add emergency word to sentence as a complete word
                    if not st.session_state.emergency_detected:
                        # Get emergency class name from detection
                        emergency_word = "EMERGENCY"
                        if emergency_detections['detections']:
                            emergency_word = emergency_detections['detections'][0]['class_name'].upper()
                        
                        st.session_state.sentence.append(emergency_word)
                        st.session_state.emergency_detected = True
                        st.session_state.emergency_word = emergency_word
                        st.session_state.last_prediction_time = time.time()
            except Exception as e:
                st.warning(f"YOLOv5 detection error: {e}")
                yolo_frame = frame_rgb
        else:
            yolo_frame = frame_rgb
        
        # Reset emergency detection if no emergency detected for a while
        if not emergency_detected_this_frame and st.session_state.emergency_detected:
            if time.time() - st.session_state.last_prediction_time > 3:  # 3 second timeout for emergency
                st.session_state.emergency_detected = False
                st.session_state.emergency_word = ""

        # --- MediaPipe Hand Landmark Extraction ---
        results = mp_hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            # Draw landmarks on the frame
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    yolo_frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            
            # --- Gesture Classification (for static image model) ---
            # Skip letter-by-letter processing if emergency is detected
            if classifier_model is not None and len(label_classes) > 0 and not st.session_state.emergency_detected:
                # Extract, normalize, and predict
                landmarks = normalize_landmarks_for_inference(results)
                
                # Handle both single-hand and two-hand gestures
                num_hands_detected = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
                
                if num_hands_detected == 1:
                    # Single hand: use as-is (63 features)
                    if len(landmarks) != MODEL_FEATURES:
                        if len(landmarks) < MODEL_FEATURES:
                            landmarks = np.pad(landmarks, (0, MODEL_FEATURES - len(landmarks)), 'constant')
                        else:
                            landmarks = landmarks[:MODEL_FEATURES]
                elif num_hands_detected == 2:
                    # Two hands: convert to single-hand format for model
                    # Take the first hand (left hand) or combine both hands
                    if len(landmarks) >= NUM_FEATURES_SINGLE_HAND:
                        # Use first hand (first 63 features)
                        landmarks = landmarks[:NUM_FEATURES_SINGLE_HAND]
                    else:
                        # Pad if not enough features
                        landmarks = np.pad(landmarks, (0, MODEL_FEATURES - len(landmarks)), 'constant')
                else:
                    # No hands detected, skip prediction
                    continue
                
                # Reshape for single-frame prediction and predict immediately
                input_data = np.reshape(landmarks, (1, MODEL_FEATURES))
                prediction = classifier_model.predict(input_data)
                
                # Get the top prediction
                idx = np.argmax(prediction)
                
                # Use session state threshold if available
                threshold = st.session_state.get('prediction_threshold', PREDICTION_THRESHOLD)
                
                # Only update if confidence is high
                if prediction[0][idx] > threshold:
                    current_char = label_classes[idx]
                    confidence = float(prediction[0][idx])

                    # Update accuracy tracking
                    update_recognition_accuracy(current_char, confidence)

                    # Auto-estimate accuracy in test mode
                    if st.session_state.get('test_mode', False):
                        # Estimate correctness based on confidence
                        is_correct_estimate = confidence > 0.8  # High confidence = likely correct
                        update_recognition_accuracy(current_char, confidence, is_correct_estimate)

                    # Single letter detection with global cooldown
                    current_time = time.time()

                    # Check global cooldown - no letter detection for LETTER_COOLDOWN seconds after any letter
                    time_since_any_letter = current_time - st.session_state.last_any_letter_time

                    # Only add letter if global cooldown has passed
                    if time_since_any_letter >= LETTER_COOLDOWN:
                        # Add the detected letter
                        st.session_state.sentence.append(current_char)
                        st.session_state.last_added_letter = current_char
                        st.session_state.last_letter_time[current_char] = current_time
                        st.session_state.last_any_letter_time = current_time
                        st.session_state.last_prediction_time = current_time

        # --- Clear sentence if no activity ---
        timeout = st.session_state.get('sentence_timeout', SENTENCE_TIMEOUT)
        if time.time() - st.session_state.last_prediction_time > timeout:
            st.session_state.sentence.clear()
            st.session_state.word_suggestions = []
            st.session_state.sentence_formed = ""
            st.session_state.emergency_detected = False
            st.session_state.emergency_word = ""

        # --- Display hand detection status ---
        num_hands_detected = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        if num_hands_detected == 1:
            hand_status_display.markdown("**🖐️ Hand Detection:** Single hand detected")
        elif num_hands_detected == 2:
            hand_status_display.markdown("**✌️ Hand Detection:** Two hands detected (using first hand for prediction)")
        else:
            hand_status_display.markdown("**👋 Hand Detection:** No hands detected")

        # --- Display predicted text ---
        predicted_text = ''.join(st.session_state.sentence)
        # Make text larger and more visible
        predicted_label_display.markdown(f"<h2 style='color: #1f77b4; font-size: 24px; font-weight: bold;'>Predicted Text: {predicted_text}</h2>", unsafe_allow_html=True)

        # --- Generate word suggestions ---
        if len(st.session_state.sentence) > 0:
            # Check for emergency using the new sentence generator
            is_emergency = is_emergency_gesture(list(st.session_state.sentence))
            
            if not is_emergency:
                st.session_state.word_suggestions = get_word_suggestions(list(st.session_state.sentence), label_classes)
                if st.session_state.word_suggestions:
                    suggestions_text = " | ".join([f"`{s}`" for s in st.session_state.word_suggestions])
                    word_suggestions_display.markdown(f"**💡 Word Suggestions:** {suggestions_text}")
                else:
                    word_suggestions_display.markdown("**💡 Word Suggestions:** No suggestions available")
            else:
                emergency_priority = get_emergency_priority(list(st.session_state.sentence))
                word_suggestions_display.markdown(f"**🚨 Emergency Detected (Priority {emergency_priority})** - Immediate action required!")
        else:
            word_suggestions_display.markdown("**💡 Word Suggestions:** No gestures detected")

        # --- Form sentence from gestures ---
        if len(st.session_state.sentence) > 0:
            # Use the new sentence generator
            st.session_state.sentence_formed = form_sentence_from_gestures(st.session_state.sentence)

            # Check if it's an emergency sentence
            is_emergency = is_emergency_gesture(list(st.session_state.sentence))
            if is_emergency:
                emergency_priority = get_emergency_priority(list(st.session_state.sentence))
                sentence_formed_display.markdown(f"<h3 style='color: #ff4444; font-size: 18px; font-weight: bold;'>📝 Sentence: 🚨 {st.session_state.sentence_formed} 🚨 (Priority {emergency_priority})</h3>", unsafe_allow_html=True)
            else:
                # Make sentence formation more prominent
                sentence_formed_display.markdown(f"<h3 style='color: #2e8b57; font-size: 18px; font-weight: bold;'>📝 Sentence: {st.session_state.sentence_formed}</h3>", unsafe_allow_html=True)
        else:
            sentence_formed_display.markdown("<h4 style='color: #666666;'>📝 Sentence: Waiting for gestures...</h4>", unsafe_allow_html=True)

        # --- T5 Sentence Generation (Optional, can be removed if not needed) ---
        if len(st.session_state.sentence) > 1 and t5_model:
            # Check for emergency using the new sentence generator
            is_emergency = is_emergency_gesture(list(st.session_state.sentence))
            
            if not is_emergency:
                input_text = "labels: " + " ".join(st.session_state.sentence)
                
                input_ids = t5_tokenizer.encode(input_text, return_tensors="pt")
                output_ids = t5_model.generate(input_ids, max_length=64, num_beams=4, early_stopping=True)
                generated_sentence = t5_tokenizer.decode(output_ids[0], skip_special_tokens=True)
                
                predicted_sentence_display.markdown(f"**T5 Generated Sentence:**\n> {generated_sentence}")
            else:
                emergency_priority = get_emergency_priority(list(st.session_state.sentence))
                predicted_sentence_display.markdown(f"**T5 Generated Sentence:** 🚨 Emergency detected (Priority {emergency_priority}) - immediate action required!")

        # Display the frame
        FRAME_WINDOW.image(yolo_frame)
    
    cap.release()
else:
    st.write('Webcam not running. Check the "Run Webcam" checkbox to start recognition.')
