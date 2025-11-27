import cv2
import mediapipe as mp
import numpy as np
import os
import string
import time

# --- Configuration ---
OUTPUT_DIR = '../data/landmarks'
NUM_FRAMES_PER_SIGN = 75  # Number of frames to record for each sign
COUNTDOWN_SECONDS = 5     # Seconds to wait before recording each sign

# --- MediaPipe Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    """
    Normalize landmarks by translating them to the wrist (landmark 0) as the origin
    and scaling them based on the maximum distance from the origin.
    """
    landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
    origin = landmarks_np[0].copy()
    landmarks_translated = landmarks_np - origin
    max_val = np.max(np.abs(landmarks_translated))
    if max_val == 0:
        return landmarks_translated.flatten()
    landmarks_normalized = landmarks_translated / max_val
    return landmarks_normalized.flatten()

def run_bulk_capture():
    """
    Loops through A-Z, prompting the user to make the sign for each letter
    and recording the hand landmarks.
    """
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    cap = cv2.VideoCapture(0)
    alphabet = string.ascii_uppercase

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

        for label in alphabet:
            # --- Countdown Phase ---
            print(f"\nGet ready for sign: {label}")
            for i in range(COUNTDOWN_SECONDS, 0, -1):
                ret, frame = cap.read()
                if not ret: continue
                
                # Display countdown
                cv2.putText(frame, f'GET READY FOR SIGN: {label}', (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, str(i), (280, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4, cv2.LINE_AA)
                cv2.imshow('Bulk Capture', frame)
                cv2.waitKey(1000)

            # --- Recording Phase ---
            print(f"Recording sign: {label}...")
            landmarks_sequence = []
            for frame_num in range(NUM_FRAMES_PER_SIGN):
                ret, frame = cap.read()
                if not ret: break

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = hands.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                frame_landmarks = np.zeros(2 * 21 * 3, dtype=np.float32)
                if results.multi_hand_landmarks:
                    for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                        normalized_landmarks = normalize_landmarks(hand_landmarks)
                        handedness = results.multi_handedness[hand_idx].classification[0].label
                        if handedness == 'Left':
                            frame_landmarks[:21 * 3] = normalized_landmarks
                        elif handedness == 'Right':
                            frame_landmarks[21 * 3:] = normalized_landmarks
                
                landmarks_sequence.append(frame_landmarks)

                # Display recording info
                cv2.putText(image, f'RECORDING: {label}', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(image, f'Frame: {frame_num + 1}/{NUM_FRAMES_PER_SIGN}', (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('Bulk Capture', image)

                if cv2.waitKey(5) & 0xFF == 27: # Allow ESC to stop the whole process
                    cap.release()
                    cv2.destroyAllWindows()
                    print("Process stopped by user.")
                    return

            # --- Save Data ---
            if landmarks_sequence:
                sequence_array = np.array(landmarks_sequence)
                file_id = f"{label}_webcam_{int(time.time())}"
                output_path = os.path.join(OUTPUT_DIR, f"{file_id}.npz")
                np.savez_compressed(output_path, data=sequence_array, label=label)
                print(f"Saved capture for '{label}' to {output_path}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_bulk_capture()
    print("\nBulk capture complete for all letters A-Z.")
