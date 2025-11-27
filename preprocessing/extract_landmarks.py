import cv2
import mediapipe as mp
import numpy as np
import os
import argparse

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    """
    Normalize landmarks by translating them to the wrist (landmark 0) as the origin
    and scaling them based on the maximum distance from the origin.
    """
    # Convert to numpy array
    landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
    
    # 1. Translation: Move origin to the wrist (landmark 0)
    origin = landmarks_np[0].copy()
    landmarks_translated = landmarks_np - origin
    
    # 2. Scaling: Scale based on the max absolute value
    # This makes the landmark coordinates scale-invariant
    max_val = np.max(np.abs(landmarks_translated))
    if max_val == 0:
        return landmarks_translated.flatten() # Avoid division by zero
        
    landmarks_normalized = landmarks_translated / max_val
    
    return landmarks_normalized.flatten()

def process_video(video_path, output_dir, label):
    """
    Process a video file to extract, normalize, and save landmarks.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    landmarks_sequence = []
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert the BGR image to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            # Process the image and find hands
            results = hands.process(image)
            
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Normalize and collect landmarks
                    normalized_landmarks = normalize_landmarks(hand_landmarks)
                    landmarks_sequence.append(normalized_landmarks)

            cv2.imshow('MediaPipe Hands', image)
            if cv2.waitKey(5) & 0xFF == 27: # Press ESC to exit
                break
    
    cap.release()
    cv2.destroyAllWindows()

    # Save the sequence
    if landmarks_sequence:
        sequence_array = np.array(landmarks_sequence)
        output_path = os.path.join(output_dir, f"{label}_{os.path.basename(video_path).split('.')[0]}.npz")
        np.savez_compressed(output_path, data=sequence_array, label=label)
        print(f"Saved landmarks for {video_path} to {output_path}")

def capture_from_webcam(output_dir, label, num_frames=100):
    """
    Capture a sequence of frames from the webcam.
    """
    cap = cv2.VideoCapture(0)
    landmarks_sequence = []
    
    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:
        
        while len(landmarks_sequence) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    normalized_landmarks = normalize_landmarks(hand_landmarks)
                    landmarks_sequence.append(normalized_landmarks)
            
            # Display info
            cv2.putText(image, f'Collecting frames for {label.upper()}', (15, 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(image, f'Frame count: {len(landmarks_sequence)}/{num_frames}', (15, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

            cv2.imshow('Webcam Landmark Capture', image)

            if cv2.waitKey(5) & 0xFF == 27:
                break
    
    cap.release()
    cv2.destroyAllWindows()

    if landmarks_sequence:
        sequence_array = np.array(landmarks_sequence)
        # Use a timestamp or counter to avoid overwriting files
        file_id = len(os.listdir(output_dir))
        output_path = os.path.join(output_dir, f"{label}_{file_id}.npz")
        np.savez_compressed(output_path, data=sequence_array, label=label)
        print(f"Saved webcam capture to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract hand landmarks from video or webcam.")
    parser.add_argument('--mode', type=str, required=True, choices=['video', 'webcam'], help="Input mode: 'video' or 'webcam'.")
    parser.add_argument('--source', type=str, help="Path to the video file or directory of videos (for 'video' mode).")
    parser.add_argument('--label', type=str, required=True, help="Label for the gesture being recorded.")
    parser.add_argument('--output_dir', type=str, default='../data/landmarks', help="Directory to save the .npz files.")
    
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    if args.mode == 'video':
        if not args.source:
            print("Error: --source must be provided for 'video' mode.")
        elif os.path.isdir(args.source):
            for video_file in os.listdir(args.source):
                video_path = os.path.join(args.source, video_file)
                process_video(video_path, args.output_dir, args.label)
        else:
            process_video(args.source, args.output_dir, args.label)
    
    elif args.mode == 'webcam':
        capture_from_webcam(args.output_dir, args.label, num_frames=100)