# YOLOv5 for Emergency Gesture Detection

This directory contains the implementation and instructions for using the YOLOv5 model in the Indian Sign Language Detection Project. YOLOv5 is a state-of-the-art object detection model that can be utilized to detect emergency gestures in real-time.

## Overview

The YOLOv5 model is integrated into the project to enhance the detection of specific emergency gestures. When an emergency gesture is detected, the system triggers an SMS alert to notify the relevant parties.

## Setup Instructions

1. **Clone the Repository**: Ensure you have cloned the main project repository.
   ```bash
   git clone <repo-url>
   cd Sign2Text-ISL
   ```

2. **Install Requirements**: Make sure to install all necessary dependencies listed in `requirements.txt`.
   ```bash
   pip install -r requirements.txt
   ```

3. **Download YOLOv5 Weights**: You can download the pre-trained YOLOv5 weights from the official YOLOv5 repository or train your own model on the specific emergency gestures dataset.

4. **Run YOLOv5 Inference**: The YOLOv5 model can be run in conjunction with the Streamlit app to detect emergency gestures. Ensure that the model is correctly integrated into the `web_app/streamlit_app.py` file.

## Usage

- The YOLOv5 model will process video frames from the webcam in real-time.
- When an emergency gesture is detected, the system will call the `send_sms()` function to alert the designated contacts.

## Additional Resources

- For more information on YOLOv5, visit the [YOLOv5 GitHub repository](https://github.com/ultralytics/yolov5).
- Refer to the documentation for details on training your own YOLOv5 model and customizing it for specific gesture detection tasks.

## Notes

- Ensure that the YOLOv5 model is compatible with the input dimensions and format used in this project.
- Test the integration thoroughly to confirm that emergency gestures are detected accurately and that SMS alerts are sent as expected.