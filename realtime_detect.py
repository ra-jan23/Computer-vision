
import cv2
import torch
import torchvision.transforms as transforms
from model import SimpleCNN
import numpy as np
from PIL import Image
import os
import time
import datetime

def real_time_classification():
    # Setup directories
    if not os.path.exists('snapshots'):
        os.makedirs('snapshots')
    
    # Log file
    log_file = open('detection_log.txt', 'w')
    log_file.write("Timestamp,Predicted_Class,Confidence\n")

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running inference on: {device}")

    # Load Model
    model = SimpleCNN().to(device)
    try:
        model.load_state_dict(torch.load('simple_cnn.pth'))
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("Error: 'simple_cnn.pth' not found. Please train the model first.")
        return

    model.eval()

    # Preprocessing transforms
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam... Press 'q' to quit.")
    
    last_snapshot_time = time.time()
    snapshot_interval = 5.0 # seconds

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Frame processing
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            input_tensor = transform(pil_image).unsqueeze(0).to(device)

            # Inference
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                prob, predicted = torch.max(probabilities, 1)
                
                confidence = prob.item()
                predicted_class = classes[predicted.item()]

            # Logging
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line = f"{timestamp},{predicted_class},{confidence:.4f}\n"
            log_file.write(log_line)
            log_file.flush() # Ensure it's written immediately

            # Visualization on frame
            text = f"{predicted_class}: {confidence*100:.2f}%"
            color = (0, 255, 0) if confidence > 0.6 else (0, 0, 255)
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, "Logging to detection_log.txt", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

            cv2.imshow('Real-time Object Classification', frame)
            
            # Save snapshot periodically
            current_time = time.time()
            if current_time - last_snapshot_time > snapshot_interval:
                snapshot_name = f"snapshots/detect_{int(current_time)}_{predicted_class}.jpg"
                cv2.imwrite(snapshot_name, frame)
                print(f"Snapshot saved: {snapshot_name}")
                last_snapshot_time = current_time

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        log_file.close()

if __name__ == "__main__":
    real_time_classification()
