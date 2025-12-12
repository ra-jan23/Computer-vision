
import torch
import torch.nn as nn
from model import SimpleCNN
from data_loader import load_data
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def evaluate_model():
    # Hyperparameters
    BATCH_SIZE = 32

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on device: {device}")

    # Load Data
    _, testloader, classes = load_data(batch_size=BATCH_SIZE)
    if testloader is None:
        return

    # Load Model
    model = SimpleCNN().to(device)
    try:
        model.load_state_dict(torch.load('simple_cnn.pth'))
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("Error: 'simple_cnn.pth' not found. Train the model first using train.py")
        return

    model.eval()
    
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    
    report = classification_report(all_labels, all_preds, target_names=classes)
    print("\nClassification Report (Precision, Recall, F1-Score):")
    print(report)

    # Save Classification Report
    with open('classification_report.txt', 'w') as f:
        f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report)
    print("Classification report saved to classification_report.txt")

    # Generate Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

if __name__ == "__main__":
    evaluate_model()
