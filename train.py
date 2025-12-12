
import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleCNN
from data_loader import load_data
import time

def train_model():
    # Hyperparameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 10 

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    # Load Data
    trainloader, testloader, classes = load_data(batch_size=BATCH_SIZE)
    if trainloader is None:
        return

    # Initialize Model
    model = SimpleCNN().to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    print(f"Starting training for {EPOCHS} epochs...")
    start_time = time.time()

    loss_history = []
    total_step = len(trainloader)
    for epoch in range(EPOCHS):
        running_loss = 0.0
        model.train()
        for i, (images, labels) in enumerate(trainloader):
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            if (i+1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{total_step}], Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / total_step
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch+1} average loss: {epoch_loss:.4f}")

    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")

    # Save the model
    torch.save(model.state_dict(), 'simple_cnn.pth')
    print("Model saved to simple_cnn.pth")
    
    # Save training history
    import json
    history = {'loss_history': loss_history}
    with open('training_history.json', 'w') as f:
        json.dump(history, f)
    print("Training history saved to training_history.json")

if __name__ == "__main__":
    train_model()
