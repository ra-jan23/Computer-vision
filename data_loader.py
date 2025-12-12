
import torch
import torchvision
import torchvision.transforms as transforms
import os

def load_data(data_dir='./data', batch_size=32):
    print(f"Downloading/Loading CIFAR-10 data to {data_dir}...")
    
    # Define transforms
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    # Download and load training set
    try:
        trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True,
                                                download=True, transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                                  shuffle=True, num_workers=2)
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None, None, None

    # Download and load test set
    try:
        testset = torchvision.datasets.CIFAR10(root=data_dir, train=False,
                                               download=True, transform=transform)
        testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                                 shuffle=False, num_workers=2)
    except Exception as e:
        print(f"Error loading test data: {e}")
        return None, None, None

    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    
    print("Data loaded successfully.")
    print(f"Training samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")
    print(f"Classes: {classes}")

    return trainloader, testloader, classes

if __name__ == "__main__":
    train, test, classes = load_data()
    if train is None:
        exit(1)
    
    # Check shape of one batch
    dataiter = iter(train)
    images, labels = next(dataiter)
    print(f"Batch image shape: {images.shape}")
    print(f"Batch label shape: {labels.shape}")
