import torch
import matplotlib.pyplot as plt
from data import corrupt_mist_v1
from model import ImageClassifier

def train():
    # Hyperparameters
    input_size = 28 * 28
    num_classes = 10
    learning_rate = 0.001
    num_epochs = 10
    batch_size = 64

    # Load data
    train_data, train_labels, _ , _ = corrupt_mist_v1(batch_size    )
    # Initialize model, loss function, and optimizer
    model = ImageClassifier(input_size=input_size, num_classes=num_classes)
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    epoch_losses = []
    epoch_accuracies = []
    print("Starting training...")
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0   
        for i in range(0, len(train_data), batch_size):
            inputs = train_data[i:i+batch_size]
            labels = train_labels[i:i+batch_size]

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        epoch_loss = running_loss / (len(train_data) / batch_size)
        epoch_accuracy = 100 * correct / total
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_accuracy)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%")
    model_path = "Linear_ImgClassifier.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    return epoch_losses, epoch_accuracies

def test_set_performance():
    # Load data
    _, _, test_data, test_labels = corrupt_mist_v1(batch_size=64)

    # Initialize model
    input_size = 28 * 28
    num_classes = 10
    model = ImageClassifier(input_size=input_size, num_classes=num_classes)
    model.load_state_dict(torch.load("Linear_ImgClassifier.pth"))
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(test_data), 64):
            inputs = test_data[i:i+64]
            labels = test_labels[i:i+64]
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"Test Set Accuracy: {accuracy:.2f}%")
    return accuracy

def plots_and_save(losses, accuracies, accuracy):
    num_epochs = len(losses)
    epochs = range(1, num_epochs + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss over Epochs')
    plt.legend() 
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracies, label='Training Accuracy', color='orange')
    plt.savefig('training_plots.png')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title('Training Accuracy over Epochs')
    plt.legend()
    plt.suptitle(f'Test Set Accuracy: {accuracy:.2f}%')
    plt.tight_layout()
    plt.savefig('training_plots.png')

if __name__ == "__main__":
    losses, accuracies = train()
    test_accuracy = test_set_performance()
    plots_and_save(losses, accuracies, test_accuracy)
