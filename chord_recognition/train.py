import torch
import torch.nn as nn
import torch.nn.functional as F

# Loss for classification
criterion = nn.CrossEntropyLoss()

def train(epoch, model, optimizer, data_loader, device):
    model.train()
    train_loss = 0
    total_correct = 0
    total = 0

    for batch_id, (inputs, targets) in enumerate(data_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        # Reshape for CE loss
        B, T, C = outputs.shape
        loss = criterion(outputs.view(B * T, C), targets.view(B * T))

        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        predicted = outputs.argmax(dim=-1)
        total_correct += (predicted == targets).sum().item()
        total += targets.numel()

    accuracy = 100. * (total_correct / total)
    average_loss = train_loss / len(data_loader)
    print(f'Train - Epoch: {epoch} Average loss: {average_loss:.4f} Accuracy: {accuracy:.4f}')
    torch.save(model.state_dict(), 'chord_estimator_weights.pth')


def test(epoch, model, data_loader, device):
    model.eval()
    test_loss = 0
    total = 0
    total_correct = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            B, T, C = outputs.shape
            loss = criterion(outputs.view(B * T, C), targets.view(B * T))
            test_loss += loss.item()

            predicted = outputs.argmax(dim=-1)
            total_correct += (predicted == targets).sum().item()
            total += targets.numel()

    average_loss = test_loss / len(data_loader)
    accuracy = 100. * (total_correct / total)
    print(f'Test - Epoch: {epoch} Average loss: {average_loss:.4f} Accuracy: {accuracy:.4f}')


def train_and_evaluate(model, optimizer, train_loader, test_loader, device, epochs=20):
    for epoch in range(1, epochs + 1):
        train(epoch, model, optimizer, train_loader, device)
        test(epoch, model, test_loader, device)