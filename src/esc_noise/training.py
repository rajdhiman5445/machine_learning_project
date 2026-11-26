"""Training loop with best-validation-loss checkpointing (Sections 5 and 9)."""

import torch


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            running_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total


def fit(model, train_loader, val_loader, optimizer, criterion, device, epochs, checkpoint_path):
    """Train for `epochs`; save the state dict with the lowest validation loss."""
    best_val_loss = float("inf")
    best_epoch = -1
    history = []
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})

        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch + 1
            torch.save(model.state_dict(), checkpoint_path)

        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} Train Acc: {train_acc*100:.2f}% "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc*100:.2f}%")

    print(f"Best validation loss {best_val_loss:.4f} at epoch {best_epoch}")
    return history, best_val_loss, best_epoch
