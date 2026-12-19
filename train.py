import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from model import NeuralNetwork
  
device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu'

def train(dataloader, mdl, lss, optmzr):
    size = len(dataloader.dataset)
    mdl.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        
        pred = mdl(X)
        loss = lss(pred, y)
        
        loss.backward()
        optmzr.step()
        optmzr.zero_grad()
        
        if batch % 100 == 0:
            current = (batch + 1) * len(X)
            print(f'Loss: {loss:.7f}  [{current:>5d}/{size}]')
            
def test(dataloader, mdl, lss):
    size = len(dataloader.dataset)
    mdl.eval()
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            pred = mdl(X)
            test_loss += lss(pred, y).item()
            correct += (pred.argmax(1) == y).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f'Test Error:\n Accuracy: {100 * correct:.2f}%, Avg loss: {test_loss:.7f}\n')

if __name__ == '__main__':
    train_data = datasets.MNIST('data', True, ToTensor(), download=True)
    test_data = datasets.MNIST('data', False, ToTensor(), download=True)

    train_dataloader = DataLoader(train_data, 64, True, pin_memory=True, num_workers=4)
    test_dataloader = DataLoader(test_data, 64, pin_memory=True, num_workers=4)

    model = NeuralNetwork().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    for epoch in range(5):
        print(f'Epoch {epoch + 1}\n{'-' * 15}')
        train(train_dataloader, model, loss_fn, optimizer)
        test(test_dataloader, model, loss_fn)
    # torch.save(model.state_dict(), 'model_weights.pth')