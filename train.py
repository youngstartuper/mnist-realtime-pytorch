import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from model import NeuralNetwork

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu'
torch.set_default_device(device)

train_data = datasets.MNIST('data', True, ToTensor(), download=True)
test_data = datasets.MNIST('data', False, ToTensor(), download=True)

train_dataloader = DataLoader(train_data, 64, True, pin_memory=True)
test_dataloader = DataLoader(test_data, 64, pin_memory=True)

model = NeuralNetwork().to(device)

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)