from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stack = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False), 
            nn.BatchNorm2d(16), nn.ReLU(True), 
            nn.Flatten(), 
            nn.Linear(16 * 28 * 28, 10))
        
    def forward(self, x):
        logits = self.stack(x)
        return logits