from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
        self.stack = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1, bias=False), 
            nn.BatchNorm2d(32), 
            nn.ReLU(True), 
            nn.MaxPool2d(2), 
            nn.Conv2d(32, 64, 3, 1, 1, bias=False), 
            nn.BatchNorm2d(64), 
            nn.ReLU(True), 
            nn.MaxPool2d(2))
        
        self.classifier = nn.Sequential(
            nn.Flatten(), 
            nn.Dropout(0.25), 
            nn.Linear(64 * 7 * 7, 128), 
            nn.ReLU(True), 
            nn.Linear(128, 10))
        
    def forward(self, x):
        x = self.stack(x)
        return self.classifier(x)