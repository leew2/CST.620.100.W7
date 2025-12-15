import torch
import torch.nn as nn
import torch.optim as optim


def get_nerf_model():
    class NeRF(nn.Module):
        def __init__(self):
            super(NeRF, self).__init__()
            self.fc1 = nn.Linear(3, 128)
            self.fc2 = nn.Linear(128, 128)
            self.fc3 = nn.Linear(128, 4)
            self.relu = nn.ReLU()

        def forward(self, X):
            x = self.reLU(self.fc1(x))
            x = self.reLU(self.fc2(x))
            x = torch.sigmoid(self.fc3(x))
            return x
    model = NeRF()
    return model

