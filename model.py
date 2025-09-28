import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torchvision.models as models
from resnetcifar import ResNet18_cifar10, ResNet50_cifar10


# ---------------------------
# MLP for EMNIST / MNIST / FMNIST
# ---------------------------
class MLP_header(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout_p=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_p = dropout_p
        self.dims = [self.input_dim] + hidden_dims
        self.layers = nn.ModuleList([
            nn.Linear(self.dims[i], self.dims[i+1]) for i in range(len(self.dims)-1)
        ])
        self._init_weights()

    def _init_weights(self):
        for layer in self.layers:
            layer.weight.data.normal_(0.0, 0.1)
            layer.bias.data.fill_(0.1)

    def forward(self, x):
        x = x.view(-1, self.input_dim)
        for layer in self.layers:
            x = F.relu(layer(x))
        return x


class FcNet(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_p=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_p = dropout_p
        self.dims = [input_dim] + hidden_dims + [output_dim]
        self.layers = nn.ModuleList([
            nn.Linear(self.dims[i], self.dims[i+1]) for i in range(len(self.dims)-1)
        ])
        self._init_weights()

    def _init_weights(self):
        for layer in self.layers:
            layer.weight.data.normal_(0.0, 0.1)
            layer.bias.data.fill_(0.1)

    def forward(self, x):
        x = x.view(-1, self.input_dim)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers)-1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout_p, training=self.training)
        return x


# ---------------------------
# CNNs for MNIST / EMNIST / FMNIST
# ---------------------------
class SimpleCNNMNIST(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], output_dim)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16*4*4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class LeNet(nn.Module):
    def __init__(self, output_dim=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, 5)
        self.conv2 = nn.Conv2d(20, 50, 5)
        self.fc1 = nn.Linear(4*4*50, 500)
        self.fc2 = nn.Linear(500, output_dim)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, 4*4*50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ---------------------------
# Moderate CNN for CIFAR / generic
# ---------------------------
class ModerateCNN(nn.Module):
    def __init__(self, output_dim=10):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(p=0.05),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layer = nn.Sequential(
            nn.Dropout(p=0.1), nn.Linear(4096, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(p=0.1),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x


# ---------------------------
# get_model() helper
# ---------------------------
def get_model(dataset_name, model_name='mlp', net_configs=None, n_classes=10):
    dataset_name = dataset_name.lower()
    if dataset_name in ['emnist', 'mnist', 'fmnist']:
        if model_name == 'mlp':
            return FcNet(input_dim=28*28, hidden_dims=[256, 128], output_dim=n_classes)
        elif model_name == 'simple-cnn':
            return SimpleCNNMNIST(input_dim=16*4*4, hidden_dims=[120, 84], output_dim=n_classes)
        elif model_name == 'lenet':
            return LeNet(output_dim=n_classes)
    elif dataset_name in ['cifar10', 'cifar100']:
        if model_name == 'moderate-cnn':
            return ModerateCNN(output_dim=n_classes)
        elif model_name == 'resnet18':
            return ResNet18_cifar10()
        elif model_name == 'resnet50':
            return ResNet50_cifar10()
    else:
        raise ValueError(f"Unsupported dataset/model combination: {dataset_name}/{model_name}")
