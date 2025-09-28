import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import copy
import matplotlib.pyplot as plt
import os
from defense import flshield_defense, trimmed_mean, average_weights, fltrust_aggregation, krum_aggregation

# -------------------------
# Simple CNN for FashionMNIST
# -------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# -------------------------
# Dataset loader
# -------------------------
def load_dataset(root_dir, num_clients=5):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.FashionMNIST(root=root_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root=root_dir, train=False, download=True, transform=transform)

    client_datasets = []
    data_per_client = len(train_dataset) // num_clients
    for i in range(num_clients):
        start = i * data_per_client
        end = start + data_per_client
        indices = list(range(start, end))
        client_datasets.append(Subset(train_dataset, indices))

    return client_datasets, test_dataset

# -------------------------
# Local training
# -------------------------
def train_local(model, dataloader, optimizer, device):
    model.train()
    for data, target in dataloader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

# -------------------------
# Evaluation
# -------------------------
def evaluate_model(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    return correct / total

# -------------------------
# Federated learning routine
# -------------------------
def run_federated(args, device, aggregation=None):
    client_datasets, test_dataset = load_dataset(args.root, num_clients=args.num_clients)
    global_model = SimpleCNN().to(device)
    root_model = copy.deepcopy(global_model)

    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    accuracy_list = []

    for rnd in range(args.num_rounds):
        local_weights = []

        # Local training
        for client_data in client_datasets:
            model = copy.deepcopy(global_model).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            train_local(model, DataLoader(client_data, batch_size=64, shuffle=True), optimizer, device)
            local_weights.append(copy.deepcopy(model.state_dict()))

        # Aggregation
        agg_type = aggregation if aggregation else args.aggregation
        if agg_type == 'average':
            aggregated = average_weights(local_weights)
        elif agg_type == 'trimmed':
            aggregated = trimmed_mean(local_weights)
        elif agg_type == 'flshield':
            aggregated = flshield_defense(local_weights, global_model, test_dataset)
        elif agg_type == 'fltrust':
            aggregated = fltrust_aggregation(local_weights, root_model.state_dict())
        elif agg_type == 'krum':
            aggregated = krum_aggregation(local_weights)
        else:
            aggregated = average_weights(local_weights)

        global_model.load_state_dict(aggregated)
        acc = evaluate_model(global_model, test_loader, device)
        accuracy_list.append(acc)
        print(f"[{agg_type}] Round {rnd+1}/{args.num_rounds} - Test Accuracy: {acc*100:.2f}%")

    return accuracy_list

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='fashionmnist')
    parser.add_argument('--num_clients', type=int, default=5)
    parser.add_argument('--num_rounds', type=int, default=5)
    parser.add_argument('--aggregation', type=str, default='fltrust')
    parser.add_argument('--root', type=str, default='./data')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--compare', action='store_true', help="Compare multiple aggregations")
    parser.add_argument('--save_plots', action='store_true', help="Save plots as PNG files")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[INFO] Using device: {device}")

    defenses = ['flshield', 'fltrust', 'trimmed', 'krum']

    if args.compare:
        # Create folder for plots if needed
        plot_dir = os.path.join(os.getcwd(), "plots")
        if args.save_plots and not os.path.exists(plot_dir):
            os.makedirs(plot_dir)

        results = {}
        for agg in defenses:
            print(f"\n=== Running aggregation: {agg} ===")
            acc_list = run_federated(args, device, aggregation=agg)
            results[agg] = acc_list

            # Individual plot
            plt.figure()
            plt.plot(range(1, args.num_rounds+1), [a*100 for a in acc_list], marker='o')
            plt.xlabel('Round')
            plt.ylabel('Test Accuracy (%)')
            plt.title(f'{agg} Accuracy per Round')
            plt.grid(True)
            if args.save_plots:
                plt.savefig(os.path.join(plot_dir, f'{agg}_accuracy.png'))
            plt.show()

        # Combined plot
        plt.figure()
        for agg, acc_list in results.items():
            plt.plot(range(1, args.num_rounds+1), [a*100 for a in acc_list], marker='o', label=agg)
        plt.xlabel('Round')
        plt.ylabel('Test Accuracy (%)')
        plt.title('Federated Learning Defenses Comparison')
        plt.legend()
        plt.grid(True)
        if args.save_plots:
            plt.savefig(os.path.join(plot_dir, f'combined_defenses_comparison.png'))
        plt.show()

    else:
        run_federated(args, device)

if __name__ == "__main__":
    main()
