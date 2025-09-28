import argparse
import copy
import torch
import numpy as np

# Import functions from correct modules
from utils import average_weights, exp_details, get_dataset
from model import get_model
from attacks import min_max_attack
from defense import flshield_defense, trimmed_mean
from FLShield import FLShield

# ================================================================
# Training loop for federated learning with FLShield defense
# ================================================================
def main():
    parser = argparse.ArgumentParser()

    # Dataset + general params
    parser.add_argument('--dataset', type=str, default='EMNIST', help='Dataset name: EMNIST, CIFAR10, MNIST')
    parser.add_argument('--num_users', type=int, default=10, help='Number of clients')
    parser.add_argument('--frac', type=float, default=1.0, help='Fraction of clients selected per round')
    parser.add_argument('--epochs', type=int, default=5, help='Local training epochs')
    parser.add_argument('--rounds', type=int, default=50, help='Total communication rounds')

    # Attack + defense
    parser.add_argument('--attack', type=str, default='minmax', help='Attack method: none | minmax')
    parser.add_argument('--defense', type=str, default='flshield', help='Defense method: none | trimmed_mean | flshield')

    # Optimizer + training stability
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum for SGD/Adam')

    # Other
    parser.add_argument('--root', type=str, default='./data', help='Dataset root path')
    parser.add_argument('--device', type=str, default='cpu', help='Device: cpu or cuda')
    parser.add_argument('--save_plots', action='store_true', help='Save training plots')

    args = parser.parse_args()
    exp_details(args)

    # ================================================================
    # Load dataset and model
    # ================================================================
    train_dataset, test_dataset, user_groups = get_dataset(args)

    global_model = get_model(args.dataset)
    global_weights = global_model.state_dict()

    # ================================================================
    # Federated learning rounds
    # ================================================================
    for round_num in range(args.rounds):
        local_weights, local_losses = [], []

        m = max(int(args.frac * args.num_users), 1)
        selected_users = np.random.choice(range(args.num_users), m, replace=False)

        for user in selected_users:
            local_model = copy.deepcopy(global_model)

            # Local training
            optimizer = torch.optim.Adam(local_model.parameters(), lr=args.lr)
            local_model.train()
            # <insert your local training loop here>

            w = local_model.state_dict()
            local_weights.append(copy.deepcopy(w))

        # ============================================================
        # Apply attack if enabled
        # ============================================================
        if args.attack == 'minmax':
            local_weights = min_max_attack(local_weights)

        # ============================================================
        # Aggregate with defense
        # ============================================================
        if args.defense == 'trimmed_mean':
            global_weights = trimmed_mean(local_weights)
        elif args.defense == 'flshield':
            global_weights = flshield_defense(local_weights, global_model, test_dataset)
        else:
            global_weights = average_weights(local_weights)

        global_model.load_state_dict(global_weights)

        # ============================================================
        # Evaluate after each round
        # ============================================================
        acc, loss = evaluate(global_model, test_dataset)
        print(f'Round {round_num+1:3d}/{args.rounds} | Avg Loss: {loss:.4f} | Test Accuracy: {acc:.2f}%')


# ================================================================
# Simple evaluation
# ================================================================
def evaluate(model, test_dataset):
    model.eval()
    correct, total, loss = 0, 0, 0
    criterion = torch.nn.CrossEntropyLoss()

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            batch_loss = criterion(outputs, labels)
            loss += batch_loss.item()

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    return acc, loss / len(test_loader)


if __name__ == '__main__':
    main()
