import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

# -------------------------
# Helpers to flatten and rebuild state_dict
# -------------------------
def flatten_weights(state_dict):
    """Flatten all tensors in a state_dict to a 1D numpy array."""
    return np.concatenate([p.cpu().numpy().flatten() for p in state_dict.values()])

def rebuild_state_dict(flat_array, template_state_dict):
    """Rebuild a state_dict from a flat numpy array, based on template_state_dict shapes."""
    rebuilt = {}
    idx = 0
    for k, v in template_state_dict.items():
        numel = v.numel()
        rebuilt[k] = torch.tensor(flat_array[idx:idx+numel]).view_as(v)
        idx += numel
    return rebuilt

# -------------------------
# Average weights helper
# -------------------------
def average_weights(local_weights):
    """Compute element-wise average of a list of state_dicts."""
    avg_w = {}
    for k in local_weights[0].keys():
        avg_w[k] = torch.mean(torch.stack([w[k].float() for w in local_weights]), dim=0)
    return avg_w

# -------------------------
# Trimmed Mean defense
# -------------------------
def trimmed_mean(local_weights, beta=0.1):
    try:
        stacked = np.stack([flatten_weights(w) for w in local_weights])
        lower = int(beta * len(local_weights))
        upper = len(local_weights) - lower
        if upper <= lower:
            lower, upper = 0, len(local_weights)
        trimmed = np.sort(stacked, axis=0)[lower:upper]
        avg = np.mean(trimmed, axis=0)
        return rebuild_state_dict(avg, local_weights[0])
    except Exception as e:
        print(f"[Trimmed Mean] Failed: {e}, falling back to simple average")
        return average_weights(local_weights)

# -------------------------
# Evaluation helper
# -------------------------
def evaluate(model, dataloader, device):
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
# FLShield defense 
# -------------------------
def flshield_defense(local_weights, global_model, val_dataset, num_clusters=3, bijective=False, device='cpu'):
    """
    FLShield-style defense with NaN handling:
    - Flatten client updates
    - Replace NaNs/Infs with 0
    - Cluster updates (KMeans)
    - Aggregate best cluster by validation accuracy
    """
    try:
        # Flatten weights
        updates = np.array([flatten_weights(w) for w in local_weights], dtype=np.float32)

        # Replace NaNs/Infs
        updates = np.nan_to_num(updates)

        # Optional standardization
        if bijective:
            mean = updates.mean(axis=0)
            std = updates.std(axis=0) + 1e-8
            updates = (updates - mean) / std

        print(f"[FLShield] Starting KMeans clustering with {num_clusters} clusters...")
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10).fit(updates)
        labels = kmeans.labels_
        print("[FLShield] KMeans completed.")

        # Evaluate clusters
        cluster_scores = []
        for c in range(num_clusters):
            members = [local_weights[i] for i in range(len(local_weights)) if labels[i] == c]
            if len(members) == 0:
                cluster_scores.append(-1)
                continue
            agg_w = average_weights(members)
            global_model.load_state_dict(agg_w)
            acc = evaluate(global_model, torch.utils.data.DataLoader(val_dataset, batch_size=256), device)
            cluster_scores.append(acc)

        best_cluster = int(np.argmax(cluster_scores))
        chosen = [local_weights[i] for i in range(len(local_weights)) if labels[i] == best_cluster]

        # Return aggregated weights of best cluster
        return average_weights(chosen)

    except Exception as e:
        print(f"[FLShield] Clustering failed: {e}, falling back to trimmed mean")
        return trimmed_mean(local_weights, beta=0.1)


# -------------------------
# FLTrust aggregation 
# -------------------------
def fltrust_aggregation(local_weights, root_weights, eps=1e-8):
    """
    Implements FLTrust aggregation with NaN-safe cosine similarity:
    - Uses a trusted root model as reference.
    - Scales each local update by its cosine similarity with the root update.
    """
    def cosine_similarity_safe(vec1, vec2):
        vec1_flat = np.concatenate([v.cpu().numpy().flatten() for v in vec1.values()])
        vec2_flat = np.concatenate([v.cpu().numpy().flatten() for v in vec2.values()])
        norm1 = np.linalg.norm(vec1_flat)
        norm2 = np.linalg.norm(vec2_flat)
        if norm1 < eps or norm2 < eps:
            return 0.0
        return np.dot(vec1_flat, vec2_flat) / (norm1 * norm2)

    scaled_updates = []
    for w in local_weights:
        sim = cosine_similarity_safe(w, root_weights)
        # Ensure similarity is a finite number
        if not np.isfinite(sim):
            sim = 0.0
        scaled_w = {k: v * sim for k, v in w.items()}
        scaled_updates.append(scaled_w)

    return average_weights(scaled_updates)


# -------------------------
# Krum aggregation
# -------------------------
def krum_aggregation(local_weights, num_to_select=1):
    """
    Byzantine-resilient Krum aggregation.
    """
    n = len(local_weights)
    vectors = []
    for state in local_weights:
        vec = torch.cat([p.view(-1) for p in state.values()])
        vectors.append(vec)
    vectors = torch.stack(vectors)

    distances = torch.cdist(vectors, vectors, p=2)
    scores = []
    for i in range(n):
        sorted_distances, _ = torch.sort(distances[i])
        score = torch.sum(sorted_distances[1:(n - num_to_select)])
        scores.append(score.item())

    selected_indices = np.argsort(scores)[:num_to_select]
    selected_weights = [local_weights[i] for i in selected_indices]

    aggregated = {}
    for key in selected_weights[0].keys():
        aggregated[key] = torch.mean(torch.stack([w[key] for w in selected_weights]), dim=0)

    return aggregated

# -------------------------
# Placeholder for other defenses (if needed later)
# -------------------------
def geom_median(local_weights):
    return average_weights(local_weights)

def flame(local_weights):
    return average_weights(local_weights)

def afa(local_weights):
    return average_weights(local_weights)

def foolsgold(local_weights):
    return average_weights(local_weights)


