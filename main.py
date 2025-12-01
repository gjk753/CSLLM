from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
import numpy as np
import torch
import random
from collections import defaultdict
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    
    def forward(self, x):
        return self.model(x)

def generate_scaffolds(smiles_list, include_chirality=False):
    scaffolds = defaultdict(list)
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
        scaffolds[scaffold].append(i)
    return scaffolds

def scaffold_split_train_val_test(smiles_list, seed):
    total = len(smiles_list)
    train_size = int(0.8 * total)
    val_size = int(0.1 * total)
    test_size = int(0.1 * total)

    scaffolds = generate_scaffolds(smiles_list, include_chirality=False)

    train_idx, valid_idx, test_idx = [], [], []
    train_scaffold_count, valid_scaffold_count, test_scaffold_count = 0, 0, 0
    index_sets = list(scaffolds.values())
    big_index_sets = []
    small_index_sets = []
    for indices in index_sets:
        if len(indices) > val_size / 2 or len(indices) > test_size / 2:
            big_index_sets.append(indices)
        else:
            small_index_sets.append(indices)

    random.seed(seed)
    random.shuffle(big_index_sets)
    random.shuffle(small_index_sets)
    index_sets = big_index_sets + small_index_sets

    for index_set in index_sets:
        if len(train_idx) + len(index_set) <= train_size:
            train_idx.extend(index_set)
            train_scaffold_count += 1
        elif len(valid_idx) + len(index_set) <= val_size:
            valid_idx.extend(index_set)
            valid_scaffold_count += 1
        else:
            test_idx.extend(index_set)
            test_scaffold_count += 1

    print(f"Total: {total}, Train: {len(train_idx)}, Val: {len(valid_idx)}, Test: {len(test_idx)}")

    return train_idx, valid_idx, test_idx

def evaluate_scaffold_split(features, targets, smiles_list, dataset_name, k):
    train_idx, val_idx, test_idx = scaffold_split_train_val_test(smiles_list, seed=24)

    if len(test_idx) == 0 or len(val_idx) == 0:
        print(f"Skipping {dataset_name} with k={k} due to empty test or validation set.")
        return None

    X_train, X_val, X_test = features[train_idx], features[val_idx], features[test_idx]
    y_train, y_val, y_test = targets[train_idx], targets[val_idx], targets[test_idx]

    # Test set has only one class
    if len(np.unique(y_test)) == 1:
        print(f"Skipping AUC calculation for {dataset_name} with k={k} because y_test has only one class.")
        return None

    # Convert to Tensor
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long).to(device)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

    model = MLP(X_train.shape[1], 2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    best_val_auc = 0
    best_model_state = None
    for epoch in range(150):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.softmax(model(X_val_tensor), dim=1)[:, 1].cpu().numpy()
            if len(np.unique(y_val)) < 2:
                print(f"Skipping val AUC calc at epoch {epoch} (only one class in y_val).")
                continue
            val_auc = roc_auc_score(y_val, val_probs)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_model_state = model.state_dict()

    if best_model_state is None:
        print(f"No valid model found for {dataset_name} with k={k}")
        return None
    
    model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        y_pred_proba = torch.softmax(model(X_test_tensor), dim=1)[:, 1].cpu().numpy()
        auc = roc_auc_score(y_test, y_pred_proba)
        print(f"Test AUC for {dataset_name} with k={k}: {auc}")
    
    return auc
def load_emb(dataset, dataset_path, embedding_path, k):
    df = pd.read_csv(f"{dataset_path}{dataset}.csv", encoding='gbk')
    targets = df["labels"].to_numpy()
    features_df = pd.read_csv(f"{embedding_path}{dataset}_layer_32.csv")
    embeddings = features_df.values  # Convert DataFrame to numpy array
    features = whiten_k(embeddings, k)
    smiles_list = df["smiles"].to_list()
    return features, targets, smiles_list

def whiten_k(embeddings, k):
    mean = np.mean(embeddings, axis=0)
    cov = np.cov(embeddings, rowvar=False)
    U, S, Vt = np.linalg.svd(cov)
    Sigma_inv_sqrt = np.diag(1.0 / np.sqrt(S))
    W = U[:, :k] @ Sigma_inv_sqrt[:k, :k]

    transformed_embeddings = np.zeros((embeddings.shape[0], k))
    for i in range(embeddings.shape[0]):
        transformed_embeddings[i, :] = (embeddings[i, :] - mean) @ W
    
    return transformed_embeddings

embedding_path = 
dataset_path = 
datasets = ['bace']  # Can replace with multiple datasets
result = []
k_values = [128]

for i in range(5):
    for k in k_values:
        for dataset in datasets:
            print(f"Evaluating {dataset} with k={k} ...........")
            features, targets, smiles_list = load_emb(dataset, dataset_path, embedding_path, k)
            task_type = "classification"

            auc = evaluate_scaffold_split(features, targets, smiles_list, dataset, k)

            print(f"AUC for {dataset} with k={k}: {auc}")

# print(result)
# l = len(result)
# total = sum(result)
# print("total", total/l)
# min_val = min(result)
# print("min", min_val)
# max_val = max(result)
# print("max", max_val)