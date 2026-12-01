import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_DIM = 12


class LearnedNodeScorer(nn.Module):
    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def load_jsonl(path: Path):
    features = []
    labels = []
    rewards = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            feat = row.get("features")
            if feat is None or len(feat) != FEATURE_DIM:
                raise ValueError(f"Expected features[{FEATURE_DIM}] in {path}")
            features.append(feat)
            if "label" in row:
                labels.append(float(row["label"]))
            elif "reward" in row:
                rewards.append(float(row["reward"]))
            else:
                raise ValueError("Each row must contain either 'label' or 'reward'")

    x = torch.tensor(features, dtype=torch.float32)
    if labels:
        y = torch.tensor(labels, dtype=torch.float32)
        mode = "classification"
    else:
        y = torch.tensor(rewards, dtype=torch.float32)
        mode = "regression"
    return x, y, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StateSpec v3 learned node scorer")
    parser.add_argument("--train_jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x, y, mode = load_jsonl(args.train_jsonl)
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = LearnedNodeScorer(hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss() if mode == "classification" else nn.MSELoss()

    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)
        print(f"epoch={epoch + 1:03d} loss={total_loss / len(dataset):.6f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_dim": FEATURE_DIM,
            "hidden_dim": args.hidden_dim,
            "training_mode": mode,
            "train_jsonl": str(args.train_jsonl),
        },
        args.output,
    )
    print(json.dumps({"checkpoint": str(args.output), "mode": mode, "num_samples": len(dataset)}, indent=2))


if __name__ == "__main__":
    main()
