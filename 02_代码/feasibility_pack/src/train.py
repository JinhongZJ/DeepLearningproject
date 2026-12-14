import copy
import os
import random
import numpy as np

# Must be set before CUDA BLAS is initialized for strict deterministic matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from sklearn.metrics import f1_score


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed, deterministic=True):
    """Seed Python/NumPy/PyTorch before *model construction* and training.

    Calling this before every model instance fixes the previous reproducibility bug
    where model parameters were initialized before torch.manual_seed(...).
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # warn_only avoids failing on an uncommon nondeterministic op while still
        # surfacing it during a feasibility run.
        torch.use_deterministic_algorithms(True, warn_only=True)


def standardize(train_x, *others):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    out = [(train_x - mean) / std]
    out.extend([(x - mean) / std for x in others])
    return out


def macro_f1(model, x, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float32, device=device))
        pred = logits.argmax(dim=1).cpu().numpy()
    return float(f1_score(y, pred, average="macro"))


def fit_model(model, x_train, y_train, x_val, y_val, x_test, y_test, cfg, seed):
    # Re-seed immediately before optimization as well. The same seed must already
    # have been used before model construction in run_architecture_suite().
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", True)))
    device = choose_device(cfg.get("device", "auto"))
    model = model.to(device)
    x_train, x_val, x_test = standardize(x_train, x_val, x_test)
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.long, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, stale = None, -1.0, 0
    max_epochs, patience = int(cfg["epochs"]), int(cfg["patience"])
    for epoch in range(max_epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xt), yt)
        loss.backward(); opt.step()
        val = macro_f1(model, x_val, y_val, device)
        if val > best_val + 1e-6:
            best_val, stale = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    test = macro_f1(model, x_test, y_test, device)
    return {"val_macro_f1": best_val, "test_macro_f1": test, "epochs_run": epoch + 1}
