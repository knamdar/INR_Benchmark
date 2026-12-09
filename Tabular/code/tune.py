import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import optuna
import torch

from models import MODEL_REGISTRY, get_model
from trainer import build_point_dataloader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Ask Optuna for hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 512])
    depth = trial.suggest_categorical("depth", [4, 6, 8])

    model_kwargs: Dict[str, Any] = {"hidden_dim": hidden_dim, "depth": depth}
    
    # Model-specific parameters
    if args.model == "siren":
        w0 = trial.suggest_float("w0", 10.0, 50.0)
        w0_hidden = trial.suggest_float("w0_hidden", 10.0, 50.0)
        model_kwargs["w0"] = w0
        model_kwargs["w0_hidden"] = w0_hidden
    elif args.model == "wire":
        omega0 = trial.suggest_float("omega0", 10.0, 50.0)
        sigma0 = trial.suggest_float("sigma0", 5.0, 20.0)
        model_kwargs["omega0"] = omega0
        model_kwargs["sigma0"] = sigma0

    gen = torch.Generator().manual_seed(args.seed)
    
    # Use a small partial fraction for fast tuning, or what the user specifies
    dataloader, num_channels = build_point_dataloader(
        data_dir=args.data_dir,
        mode="partial" if args.fast else "full",
        partial_fraction=0.01 if args.fast else 1.0,
        min_partial=1024,
        batch_size=8192,
        preprocess=args.preprocess,
        generator=gen,
    )
    
    model_kwargs["out_dim"] = num_channels
    model = get_model(args.model, **model_kwargs).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=lr * 0.1)

    final_loss = float("inf")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        
        for coords, target in dataloader:
            coords = coords.to(device)
            target = target.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            preds = model(coords)
            loss = loss_fn(preds, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * coords.shape[0]
            count += coords.shape[0]
            
        final_loss = total_loss / max(count, 1)
        scheduler.step()
        
        # Report intermediate objective value
        trial.report(final_loss, epoch)
        
        # Handle pruning based on the intermediate value
        if trial.should_prune():
            raise optuna.TrialPruned()

    return final_loss


def main(args: argparse.Namespace) -> None:
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    study_name = f"{args.model}_study"
    storage_name = f"sqlite:///{out_dir / study_name}.db"
    
    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10)
    )
    
    logger.info(f"Starting optuna study for {args.model} with {args.n_trials} trials.")
    study.optimize(lambda trial: objective(trial, args), n_trials=args.n_trials)

    print("\n--- Tuning Complete ---")
    print(f"Number of finished trials: {len(study.trials)}")
    
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Number of pruned trials: {len(pruned_trials)}")
    print(f"Number of complete trials: {len(complete_trials)}")
    
    print("\nBest trial:")
    trial = study.best_trial
    print(f"  Value: {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
        
    out_path = Path(__file__).resolve().parent.parent / "outputs" / f"{args.model}_best_params.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(trial.params, indent=2))
    print(f"\nSaved best params to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune hyperparameters for INR models.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="siren")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--fast", action="store_true", help="Use partial fraction tuning for speed.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preprocess", type=str, default="images-based-minmax")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
