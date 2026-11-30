"""Plot training curves from training_meta.json."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training(meta_path: str, output_dir: str | None = None):
    meta = json.loads(Path(meta_path).read_text())
    if output_dir is None:
        output_dir = str(Path(meta_path).parent)

    loss_hist = meta["loss_history"]
    eval_hist = meta["eval_history"]

    steps = [e["step"] for e in loss_hist]
    losses = [e["loss"] for e in loss_hist]
    eval_steps = [e["step"] for e in eval_hist]
    eval_losses = [e["eval_loss"] for e in eval_hist]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Train loss ────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(steps, losses, linewidth=0.8, alpha=0.6, label="Train loss")
    # Smoothed (rolling avg over 20 steps)
    window = 20
    if len(losses) > window:
        smoothed = [sum(losses[max(0,i-window):i+1]) / len(losses[max(0,i-window):i+1]) for i in range(len(losses))]
        ax.plot(steps, smoothed, linewidth=1.5, color="tab:blue", label=f"Smoothed ({window}-step avg)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Eval loss ─────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(eval_steps, eval_losses, "o-", color="tab:orange", linewidth=1.5, markersize=4, label="Eval loss")
    # Mark best checkpoint
    if meta.get("best_metric") is not None:
        best_idx = eval_losses.index(min(eval_losses))
        ax.axvline(eval_steps[best_idx], color="tab:green", linestyle="--", alpha=0.7, label=f"Best: step {eval_steps[best_idx]}")
        ax.scatter([eval_steps[best_idx]], [eval_losses[best_idx]], color="tab:green", s=80, zorder=5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Eval Loss")
    ax.set_title("Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    model_name = meta.get("model", "Unknown")
    total = meta.get("total_steps", "?")
    epoch = meta.get("epochs_completed", "?")
    fig.suptitle(f"{model_name} — {total} steps, {epoch:.1f} epochs", fontsize=13, y=1.02)
    fig.tight_layout()

    out_path = Path(output_dir) / "training_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    meta_path = sys.argv[1] if len(sys.argv) > 1 else "reports/v2_qwen-vl-8b/training_meta.json"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    plot_training(meta_path, output_dir)
