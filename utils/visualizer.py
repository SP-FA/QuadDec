import os


def plot_loss_history(history, output_dir, is_eval=False):
    """Plot loss curves (unchanged, kept for compatibility)."""
    import json
    json_path = os.path.join(output_dir, "loss_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=4)

    prefix = "val_" if is_eval else ""
    import matplotlib.pyplot as plt

    key_total = "val_total_loss" if is_eval else "total_loss"
    if key_total in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history[key_total], label="Total Loss", color="#d62728", linewidth=2)
        plt.title("Total Loss", fontsize=12)
        plt.xlabel("Epoch", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.pdf"))
        plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.png"))
        plt.close()

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if "loss" not in key.lower():
            continue
        if is_eval and "val" not in key:
            continue
        if not is_eval and "val" in key:
            continue
        plt.plot(values, label=key, linewidth=1.5)
    plt.title("Component Losses", fontsize=12)
    plt.xlabel("Epoch", fontsize=10)
    plt.yscale("log")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.pdf"))
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.png"))
    plt.close()

