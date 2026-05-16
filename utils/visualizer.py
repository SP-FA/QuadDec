import os
import json
import matplotlib.pyplot as plt


def plot_loss_history(history, output_dir, is_eval=False):
    """
    绘制 Loss 曲线并保存
    history: dict, 格式为 {'total_loss': [v1, v2...], 'loss_cls': [v1, v2...], ...}
    """
    prefix = "val_" if is_eval else ""
    json_path = os.path.join(output_dir, "loss_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=4)

    plt.figure(figsize=(10, 6))
    if is_eval is False:
        plt.plot(history['total_loss'], label='Total Loss', color='red', linewidth=2)
    else:
        plt.plot(history['val_total_loss'], label='Total Loss', color='red', linewidth=2)
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, prefix + "loss_curve_total.png"))
    plt.close()

    def valid_key(key):
        if is_eval is False:
            if key == 'total_loss' or 'val' in key:
                return False
        else:
            if key == 'val_total_loss' or 'val' not in key:
                return False
        return True

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if not valid_key(key): continue
        if "giou" not in key: continue
        plt.plot(values, label=key)
    
    plt.title('Component Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')  # 因为不同 loss 量级可能不同，用对数坐标可能更清晰
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.savefig(os.path.join(output_dir, prefix + "loss_curve_giou_.png"))
    plt.close()

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if not valid_key(key): continue
        if "bbox" not in key: continue
        plt.plot(values, label=key)
    
    plt.title('Component Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')  # 因为不同 loss 量级可能不同，用对数坐标可能更清晰
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.savefig(os.path.join(output_dir, prefix + "loss_curve_bbox_.png"))
    plt.close()

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if not valid_key(key): continue
        if "ce" not in key: continue
        plt.plot(values, label=key)
    
    plt.title('Component Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')  # 因为不同 loss 量级可能不同，用对数坐标可能更清晰
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.savefig(os.path.join(output_dir, prefix + "loss_curve_ce_.png"))
    plt.close()
