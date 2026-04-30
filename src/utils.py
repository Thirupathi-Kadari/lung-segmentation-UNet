import os
import torch
import matplotlib.pyplot as plt


def iou_score(pred, target):
    pred = pred.bool()
    target = target.bool()

    intersection = torch.logical_and(pred, target).sum()
    union = torch.logical_or(pred, target).sum()

    if union == 0:
        return torch.tensor(0.0, device=pred.device)

    return intersection / union


def dice_score(pred, target):
    pred = pred.float()
    target = target.float()

    intersection = torch.sum(pred * target)
    union = torch.sum(pred) + torch.sum(target)

    if union == 0:
        return torch.tensor(0.0, device=pred.device)

    return (2 * intersection) / union


def save_training_plots(
    train_loss_list,
    test_loss_list,
    train_iou_list,
    test_iou_list,
    train_dice_list,
    test_dice_list,
    output_dir="outputs"
):
    os.makedirs(output_dir, exist_ok=True)

    epochs = list(range(1, len(train_loss_list) + 1))

    plt.figure()
    plt.plot(epochs, train_dice_list, label="Train Dice Score")
    plt.plot(epochs, test_dice_list, label="Test Dice Score")
    plt.xlabel("Epochs")
    plt.ylabel("Dice Score")
    plt.legend()
    plt.title("Train/Test Dice Score")
    plt.savefig(os.path.join(output_dir, "dice_score.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, train_loss_list, label="Train Loss")
    plt.plot(epochs, test_loss_list, label="Test Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Train/Test Loss")
    plt.savefig(os.path.join(output_dir, "loss.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, train_iou_list, label="Train IoU")
    plt.plot(epochs, test_iou_list, label="Test IoU")
    plt.xlabel("Epochs")
    plt.ylabel("IoU")
    plt.legend()
    plt.title("Train/Test IoU")
    plt.savefig(os.path.join(output_dir, "iou_score.png"))
    plt.close()