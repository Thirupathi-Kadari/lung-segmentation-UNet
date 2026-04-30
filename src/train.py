import os
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_data_loader
from model import UNet
from utils import iou_score, dice_score, save_training_plots


def train_model(
    train_images_path="data/train/images",
    train_masks_path="data/train/masks",
    test_images_path="data/test/images",
    test_masks_path="data/test/masks",
    learning_rate=0.0001,
    batch_size=16,
    num_epochs=100,
    checkpoint_path="models/lung_unet_model.pth"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    train_dataset, train_loader = get_data_loader(
        images_path=train_images_path,
        masks_path=train_masks_path,
        batch_size=batch_size,
        shuffle=True
    )

    test_dataset, test_loader = get_data_loader(
        images_path=test_images_path,
        masks_path=test_masks_path,
        batch_size=batch_size,
        shuffle=False
    )

    model = UNet(in_channels=3, out_channels=1).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    train_loss_list = []
    train_iou_list = []
    train_dice_list = []

    test_loss_list = []
    test_iou_list = []
    test_dice_list = []

    for epoch in range(num_epochs):
        model.train()

        train_loss = 0.0
        train_iou = 0.0
        train_dice = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, masks)

            preds = torch.sigmoid(outputs) > 0.5

            iou = iou_score(preds, masks > 0.5)
            dice = dice_score(preds, masks > 0.5)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_iou += iou.item() * images.size(0)
            train_dice += dice.item() * images.size(0)

        train_loss = train_loss / len(train_dataset)
        train_iou = train_iou / len(train_dataset)
        train_dice = train_dice / len(train_dataset)

        train_loss_list.append(train_loss)
        train_iou_list.append(train_iou)
        train_dice_list.append(train_dice)

        model.eval()

        test_loss = 0.0
        test_iou = 0.0
        test_dice = 0.0

        with torch.no_grad():
            for images, masks in test_loader:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)

                preds = torch.sigmoid(outputs) > 0.5

                iou = iou_score(preds, masks > 0.5)
                dice = dice_score(preds, masks > 0.5)

                test_loss += loss.item() * images.size(0)
                test_iou += iou.item() * images.size(0)
                test_dice += dice.item() * images.size(0)

        test_loss = test_loss / len(test_dataset)
        test_iou = test_iou / len(test_dataset)
        test_dice = test_dice / len(test_dataset)

        test_loss_list.append(test_loss)
        test_iou_list.append(test_iou)
        test_dice_list.append(test_dice)

        torch.save(model.state_dict(), checkpoint_path)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Train Loss: {train_loss:.4f}, "
            f"Train IoU: {train_iou:.4f}, "
            f"Train Dice: {train_dice:.4f}, "
            f"Test Loss: {test_loss:.4f}, "
            f"Test IoU: {test_iou:.4f}, "
            f"Test Dice: {test_dice:.4f}"
        )

    save_training_plots(
        train_loss_list=train_loss_list,
        test_loss_list=test_loss_list,
        train_iou_list=train_iou_list,
        test_iou_list=test_iou_list,
        train_dice_list=train_dice_list,
        test_dice_list=test_dice_list,
        output_dir="outputs"
    )

    avg_test_iou = sum(test_iou_list) / len(test_iou_list)
    avg_test_dice = sum(test_dice_list) / len(test_dice_list)

    print(f"Average Test IoU: {avg_test_iou:.4f}")
    print(f"Average Test Dice: {avg_test_dice:.4f}")
    print(f"Model saved to {checkpoint_path}")

    return model


if __name__ == "__main__":
    train_model(
        train_images_path="data/train/images",
        train_masks_path="data/train/masks",
        test_images_path="data/test/images",
        test_masks_path="data/test/masks",
        learning_rate=0.0001,
        batch_size=16,
        num_epochs=100,
        checkpoint_path="models/lung_unet_model.pth"
    )