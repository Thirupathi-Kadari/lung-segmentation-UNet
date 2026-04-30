import os
import torch
from torchvision.utils import save_image

from dataset import get_data_loader
from model import UNet


def predict_masks(
    test_images_path="data/test/images",
    model_path="models/lung_unet_model.pth",
    output_dir="outputs/predicted_masks",
    batch_size=1
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)

    _, test_loader = get_data_loader(
        images_path=test_images_path,
        masks_path=None,
        batch_size=batch_size,
        shuffle=False
    )

    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        for images, image_names in test_loader:
            images = images.to(device)

            outputs = model(images)
            preds = torch.sigmoid(outputs)
            preds = preds > 0.5
            preds = preds.float()

            for i in range(images.size(0)):
                image_name = image_names[i]
                save_path = os.path.join(output_dir, f"pred_mask_{image_name}")
                save_image(preds[i], save_path)

    print(f"Predicted masks saved to {output_dir}")


if __name__ == "__main__":
    predict_masks(
        test_images_path="data/test/images",
        model_path="models/lung_unet_model.pth",
        output_dir="outputs/predicted_masks",
        batch_size=1
    )