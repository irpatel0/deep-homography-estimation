import os
import numpy as np
import cv2
import argparse
import helper as Helper
from network.network import HomographyModel
import torch

# Add any python libraries here


@torch.inference_mode()
def getHomography(patchA, patchB, model, device, x, y):
    """
    Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
    """
    Pa_Batch = []
    Pb_Batch = []

    Pa_Batch.append(torch.from_numpy(patchA)[None, :, :].float() / 255.0 - 0.5)
    Pb_Batch.append(torch.from_numpy(patchB)[None, :, :].float() / 255.0 - 0.5)

    # Predict output with forward pass, MiniBatchSize for Test is 1
    pred_H4Pt = model(torch.stack(Pa_Batch).to(device), torch.stack(Pb_Batch).to(device))
    pred_H4Pt = model.decode(pred_H4Pt).cpu().numpy()[0]

    # Convert the patch homography to full-image coordinates.
    H = Helper.computeHomography(pred_H4Pt)
    T = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=float)
    return T @ H @ np.linalg.inv(T)


def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default=None,
        help="Defaults to checkpoints/<mode>/best.pt",
    )
    Parser.add_argument(
        "--imagesFolder",
        dest="imagesFolder",
        default="data/panoramas/tower",
        help="Folder with .jpg images to stitch, Default:data/panoramas/tower",
    )
    Parser.add_argument(
        "--ModelType",
        default="supervised",
        help="Model type, Supervised or Unsupervised? Choose from supervised and unsupervised, Default:supervised",
    )

    Parser.add_argument("--skip", type=int, default=2, help="Frame stride")
    Args = Parser.parse_args()
    if Args.skip < 1:
        Parser.error("--skip must be positive")
    os.makedirs("outputs/deep", exist_ok=True)
    ModelPath = Args.ModelPath or f"checkpoints/{Args.ModelType.lower()}/best.pt"
    image_folder = Args.imagesFolder
    ModelType = Args.ModelType

    """
    Read a set of images for Panorama stitching
    """

    filenames = sorted(
        [f for f in os.listdir(image_folder) if f.endswith(".jpg")],
        key=lambda x: int(os.path.splitext(x)[0]),
    )
    if not filenames:
        print("No images found")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HomographyModel(mode=ModelType).to(device)
    CheckPoint = torch.load(ModelPath, map_location=device, weights_only=True)
    if CheckPoint.get("mode", model.mode) != model.mode:
        raise ValueError("Checkpoint does not match --ModelType")
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()

    images = [
        cv2.resize(cv2.imread(os.path.join(image_folder, f)), (320, 240))
        for f in filenames
    ]

    selected = [images[0]]
    pairwise = []
    midLen = 160
    midHeight = 120

    # Skip every few images, so drift doesnt stack up unnecessarily
    skip = Args.skip

    for i in range(0, len(images) - 1, skip):

        baseImg = images[i]
        if i + skip >= len(images):
            newImg = images[-1]
        else:
            newImg = images[i + skip]

        baseImgPatch = baseImg[
            midHeight - 64 : midHeight + 64, midLen - 64 : midLen + 64
        ]
        newImgPatch = newImg[midHeight - 64 : midHeight + 64, midLen - 64 : midLen + 64]

        if i + skip >= len(images) - 1:
            cv2.imwrite("outputs/deep/basePatch.png", baseImgPatch)
            cv2.imwrite("outputs/deep/newPatch.png", newImgPatch)

        H = getHomography(
            cv2.cvtColor(baseImgPatch, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(newImgPatch, cv2.COLOR_BGR2GRAY),
            model,
            device,
            midLen - 64,
            midHeight - 64,
        )
        selected.append(newImg)
        pairwise.append(H)

    # Warp each original frame once into the middle frame's coordinates.
    pano = Helper.warpAndBlendImages(selected, pairwise)
    cv2.imwrite("outputs/deep/mypano.png", pano)

    print("Image Stitching Complete!")


if __name__ == "__main__":
    main()
