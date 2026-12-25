import os
import sys
import numpy as np
import argparse
from network.network import HomographyModel
from tqdm import tqdm
import torch
import helper as Helper


# Don't generate pyc codes
sys.dont_write_bytecode = True

def EPE(pred_H4Pt, truth_H4Pt):
    pred_H4Pt = pred_H4Pt.view(-1, 4, 2)
    truth_H4Pt = truth_H4Pt.view(-1, 4, 2)

    pointError = torch.norm(pred_H4Pt - truth_H4Pt, dim=2)
    epe = pointError.mean()
    return epe


def TestOperation(model, ImgPath, device=torch.device("cpu")):

    batch_size = 16
    image_files = [
        os.path.join(ImgPath, f)
        for f in sorted(os.listdir(ImgPath)) if f.lower().endswith(".jpg")
    ]

    identity_epe = 0.0
    total_epe = 0.0
    num_images = 0

    # Process images in batches for efficiency
    for i in tqdm(range(0, len(image_files), batch_size), desc="Testing"):
        batch_files = image_files[i : i + batch_size]

        Pa_batch, Pb_batch, H4Pt_batch = [], [], []

        for index, img_file in enumerate(batch_files, start=i):
            rng = np.random.RandomState(42 + index)
            Pa, Pb, H4Pt, _ = Helper.generatePatchAndDeltaCoords(img_file, rng)
            if Pa is None:
                continue

            # Normalize
            Pa_batch.append(torch.from_numpy(Pa)[None, :, :].float() / 255.0 - 0.5)
            Pb_batch.append(torch.from_numpy(Pb)[None, :, :].float() / 255.0 - 0.5)
            H4Pt_batch.append(torch.from_numpy(H4Pt).float())

        if len(Pa_batch) == 0:
            continue

        Pa_batch = torch.stack(Pa_batch).to(device)
        Pb_batch = torch.stack(Pb_batch).to(device)
        H4Pt_batch = torch.stack(H4Pt_batch).to(device)

        with torch.no_grad():
            pred_H4Pt = model.decode(model(Pa_batch, Pb_batch))

        identity_epe += EPE(torch.zeros_like(H4Pt_batch), H4Pt_batch).item() * len(Pa_batch)
        batch_epe = EPE(pred_H4Pt, H4Pt_batch)
        total_epe += batch_epe.item() * len(Pa_batch)
        num_images += len(Pa_batch)

    if not num_images:
        raise ValueError(f"No evaluation pairs in {ImgPath}")
    return total_epe / num_images, identity_epe / num_images


def main():
    """
    Inputs:
    None
    Outputs:
    Prints model and identity corner errors in pixels
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default=None,
        help="Defaults to checkpoints/<mode>/best.pt",
    )
    Parser.add_argument(
        "--TrainImgPath",
        dest="TrainImgPath",
        default="data/coco/Train",
        help="Path to load images from, Default:data/coco/Train",
    )
    Parser.add_argument(
        "--ValImgPath",
        dest="ValImgPath",
        default="data/coco/Val",
        help="Path to load images from, Default:data/coco/Val",
    )
    Parser.add_argument(
        "--TestImgPath",
        dest="TestImgPath",
        default="data/coco/Test",
        help="Path to load images from, Default:data/coco/Test",
    )
    Parser.add_argument(
        "--ModelType",
        default="supervised",
        help="Model type, Supervised or Unsupervised? Choose from supervised and unsupervised, Default:supervised",
    )

    Args = Parser.parse_args()
    ModelPath = Args.ModelPath or f"checkpoints/{Args.ModelType.lower()}/best.pt"
    TrainImgPath = Args.TrainImgPath
    ValImgPath = Args.ValImgPath
    TestImgPath = Args.TestImgPath
    ModelType = Args.ModelType
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HomographyModel(mode=ModelType.lower()).to(device)

    if not os.path.exists(ModelPath):
        raise FileNotFoundError(f"Model not found at {ModelPath}")
    CheckPoint = torch.load(ModelPath, map_location=device, weights_only=True)
    if CheckPoint.get("mode", model.mode) != model.mode:
        raise ValueError("Checkpoint does not match --ModelType")
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()

    train_epe, train_identity = TestOperation(model, TrainImgPath, device=device)
    val_epe, val_identity = TestOperation(model, ValImgPath, device=device)
    test_epe, test_identity = TestOperation(model, TestImgPath, device=device)
    print(f"Train EPE: {train_epe:.4f} px | Identity EPE: {train_identity:.4f} px")
    print(f"Val EPE: {val_epe:.4f} px | Identity EPE: {val_identity:.4f} px")
    print(f"Test EPE: {test_epe:.4f} px | Identity EPE: {test_identity:.4f} px")

if __name__ == "__main__":
    main()
