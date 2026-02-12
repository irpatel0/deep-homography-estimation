#!/usr/bin/env python
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""


# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)

import os
import random
import sys
import numpy as np
import argparse
from Network.Network import HomographyModel
from tqdm import tqdm
import torch
import Helper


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
        os.path.join(ImgPath, f"{i}.jpg")
        for i in range(1, len(os.listdir(ImgPath)) + 1)
    ]

    total_epe = 0.0
    num_images = 0

    # Process images in batches for efficiency
    for i in tqdm(range(0, len(image_files), batch_size), desc="Testing"):
        batch_files = image_files[i : i + batch_size]

        Pa_batch, Pb_batch, H4Pt_batch, Corners_Batch = [], [], [], []

        for img_file in batch_files:
            Pa, Pb, H4Pt, corners = Helper.generatePatchAndDeltaCoords(img_file)
            if Pa is None:
                continue

            # Normalize
            Pa_batch.append(torch.from_numpy(Pa)[None, :, :].float() / 255.0 - 0.5)
            Pb_batch.append(torch.from_numpy(Pb)[None, :, :].float() / 255.0 - 0.5)
            H4Pt_batch.append(torch.from_numpy(H4Pt).float())
            Corners_Batch.append(torch.from_numpy(corners).float() / (Pa.shape[0] - 1))

        if len(Pa_batch) == 0:
            continue

        Pa_batch = torch.stack(Pa_batch).to(device)
        Pb_batch = torch.stack(Pb_batch).to(device)
        H4Pt_batch = torch.stack(H4Pt_batch).to(device)
        Corners_Batch = torch.stack(Corners_Batch).to(device)

        with torch.no_grad():
            pred_H4Pt = model(Pa_batch, Pb_batch)

        batch_epe = EPE(pred_H4Pt, H4Pt_batch)
        total_epe += batch_epe.item() * len(Pa_batch)
        num_images += len(Pa_batch)

    return total_epe / num_images if num_images > 0 else float("nan")


def main():
    """
    Inputs:
    None
    Outputs:
    Prints out the confusion matrix with accuracy
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default="Phase2/Checkpoints/supervised/0a0model.ckpt",
        help="Path to load latest model from, Default:Phase2/Checkpoints/supervised/0a0model.ckpt",
    )
    Parser.add_argument(
        "--TrainImgPath",
        dest="TrainImgPath",
        default="Phase2/Data/Train",
        help="Path to load images from, Default:Phase2/Data/Train",
    )
    Parser.add_argument(
        "--ValImgPath",
        dest="ValImgPath",
        default="Phase2/Data/Val",
        help="Path to load images from, Default:Phase2/Data/Val",
    )
    Parser.add_argument(
        "--TestImgPath",
        dest="TestImgPath",
        default="Phase2/Data/Test",
        help="Path to load images from, Default:Phase2/Data/Test",
    )
    Parser.add_argument(
        "--ModelType",
        default="supervised",
        help="Model type, Supervised or Unsupervised? Choose from supervised and unsupervised, Default:supervised",
    )

    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    TrainImgPath = Args.TrainImgPath
    ValImgPath = Args.ValImgPath
    TestImgPath = Args.TestImgPath
    ModelType = Args.ModelType
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HomographyModel(mode=ModelType.lower()).to(device)

    if not os.path.exists(ModelPath):
        raise FileNotFoundError(f"Model not found at {ModelPath}")
    CheckPoint = torch.load(ModelPath, map_location=device)
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()

    train_epe = TestOperation(model, TrainImgPath, device=device)
    val_epe = TestOperation(model, ValImgPath, device=device)
    test_epe = TestOperation(model, TestImgPath, device=device)
    print(f"Train EPE: {train_epe:.4f}")
    print(f"Val EPE: {val_epe:.4f}")
    print(f"Test EPE: {test_epe:.4f}")

if __name__ == "__main__":
    main()
