#!/usr/bin/evn python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""


# Code starts here:

import os
import numpy as np
import cv2
import argparse
import helper as Helper
from network.network import HomographyModel
import torch

# Add any python libraries here


def getHomography(patchA, patchB, ModelPath, ModelType):
    """
    Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
    """
    Pa_Batch = []
    Pb_Batch = []

    Pa_Batch.append(torch.from_numpy(patchA)[None, :, :].float() / 255.0 - 0.5)
    Pb_Batch.append(torch.from_numpy(patchB)[None, :, :].float() / 255.0 - 0.5)

    # Predict output with forward pass, MiniBatchSize for Test is 1
    model = HomographyModel(mode=ModelType.lower())
    CheckPoint = torch.load(ModelPath, map_location=torch.device('cpu'))
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()

    pred_H4Pt = model(torch.stack(Pa_Batch), torch.stack(Pb_Batch))
    pred_H4Pt = pred_H4Pt.detach().numpy()[0]

    H = Helper.computeHomography(pred_H4Pt * 32)
    return H


def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default="checkpoints/supervised/0a0model.ckpt",
        help="Path to load latest model from, Default:checkpoints/supervised/0a0model.ckpt",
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

    Args = Parser.parse_args()
    os.makedirs("outputs/deep", exist_ok=True)
    ModelPath = Args.ModelPath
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

    images = [
        cv2.resize(cv2.imread(os.path.join(image_folder, f)), (320, 240))
        for f in filenames
    ]

    pano = images[0]
    H_cum = np.eye(3)

    midLen = 160
    midHeight = 120
    cv2.imwrite("outputs/deep/mypano.png", pano)

    # Skip every few images, so drift doesnt stack up unnecessarily
    skip = 5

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

        cv2.imwrite("outputs/deep/basePatch.png", baseImgPatch)
        cv2.imwrite("outputs/deep/newPatch.png", newImgPatch)

        H = getHomography(
            cv2.cvtColor(baseImgPatch, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(newImgPatch, cv2.COLOR_BGR2GRAY),
            ModelPath,
            ModelType,
        )

        H_cum = np.dot(H_cum, H)

        """
        Image Warping + Blending
        Save Panorama output as mypano.png
        """

        pano = Helper.warpAndBlendImages(pano, newImg, H_cum)
        cv2.imwrite("outputs/deep/mypano.png", pano)

    print("Image Stitching Complete!")


if __name__ == "__main__":
    main()
