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
import Helper
from Network.Network import HomographyModel
import torch

# Add any python libraries here

def getHomography(patchA, patchB, ModelPath):
    """
	Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
	"""
    Pa_Batch = []
    Pb_Batch = []

    Pa_Batch.append(torch.from_numpy(patchA)[None, :, :].float() / 255.0)
    Pb_Batch.append(torch.from_numpy(patchB)[None, :, :].float() / 255.0)

    # Predict output with forward pass, MiniBatchSize for Test is 1
    model = HomographyModel()
    CheckPoint = torch.load(ModelPath)
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()

    pred_H4Pt = model(torch.stack(Pa_Batch), torch.stack(Pb_Batch))
    pred_H4Pt = pred_H4Pt.detach().numpy()[0]

    H = Helper.computeHomography(pred_H4Pt * 32)
    return H

def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--NumFeatures', default=200, help='Number of best features to extract from each image, Default:200')
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default="Phase2/Checkpoints/p16t16.ckpt",
        help="Path to load latest model from, Default:Phase2/Checkpoints/50model.ckpt",
    )
    Parser.add_argument(
        '--imagesFolder',
        dest='imagesFolder',
        default='Phase2/Data/Phase2Pano/unity_hall',
        help='Folder with .jpg images to stitch, Default:Phase1/Data/Train/Set1/')

    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    image_folder = Args.imagesFolder


    """
    Read a set of images for Panorama stitching
    """

    filenames = sorted([f for f in os.listdir(image_folder) if f.endswith(".jpg")],
                       key=lambda x: int(os.path.splitext(x)[0]))
    if not filenames:
        print("No images found")
        return

    images = [cv2.resize(cv2.imread(os.path.join(image_folder, f)), (320, 240)) for f in filenames]

    pano = images[0]
    H_cum = np.eye(3)

    midLen = 160
    midHeight = 120
    cv2.imwrite("mypano.png", pano)


    #H starts at 0,0, so we have to shift with translation matrices to where we got the patch from
    T = np.array([[1, 0, midLen - 64],
                [0, 1, midHeight - 64],
                [0, 0, 1]])

    T_inv = np.linalg.inv(T)

    #Skip every few images, so drift doesnt stack up unnecessarily
    skip = 5

    for i in range(0, len(images) - 1, skip):

        baseImg = images[i]
        newImg = images[i+skip]

        baseImgPatch = baseImg[midHeight -64 : midHeight + 64, midLen -64 : midLen + 64]
        newImgPatch = newImg[midHeight -64 : midHeight + 64, midLen -64 : midLen + 64]

        cv2.imwrite("basePatch.png", baseImgPatch)
        cv2.imwrite("newPatch.png", newImgPatch)

        H = getHomography(cv2.cvtColor(baseImgPatch, cv2.COLOR_BGR2GRAY), 
                          cv2.cvtColor(newImgPatch, cv2.COLOR_BGR2GRAY), 
                          ModelPath)
        
        # 
        H_global = np.dot(np.dot(T, H), T_inv)
        H_cum = np.dot(H_cum, np.linalg.inv(H_global))
        
        pano = Helper.warpAndBlendImages(pano, newImg, H_cum)
        cv2.imwrite("mypano.png", pano)

    """
    Image Warping + Blending
    Save Panorama output as mypano.png
    """

    print("Image Stitching Complete!")
    cv2.imwrite("mypano.png", pano)

if __name__ == "__main__":
    main()
