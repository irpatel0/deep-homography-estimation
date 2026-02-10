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

import cv2
import os
import sys
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from torchvision.transforms import ToTensor
import argparse
from Network.Network import HomographyModel
import shutil
import string
import math as m
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
import torch
import Helper


# Don't generate pyc codes
sys.dont_write_bytecode = True

def GenerateTestSet(ImgPath):
    Pa_Batch = []
    Pb_Batch = []
    H4Pt_Batch = []

    for i in range(1, len(os.listdir(ImgPath)) + 1, 1):

        ImageName = ImgPath + os.sep + str(i) + ".jpg"

        Pa, Pb, H4Pt = Helper.generatePatchAndDeltaCoords(ImageName)
        if(Pa is None):
            continue

        # Append All Images and Mask
        Pa_Batch.append(torch.from_numpy(Pa)[None, :, :].float() / 255.0)
        Pb_Batch.append(torch.from_numpy(Pb)[None, :, :].float() / 255.0)
        H4Pt_Batch.append(torch.from_numpy(H4Pt).float())

    return (torch.stack(Pa_Batch), torch.stack(Pb_Batch), torch.stack(H4Pt_Batch))

def EPE(pred_H4Pt, truth_H4Pt):
    pred_H4Pt = pred_H4Pt.view(-1, 4, 2)
    truth_H4Pt = truth_H4Pt.view(-1, 4, 2)

    pointError = torch.norm(pred_H4Pt - truth_H4Pt, dim=2)
    epe = pointError.mean()
    return epe



def TestOperation(model, ImgPath):
    Pa_Set, Pb_set, truth_H4Pt = GenerateTestSet(ImgPath)
    pred_H4Pt = model(Pa_Set, Pb_set)
    #Return back to scale
    scaled_pred_H4Pt = pred_H4Pt * 32.0
    epe = EPE(scaled_pred_H4Pt, truth_H4Pt)

    return epe
    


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
        default="Phase2/Checkpoints/49model.ckpt",
        help="Path to load latest model from, Default:Phase2/Checkpoints/50model.ckpt",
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

    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    TrainImgPath = Args.TrainImgPath
    ValImgPath = Args.ValImgPath
    TestImgPath = Args.TestImgPath

    model = HomographyModel()
    CheckPoint = torch.load(ModelPath)
    model.load_state_dict(CheckPoint["model_state_dict"])
    model.eval()


    print(f"Average EPE Train: {TestOperation(model, TrainImgPath)}")
    print(f"Average EPE Val: {TestOperation(model, ValImgPath)}")
    print(f"Average EPE Test: {TestOperation(model, TestImgPath)}")




if __name__ == "__main__":
    main()
