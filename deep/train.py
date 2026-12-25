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

import torch
from torch.utils.tensorboard import SummaryWriter
from network.network import HomographyModel
import os
import random
from utils import SetupAll, FindLatestModel
import argparse
from tqdm import tqdm
import helper as Helper

def GenerateBatch(BasePath, ImgDir, MiniBatchSize):
    """
    Inputs:
    BasePath - Path to COCO folder without "/" at the end
    DirNamesTrain - Variable with Subfolder paths to train files
    NOTE that Train can be replaced by Val/Test for generating batch corresponding to validation (held-out testing in this case)/testing
    TrainCoordinates - Coordinatess corresponding to Train
    NOTE that TrainCoordinates can be replaced by Val/TestCoordinatess for generating batch corresponding to validation (held-out testing in this case)/testing
    ImageSize - Size of the Image
    MiniBatchSize is the size of the MiniBatch
    Outputs:
    I1Batch - Batch of images
    CoordinatesBatch - Batch of coordinates
    """
    Pa_Batch = []
    Pb_Batch = []
    H4Pt_Batch = []
    CA_Batch = []

    ImageNum = 0
    dir_length = len(os.listdir(BasePath + os.sep + ImgDir))
    while ImageNum < MiniBatchSize:
        # Generate random image
        RandIdx = random.randint(1, dir_length)

        RandImageName = BasePath + os.sep + ImgDir + os.sep + str(RandIdx) + ".jpg"
        ImageNum += 1

        Pa, Pb, H4Pt, CA = Helper.generatePatchAndDeltaCoords(RandImageName)
        if(Pa is None):
            continue

        # Append All Images and Mask
        # Zero-center the images (subtract 0.5 to center around 0)
        Pa_Batch.append(torch.from_numpy(Pa)[None, :, :].float() / 255.0 - 0.5)
        Pb_Batch.append(torch.from_numpy(Pb)[None, :, :].float() / 255.0 - 0.5)
        H4Pt_Batch.append(torch.from_numpy(H4Pt).float() / 32)
        CA_Batch.append(torch.from_numpy(CA).float())

    return (torch.stack(Pa_Batch), torch.stack(Pb_Batch), torch.stack(H4Pt_Batch), torch.stack(CA_Batch))



def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print("Number of Epochs Training will run for " + str(NumEpochs))
    print("Factor of reduction in training data is " + str(DivTrain))
    print("Mini Batch Size " + str(MiniBatchSize))
    print("Number of Training Images " + str(NumTrainSamples))
    if LatestFile is not None:
        print("Loading latest checkpoint with the name " + LatestFile)


def TrainOperation(
    DirNameTrain,
    DirNameVal,
    NumEpochs,
    NumTrainSamples,
    MiniBatchSize,
    SaveCheckPoint,
    CheckPointPath,
    DivTrain,
    LatestFile,
    BasePath,
    LogsPath,
    ModelType,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = HomographyModel(mode=ModelType.lower()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
    )

    writer = SummaryWriter(LogsPath)

    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile + ".ckpt")
        StartEpoch = int("".join(c for c in LatestFile.split("a")[0] if c.isdigit()))
        model.load_state_dict(CheckPoint["model_state_dict"])
        optimizer.load_state_dict(CheckPoint["optimizer_state_dict"])
        print("Loaded latest checkpoint with the name " + LatestFile + "....")
        print("Loaded latest checkpoint with the name " + LatestFile + "....")
    else:
        StartEpoch = 0
        print("New model initialized....")

    for Epochs in tqdm(range(StartEpoch, NumEpochs)):
        iter_losses = []
        NumIterationsPerEpoch = int(NumTrainSamples / MiniBatchSize / DivTrain)
        for PerEpochCounter in tqdm(range(NumIterationsPerEpoch)):
            TrainBatch = GenerateBatch(
                BasePath, DirNameTrain, MiniBatchSize
            )

            # Get the loss from this batch
            model.train()
            LossThisBatch, _ = model.training_step(TrainBatch)

            optimizer.zero_grad()
            LossThisBatch.backward()
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Save checkpoint every some SaveCheckPoint's iterations
            if PerEpochCounter % SaveCheckPoint == 0:
                # Save the Model learnt in this epoch
                SaveName = (
                    CheckPointPath
                    + str(Epochs)
                    + "a"
                    + str(PerEpochCounter)
                    + "model.ckpt"
                )

                torch.save(
                    {
                        "epoch": Epochs,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": LossThisBatch,
                    },
                    SaveName,
                )
                print("\n" + SaveName + " Model Saved...")

            ValBatch = GenerateBatch(
                BasePath, DirNameVal, MiniBatchSize
            )
            result = model.validation_step(ValBatch)
            iter_losses.append(result["val_loss"].item())
            # Tensorboard
            writer.add_scalar(
                "LossEveryIter",
                result["val_loss"],
                Epochs * NumIterationsPerEpoch + PerEpochCounter,
            )
            # If you don't flush the tensorboard doesn't update until a lot of iterations!
            writer.flush()

        # Save model every epoch
        SaveName = CheckPointPath + str(Epochs) + "model.ckpt"
        torch.save(
            {
                "epoch": Epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": LossThisBatch,
            },
            SaveName,
        )
        print("\n" + SaveName + " Model Saved...")

        #Print avg loss per epoch
        avg_loss = sum(iter_losses) / len(iter_losses)
        print(f"Epoch {Epochs} - Avg. Loss: {avg_loss}")
        
        scheduler.step(avg_loss)


def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--BasePath",
        default="data/coco",
        help="Base path of images, Default:data/coco",
    )
    Parser.add_argument(
        "--DirNameTrain",
        default="Train",
        help="Name of train dir, Default:Train",
    )
    Parser.add_argument(
        "--DirNameVal",
        default="Val",
        help="Name of train dir, Default:Val",
    )
    Parser.add_argument(
        "--CheckPointPath",
        default="checkpoints/",
        help="Path to save Checkpoints, Default: checkpoints/",
    )

    Parser.add_argument(
        "--ModelType",
        default="supervised",
        help="Model type, Supervised or Unsupervised? Choose from supervised and unsupervised, Default:supervised",
    )
    Parser.add_argument(
        "--NumEpochs",
        type=int,
        default=50,
        help="Number of Epochs to Train for, Default:50",
    )
    Parser.add_argument(
        "--DivTrain",
        type=int,
        default=1,
        help="Factor to reduce Train data by per epoch, Default:1",
    )
    Parser.add_argument(
        "--MiniBatchSize",
        type=int,
        default=128,
        help="Size of the MiniBatch to use, Default:128",
    )
    Parser.add_argument(
        "--LoadCheckPoint",
        type=int,
        default=0,
        help="Load Model from latest Checkpoint from CheckPointsPath?, Default:0",
    )
    Parser.add_argument(
        "--LogsPath",
        default="outputs/logs/",
        help="Path to save Logs for Tensorboard, Default=outputs/logs/",
    )

    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    BasePath = Args.BasePath
    DirNameTrain = Args.DirNameTrain
    DirNameVal = Args.DirNameVal
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath + os.sep + Args.ModelType + os.sep
    LogsPath = Args.LogsPath
    ModelType = Args.ModelType.lower()

    if ModelType not in ["supervised", "unsupervised"]:
        raise ValueError(
            f"ModelType must be 'supervised' or 'unsupervised', got '{ModelType}'"
        )

    # Setup all needed parameters including file reading
    (
        _,
        SaveCheckPoint,
        ImageSize,
        NumTrainSamples,
        TrainCoordinates,
        NumClasses,
    ) = SetupAll(BasePath, CheckPointPath)

    # Find Latest Checkpoint File
    if LoadCheckPoint == 1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None

    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

    TrainOperation(
        DirNameTrain,
        DirNameVal,
        NumEpochs,
        NumTrainSamples,
        MiniBatchSize,
        SaveCheckPoint,
        CheckPointPath,
        DivTrain,
        LatestFile,
        BasePath,
        LogsPath,
        ModelType,
    )


if __name__ == "__main__":
    main()
