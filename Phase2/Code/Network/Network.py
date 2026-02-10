"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

import torch.nn as nn
import sys
import torch
import numpy as np
import torch.nn.functional as F

#import kornia  # You can use this to get the transform and warp in this project

# Don't generate pyc codes
sys.dont_write_bytecode = True


def LossFn(pred_H4Pt, truth_H4Pt):
    ###############################################
    # Fill your loss function of choice here!
    ###############################################

    ###############################################
    # You can use kornia to get the transform and warp in this project
    # Bonus if you implement it yourself
    ###############################################

    loss = 0.5 * torch.sum((pred_H4Pt - truth_H4Pt)**2, dim=1).mean()
    return loss


class HomographyModel(nn.Module):
    def __init__(self):
        super(HomographyModel, self).__init__()
        self.model = Net()

    def forward(self, a, b):
        return self.model(a, b)

    def training_step(self, batch):
        patch_a, patch_b, H4pt = batch
        pred_H4pt = self.model(patch_a, patch_b)
        loss = LossFn(pred_H4pt, H4pt)
        return loss

    def validation_step(self, batch):
        patch_a, patch_b, H4pt = batch
        pred_H4pt = self.model(patch_a, patch_b)
        loss = LossFn(pred_H4pt, H4pt)
        return {"val_loss": loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        logs = {"val_loss": avg_loss}
        return {"avg_val_loss": avg_loss, "log": logs}
    
class HomoGraphyNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, do_pool):
        super(HomoGraphyNetBlock, self).__init__()

        self.do_pool = do_pool

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batch1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batch2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU()

        if(do_pool):
            self.maxPool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.relu1(self.batch1(self.conv1(x)))
        out = self.relu2(self.batch2(self.conv2(out)))
        if(self.do_pool):
            out = self.maxPool(out)

        return out


class Net(nn.Module):
    def __init__(self):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()
        #############################
        # Fill your network initialization of choice here!
        #############################

        #128 x 128 x 2 -> 64 x 64 x 64
        self.hBlock1 = HomoGraphyNetBlock(in_channels=2, out_channels=64, do_pool=True)
        #64 x 64 x 64 -> 32 x 32 x 64
        self.hBlock2 = HomoGraphyNetBlock(in_channels=64, out_channels=64, do_pool=True)
        #32 x 32 x 64 -> 16 x 16 x 128
        self.hBlock3 = HomoGraphyNetBlock(in_channels=64, out_channels=128, do_pool=True)
        #16 x 16 x 128 -> 16 x 16 x 128
        self.hBlock4 = HomoGraphyNetBlock(in_channels=128, out_channels=128, do_pool=False)

        # self.dropout1 = nn.Dropout2d(p=0.5)
        # self.dropout2 = nn.Dropout(p=0.5)

        #8,192 -> 1024
        self.fc1 = nn.Linear(32768, 1024)
        self.relu1 = nn.ReLU()
        #1024 -> 8
        self.fc2 = nn.Linear(1024, 8)


        #############################
        # You will need to change the input size and output
        # size for your Spatial transformer network layer!
        #############################
        # Spatial transformer localization-network
        self.localization = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
        )

        # Regressor for the 3 * 2 affine matrix
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 3 * 3, 32), nn.ReLU(True), nn.Linear(32, 3 * 2)
        )

        # Initialize the weights/bias with identity transformation
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    #############################
    # You will need to change the input size and output
    # size for your Spatial transformer network layer!
    #############################
    def stn(self, x):
        "Spatial transformer network forward function"
        xs = self.localization(x)
        xs = xs.view(-1, 10 * 3 * 3)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(theta, x.size())
        x = F.grid_sample(x, grid)

        return x

    def forward(self, xa, xb):
        """
        Input:
        xa is a MiniBatch of the image a
        xb is a MiniBatch of the image b
        Outputs:
        out - output of the network
        """
        x = torch.cat([xa, xb], dim=1)
        out = self.hBlock1(x)
        out = self.hBlock2(out)
        out = self.hBlock3(out)
        out = self.hBlock4(out)
        # out = self.dropout1(out)
        out = torch.flatten(out, start_dim=1)
        out = self.relu1(self.fc1(out))
        # out = self.dropout2(out)
        out = self.fc2(out)
        
        return out
