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
import torch.nn.functional as F

# import kornia  # You can use this to get the transform and warp in this project

# Don't generate pyc codes
sys.dont_write_bytecode = True


class TensorDLT(nn.Module):
    """
    Solves for the 3x3 homography matrix H.
    """

    def forward(self, H4Pt, corners):
        """
        Args:
            H4Pt: [B, 8] - Predicted displacements for 4 corners (dx1,dy1,dx2,dy2,dx3,dy3,dx4,dy4)
            corners: [B, 4, 2] - Original corner positions in normalized coordinates

        Returns:
            H: [B, 3, 3] - Homography matrices
        """
        B = H4Pt.shape[0]

        # Extract x,y coordinates of the 4 corners
        x = corners[:, :, 0]
        y = corners[:, :, 1]

        # Compute displaced corner positions
        x_prime = x + H4Pt[:, 0::2]
        y_prime = y + H4Pt[:, 1::2]

        # Helper tensors
        zeros = torch.zeros_like(x)
        ones = torch.ones_like(x)

        # DLT equation matrix A
        A1 = torch.stack(
            [x, y, ones, zeros, zeros, zeros, -x * x_prime, -y * x_prime], dim=2
        )
        A2 = torch.stack(
            [zeros, zeros, zeros, x, y, ones, -x * y_prime, -y * y_prime], dim=2
        )

        A = torch.cat([A1, A2], dim=1)
        b = torch.cat([x_prime, y_prime], dim=1)

        # (A^T * A) * h = A^T * b
        AtA = torch.bmm(A.transpose(1, 2), A)
        Atb = torch.bmm(A.transpose(1, 2), b.unsqueeze(-1))

        # Add small regularization to prevent singular matrices during inversion
        reg = 1e-4 * torch.eye(8, device=A.device).unsqueeze(0)
        h = torch.linalg.solve(AtA + reg, Atb).squeeze(-1)

        # Append h9=1 (normalized so bottom right = 1)
        h = torch.cat([h, torch.ones(B, 1, device=H4Pt.device)], dim=1)
        H = h.view(B, 3, 3)

        return H


class SpatialTransformer(nn.Module):
    """
    Applies a homography transformation to warp an image patch.
    Uses inverse warping to avoid holes in the output.
    """

    def __init__(self):
        super().__init__()

    def forward(self, patch, H):
        """
        Args:
            patch: [B, C, H, W] - Input image patches
            H: [B, 3, 3] - Homography matrices

        Returns:
            warped: [B, C, H, W] - Warped patches
        """
        B, _, H_p, W_p = patch.shape

        # Create pixel coordinate grid [0, H-1] x [0, W-1] for output image
        yy, xx = torch.meshgrid(
            torch.linspace(0, H_p - 1, H_p, device=patch.device),
            torch.linspace(0, W_p - 1, W_p, device=patch.device),
            indexing="ij",
        )
        ones = torch.ones_like(xx)

        grid = torch.stack([xx, yy, ones], dim=-1)
        grid = grid.view(-1, 3).T
        grid = grid.unsqueeze(0).repeat(B, 1, 1)

        # Inverse warping
        H_inv = torch.inverse(H)
        coords = torch.bmm(H_inv, grid)
        coords = coords[:, :2, :] / (coords[:, 2:3, :] + 1e-8)  # normalize
        x_norm = 2 * coords[:, 0, :] / (W_p - 1) - 1
        y_norm = 2 * coords[:, 1, :] / (H_p - 1) - 1

        # Create sampling grid for grid_sample
        sample_grid = torch.stack([x_norm, y_norm], dim=-1)
        sample_grid = sample_grid.view(B, H_p, W_p, 2)

        # Sample from input patch using bilinear interpolation
        warped = F.grid_sample(
            patch,
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return warped


class HomoGraphyNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, do_pool):
        super(HomoGraphyNetBlock, self).__init__()

        self.do_pool = do_pool

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.batch1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.batch2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(2) if do_pool else nn.Identity()

    def forward(self, x):
        x = self.relu(self.batch1(self.conv1(x)))
        x = self.relu(self.batch2(self.conv2(x)))
        x = self.pool(x)
        return x


class Net(nn.Module):
    def __init__(self):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()

        # 128 x 128 x 2 -> 64 x 64 x 64
        self.hBlock1 = HomoGraphyNetBlock(in_channels=2, out_channels=64, do_pool=True)
        # 64 x 64 x 64 -> 32 x 32 x 64
        self.hBlock2 = HomoGraphyNetBlock(in_channels=64, out_channels=64, do_pool=True)
        # 32 x 32 x 64 -> 16 x 16 x 128
        self.hBlock3 = HomoGraphyNetBlock(
            in_channels=64, out_channels=128, do_pool=True
        )
        # 16 x 16 x 128 -> 16 x 16 x 128
        self.hBlock4 = HomoGraphyNetBlock(
            in_channels=128, out_channels=128, do_pool=False
        )

        # 32768 -> 512
        self.fc1 = nn.Linear(32768, 1028)

        self.relu = nn.ReLU()
        # 512 -> 8
        self.fc2 = nn.Linear(1028, 8)

    def forward(self, patch_a, patch_b):
        """
        Args:
            patch_a: [B, 1, H, W] - First patch (reference)
            patch_b: [B, 1, H, W] - Second patch (warped version)

        Returns:
            H4Pt: [B, 8] - Predicted 4-point homography displacements
        """
        x = torch.cat([patch_a, patch_b], dim=1)
        x = self.hBlock1(x)
        x = self.hBlock2(x)
        x = self.hBlock3(x)
        x = self.hBlock4(x)

        x = torch.flatten(x, 1)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class HomographyModel(nn.Module):
    def __init__(self, mode="supervised"):
        super(HomographyModel, self).__init__()
        self.mode = mode.lower()
        assert self.mode in [
            "supervised",
            "unsupervised",
        ], f"Mode must be 'supervised' or 'unsupervised', got '{self.mode}'"
        self.model = Net()
        self.stn = SpatialTransformer()
        self.dlt = TensorDLT()

    def forward(self, a, b):
        return self.model(a, b)

    def LossFn(self, H4Pt_pred, patch_a, patch_b, corners, H4Pt_gt=None):
        if self.mode == "unsupervised":

            # Limits extreme predictions to prevent numerical instability in DLT
            H4Pt_pixels = torch.tanh(H4Pt_pred) * 32.0

            # Convert normalized corners to pixel coordinates (assuming 128x128 patches)
            corners_pixels = corners * 127.0

            H_pred = self.dlt(H4Pt_pixels, corners_pixels)
            patch_a_warped = self.stn(patch_a, H_pred)

            loss = F.l1_loss(patch_a_warped, patch_b)
        elif self.mode == "supervised":
            patch_a_warped = None
            loss = F.mse_loss(H4Pt_pred, H4Pt_gt)
        return loss, patch_a_warped

    def training_step(self, batch):
        patch_a, patch_b, H4Pt_gt, corners = batch
        H4Pt_pred = self.model(patch_a, patch_b)
        loss, warped_a = self.LossFn(H4Pt_pred, patch_a, patch_b, corners, H4Pt_gt)
        return loss, warped_a

    def validation_step(self, batch):
        patch_a, patch_b, H4Pt_gt, corners = batch
        H4Pt_pred = self.model(patch_a, patch_b)
        loss, _ = self.LossFn(H4Pt_pred, patch_a, patch_b, corners, H4Pt_gt)
        return {"val_loss": loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        logs = {"val_loss": avg_loss}
        return {"avg_val_loss": avg_loss, "log": logs}
