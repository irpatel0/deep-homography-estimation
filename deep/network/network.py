import torch.nn as nn
import sys
import torch
import torch.nn.functional as F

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
            corners: [B, 4, 2] - Patch-local corner positions in pixels

        Returns:
            H: [B, 3, 3] - Homography matrices
        """
        B = H4Pt.shape[0]

        # Normalize both sets in the same frame before solving for H.
        corners = corners.float()
        center = corners.mean(dim=1, keepdim=True)
        scale = (corners - center).abs().amax(dim=(1, 2), keepdim=True)
        corners = (corners - center) / scale
        H4Pt = H4Pt.float() / scale.view(B, 1)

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

        h = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)

        # Append h9=1 (normalized so bottom right = 1)
        h = torch.cat([h, torch.ones(B, 1, device=H4Pt.device)], dim=1)
        H = h.view(B, 3, 3)

        # Undo the common coordinate normalization.
        T = torch.eye(3, device=A.device).repeat(B, 1, 1)
        T[:, :2, :2] /= scale
        T[:, :2, 2] = (-center / scale).squeeze(1)
        inv_T = torch.eye(3, device=A.device).repeat(B, 1, 1)
        inv_T[:, :2, :2] *= scale
        inv_T[:, :2, 2] = center.squeeze(1)
        # A horizon through the patch makes its sampling grid unbounded.
        depth = (corners * H[:, None, 2, :2]).sum(-1) + 1
        if not (depth > 1e-5).all():
            raise FloatingPointError("Degenerate homography in TensorDLT")
        return inv_T @ H @ T


class SpatialTransformer(nn.Module):
    """
    Applies a homography transformation to warp an image patch.
    H already maps output locations to input sampling coordinates.
    """

    def __init__(self):
        super().__init__()

    def forward(self, patch, H):
        """
        Args:
            patch: [B, C, H, W] - Input image patches
            H: [B, 3, 3] - Homography matrices

        Returns:
            Warped patches and normalized sampling grid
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

        coords = torch.bmm(H, grid)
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
        return warped, sample_grid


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
        # 16 x 16 x 128 -> 8 x 8 x 128
        self.hBlock4 = HomoGraphyNetBlock(
            in_channels=128, out_channels=128, do_pool=True
        )

        # 8192 -> 512
        self.fc1 = nn.Linear(8192, 512)

        self.relu = nn.ReLU()
        # 512 -> 8
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 8)
        nn.init.normal_(self.fc2.weight, std=1e-4)
        nn.init.zeros_(self.fc2.bias)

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
        x = self.fc2(self.dropout(x))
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

    def decode(self, prediction):
        """Convert raw network output to pixel offsets for all consumers."""
        prediction = prediction.float()
        if self.mode == "unsupervised":
            prediction = torch.tanh(prediction)
        return prediction * 32.0

    def LossFn(self, H4Pt_pred, patch_a, patch_b, corners, H4Pt_gt=None):
        if self.mode == "unsupervised":
            with torch.autocast(device_type=patch_a.device.type, enabled=False):
                H4Pt_pixels = self.decode(H4Pt_pred)
                H_pred = self.dlt(H4Pt_pixels, corners)
                patch_a_warped, grid = self.stn(patch_a.float(), H_pred)
                valid = (grid.abs() <= 1).all(dim=-1)
                error = (patch_a_warped - patch_b).abs().squeeze(1)
                count = valid.sum(dim=(1, 2))
                photo = (error * valid).sum(dim=(1, 2)) / count.clamp_min(1)
                # Discourage escaping the loss by discarding most of a patch.
                outside = F.relu(grid.abs() - 1).mean(dim=(1, 2, 3))
                low_overlap = count < 0.5 * valid.shape[1] * valid.shape[2]
                loss = (photo + low_overlap * (1.0 + outside)).mean()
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
