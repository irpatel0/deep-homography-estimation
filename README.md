# Deep Homography Estimation

Phase 1 of this project involves developing a program that stitches multiple images into a single panoramic image using a traditional approach. Phase 2 uses a deep learning approach to estimate homographies between images using both a supervised and unsupervised approach.

| [Test Set 1](assets/panorama-testset1.png) | [Test Set 2](assets/panorama-testset2.png) | [Test Set 3](assets/panorama-testset3.png) |
| :---: | :---: | :---: |
| ![Museum entrance and steps](assets/panorama-testset1.png) | ![Mountain and surrounding forest](assets/panorama-testset2.png) | ![Laboratory with a robotic arm](assets/panorama-testset3.png) |

*Panoramas obtained using the traditional approach.*

## Results

The supervised and unsupervised models obtained mean corner endpoint errors (EPEs) of **3.99 and 5.07 pixels**, respectively, on the test set. EPE refers to the average L2 error between all four points across all images in a set. For the identity homography, the predicted displacement of each corner is zero.

| Approach | Training EPE (px) | Validation EPE (px) | Test EPE (px) | Reduction in test EPE relative to identity |
| :--- | ---: | ---: | ---: | ---: |
| Identity | 17.1886 | 17.2331 | 17.2331 | — |
| Supervised | 4.0149 | 3.9632 | **3.9946** | 76.82% |
| Unsupervised | 5.0378 | 5.0533 | 5.0733 | 70.56% |

These results were obtained using synthetically generated image pairs. Although the supervised approach obtained the lowest EPE, errors were still apparent when stitching multiple images of Unity Hall. For example, the windows of the building appeared in several locations in the final panorama.

## Phase 1. Traditional Approach

The task of this phase is to develop a program that can combine two or more images with approximately 30-50% overlapping features into a single panoramic image.

1. Locating corners using Harris corner detection.
2. Equally distributing corners with Adaptive Non-Maximal Suppression (ANMS).
3. Creating a feature descriptor for each corner.
4. Matching features between a pair of images.
5. Performing RANSAC to remove outliers from feature matching and estimate the homography between the images.
6. Blending the pair of images together.
7. Repeating steps 4-6 for each pair of images to produce a final panorama.

The final panorama is constructed by warping an image onto another using the calculated homography to translate points. To handle image overlaps, a weighted averaging approach is applied at image boundaries to blend the images.

Additional outputs are shown for [Test Set 4](assets/panorama-testset4.png), [Test Set 5](assets/panorama-testset5.png), [Test Set 6](assets/panorama-testset6.png), and [Test Set 7](assets/panorama-testset7.png).

## Phase 2. Deep Learning Approach

The task in this phase is to use a Convolutional Neural Network (HomographyNet) to estimate the homography between two images. The HomographyNet model is trained using a supervised and an unsupervised approach, and the results of each are compared.

### Data Generation

Obtaining an exact homography from two images is tricky because the camera’s motion in 3D space must be known. A better approach would be to synthetically generate data, which would make it possible to obtain an exact homography. The data is generated from a subset of images from the MSCOCO dataset, which contains a variety of objects across various scenes.

To ensure that a patch could be extracted from the image, the image is resized to 320x240. After a patch is extracted, a random perturbation between [−ρ, ρ] is applied to each of the corners, and a fixed random translation between [−t, t] is applied to all 4 corners. For this implementation, ρ = 16 and t = 16. The image is then warped and a second patch is extracted at the original location. The result of this process is two patches with a ground-truth homography between them.

### HomographyNet

The two 128x128 grayscale patches are stacked and passed to HomographyNet. The network consists of four blocks, each containing two 3x3 convolutional layers followed by a max pooling layer. The output is then passed through two fully connected layers with 512 and 8 outputs, respectively. The 8 outputs correspond to the x and y displacements of the four corners.

### Supervised Approach

The ground-truth corner displacements are divided by 32. The loss function used is the mean squared error between the predicted and ground-truth displacements. To obtain the displacements in pixels, the predictions are multiplied by 32.

### Unsupervised Approach

In our unsupervised approach, the network also predicts the four-point corner offsets $\tilde{H}_{4Pt}$. These predicted offsets are converted into a homography matrix $\tilde{H}$ using the Direct Linear Transform (DLT) algorithm.

The estimated homography is then used to warp the source patch to align with the target patch. This warping is performed using a differentiable Spatial Transformer Layer with bilinear interpolation, allowing the gradients to propagate during training.

Unlike the supervised approach, this method does not require ground-truth corner offsets. Instead, the network learns to estimate homographies by minimizing the photometric error between the warped source patch and the target patch. Only pixels that fall within the source patch are used to compute this error. An additional penalty is applied if less than half of the pixels fall within the patch.

### Panorama Stitching

To stitch a panorama, each image is resized to 320x240 pixels, which was the size used for training. A 128x128 patch is extracted from the center of both the current and following image and passed to HomographyNet for a predicted $H_{4Pt}$. The homography is then converted from patch coordinates to image coordinates. The middle image is used as the reference, and each image is warped once before blending.

### Limitations

There are several limitations to consider for both the supervised and unsupervised models. First, the network is trained on synthetic patches generated from MSCOCO images, which may limit its generalization to real-world images with varying lighting, motion blur, or complex textures. Second, the network operates on fixed-size 128x128 patches, so larger transformations or wide-angle images may not be estimated accurately without tiling or resizing, which can introduce artifacts. Additionally, small errors in homography estimation can propagate through the chained homographies, causing large image sets to warp dramatically and unstably. Finally, in the unsupervised approach, significant lighting changes or shadows can increase photometric loss because of the assumption of consistent brightness between image pairs, leading to less accurate homographies.

## Running the Project

Run the following commands from the root directory of the repository.

```bash
python -m pip install -r requirements.txt
```

### Traditional Approach

The seven sets of images are provided in [data/panoramas](data/panoramas). To stitch the images in the first set, run the following command.

```bash
python classical/stitch.py --imagesFolder data/panoramas/TestSet1
```

The final panorama is saved as `outputs/classical/mypano.png`.

### Deep Learning Approach

The MSCOCO images and trained models are not included in the repository. Place the individual `.jpg` images directly in the following directories. The number of images used for each set is shown below.

| Directory | Number of images |
| :--- | ---: |
| `data/coco/Train/` | 5,000 |
| `data/coco/Val/` | 1,000 |
| `data/coco/Test/` | 1,000 |

The image pairs are generated as the program runs. Using a different subset of MSCOCO images will yield different image pairs.

#### Training

```bash
python deep/train.py --ModelType supervised
python deep/train.py --ModelType unsupervised
```

By default, each model is trained for up to 20,000 steps with a batch size of 64. The model with the lowest validation loss is saved as `best.pt` in `checkpoints/supervised/` or `checkpoints/unsupervised/`, respectively.

#### Evaluation

```bash
python deep/evaluate.py --ModelType supervised
python deep/evaluate.py --ModelType unsupervised
```

The EPE for the training, validation, and testing datasets is shown.

#### Panorama Stitching

```bash
python deep/stitch.py --ModelType supervised --imagesFolder data/panoramas/unity_hall --skip 2
```

To use the unsupervised model, replace `supervised` with `unsupervised`. The other two image sets are `tower` and `trees`. By default, every other image is used. Each run saves the panorama as `outputs/deep/mypano.png`, replacing the previous output.

## Original Project Report

[Project 1: MyAutoPano](Report.pdf) was completed for RBE/CS549 at Worcester Polytechnic Institute. The original report describes the implementation and results at the time of submission.

Following the completion of the project, the corner coordinates and direction of the homography used for warping were corrected. Changes were also made to the network architecture, the photometric loss, and the method used to stitch multiple images. Both models were retrained and evaluated using the same set of image pairs for each approach. The results shown above were obtained using the updated implementation.
