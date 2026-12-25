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

import numpy as np
import cv2
import skimage.feature as skf
import matplotlib.pyplot as plt
import helper as Helper
import argparse
import os

# Add any python libraries here


def createFeatureVectors(img, numFeatures):
    """
    Read a set of images for Panorama stitching
    """

    greyscale_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    """
    Corner Detection
    Save Corner detection output as corners.png
    """

    corner_img = img.copy()
    # cornerHarris() returns a map of the corner score at each pixel
    cornerHarris = cv2.cornerHarris(greyscale_img, 2, 5, 0.05)

    # This is just for visualization;
    # marking a pixel red wherever the corner score is bigger than ratio * the greatest score on the map
    corner_img[cornerHarris > 0.0001 * cornerHarris.max()] = [0, 0, 255]
    cv2.imwrite("outputs/classical/corners.png", corner_img)

    """
    Perform ANMS: Adaptive Non-Maximal Suppression
    Save ANMS output as anms.png
    """
    # ANMS is basically taking each pixel and finding out how far away is the next pixel with a better score
    # Then we can sort those pixels by the distance and keep the top k pixels
    # This means that we get a good distribution of corner coordinates

    # Only take a pixel if it is the highest intensity within the surrounding 5 pixels
    # AND the pixel intensity is greater than threshold
    # Returns a list of local max coords (row, col)
    local_maxes = skf.peak_local_max(cornerHarris, min_distance=5, threshold_abs=0.0001)
    radii = []
    # For each pixel
    for coord1 in local_maxes:
        coord1_row, coord1_col = coord1
        r_i = float("inf")
        # compare against every other pixel
        for coord2_row, coord2_col in local_maxes:
            # If the corner score is greater then compute the euclidean dist
            if (
                cornerHarris[coord2_row][coord2_col]
                > cornerHarris[coord1_row][coord1_col]
            ):
                ED = (coord2_row - coord1_row) ** 2 + (coord2_col - coord1_col) ** 2
                # set r_i if the computed distance is lower
                if ED < r_i:
                    r_i = ED
        radii.append([r_i, coord1])
    # Sort every pixel by the distance and keep the top k coordinates
    sorted_radii = sorted(radii, key=lambda x: x[0], reverse=True)
    top_k = sorted_radii[:numFeatures]
    top_coords = [t[1] for t in top_k]

    anms_image = img.copy()
    for row, col in top_coords:
        cv2.circle(
            anms_image, center=(col, row), radius=2, color=(0, 0, 255), thickness=-1
        )

    cv2.imwrite("outputs/classical/anms.png", anms_image)

    """
    Feature Descriptors
    Save Feature Descriptor output as FD.png
    """

    vector_coords = []
    descriptors = []
    # Safety padding
    padded_img = cv2.copyMakeBorder(greyscale_img, 20, 20, 20, 20, cv2.BORDER_REFLECT)
    OFFSET = 40
    # for each pixel
    for row, col in top_coords:
        # Take a 41x41 patch cenetered at that pixel
        patch = padded_img[
            row - 20 + OFFSET : row + 21 + OFFSET, col - 20 + OFFSET : col + 21 + OFFSET
        ]
        # apply a blur -> downsample to 8x8 -> resize to 64 x 1
        blur_patch = cv2.GaussianBlur(patch, (0, 0), 1)
        downSample = cv2.resize(blur_patch, (8, 8))
        vector = downSample.flatten()
        # normalize the vector and add a tuple of (vector, coords) to the list
        normalized_vector = (vector - np.mean(vector)) / np.std(vector)
        vector_coords.append((normalized_vector, (row, col)))
        descriptors.append(normalized_vector)
    
    descriptors = np.array(descriptors)
    desc_min, desc_max = descriptors.min(), descriptors.max()
    descriptors_vis = (descriptors - desc_min) / (desc_max - desc_min)
    plt.figure(figsize=(12, 6))
    plt.imshow(descriptors_vis, cmap="gray", aspect="auto")
    plt.xlabel("Descriptor dimension")
    plt.ylabel("Feature index")
    plt.title("Feature Descriptors")
    plt.savefig("outputs/classical/FD.png")
    plt.close()

    return vector_coords


def getHomography(imgA, imgB, vecCoordA, vecCoordB, matchRatio, RANSAC_iter, RANSAC_tau):
    """
    Feature Matching
    Save Feature Matching output as matching.png
    """

    #Get all the matches from A -> B
    matchesAB = Helper.matchFeatures(vecCoordA, vecCoordB, matchRatio)

    #Get all the matches from B -> A
    matchesBA = Helper.matchFeatures(vecCoordB, vecCoordA, matchRatio)

    DMatches = []

    #Only use matches where both A->B and B->A were the same
    for match_ab in matchesAB:
        for match_ba in matchesBA:
            if match_ab.queryIdx == match_ba.trainIdx and match_ab.trainIdx == match_ba.queryIdx:
                DMatches.append(cv2.DMatch(match_ab.queryIdx, match_ab.trainIdx, match_ab.distance))
                break

    # Create keyPoint objects of each of the corner coordinates in each image
    keyPointsA = []
    for item in vecCoordA:
        row, col = item[1]
        keyPointsA.append(cv2.KeyPoint(float(col), float(row), 1))

    keyPointsB = []
    for item in vecCoordB:
        row, col = item[1]
        keyPointsB.append(cv2.KeyPoint(float(col), float(row), 1))

    # keyPoints A & B now have coordinates for all corners in images A & B, respectively
    # DMatches has the indices that match a keyPointA to a keyPointB
    matchedImg = cv2.drawMatches(
        imgA,
        keyPointsA,
        imgB,
        keyPointsB,
        DMatches,
        outImg=None,
        matchColor=(240, 207, 137),
        singlePointColor=(0, 0, 255),
    )
    cv2.imwrite("outputs/classical/matching.png", matchedImg)

    """
    Refine: RANSAC, Estimate Homography
    """

    if(len(DMatches) < 4):
        return None, False

    bestInliers = []
    for i in range(RANSAC_iter):
        random_idxs = np.random.choice(len(DMatches), size=4, replace=False)
        random_matches = [DMatches[i] for i in random_idxs]

        # Get a predicted H from 4 random matches
        sampleH = Helper.computeHomography(keyPointsA, keyPointsB, random_matches)
        # Get a list of inliers from that H
        sampleInliers = Helper.computeSSD(
            keyPointsA, keyPointsB, DMatches, RANSAC_tau, sampleH
        )

        # Store the inliers if it has the highest length
        if len(sampleInliers) > len(bestInliers):
            bestInliers = sampleInliers

    # Find a homography that matches with our inliers
    H = Helper.computeHomography(keyPointsA, keyPointsB, bestInliers)
    # Do a final check of inliers with our final H
    finalInliers = Helper.computeSSD(keyPointsA, keyPointsB, DMatches, RANSAC_tau, H)

    inlierMatchedImg = cv2.drawMatches(
        imgA,
        keyPointsA,
        imgB,
        keyPointsB,
        finalInliers,
        outImg=None,
        matchColor=(240, 207, 137),
        singlePointColor=(0, 0, 255),
    )
    cv2.imwrite("outputs/classical/inlierMatches.png", inlierMatchedImg)

    return H, finalInliers

def blend(imgA, imgB, H, finalInliers, minInliers):
    if(len(finalInliers) >= minInliers):

        """
        Image Warping + Blending
        Save Panorama output as mypano.png
        """
        heightA, widthA = imgA.shape[:2]
        heightB, widthB = imgB.shape[:2]

        # Corners of imgA and imgB
        cornersA = np.float32(
            [[0, 0], [widthA, 0], [widthA, heightA], [0, heightA]]
        ).reshape(-1, 1, 2)
        cornersB = np.float32(
            [[0, 0], [widthB, 0], [widthB, heightB], [0, heightB]]
        ).reshape(-1, 1, 2)

        # Warp corners of imgA using homography H
        warpedCornersA = cv2.perspectiveTransform(cornersA, H)

        # Combine all corners and find the bounding box for panorama
        allCorners = np.concatenate((warpedCornersA, cornersB), axis=0)
        xmin = np.floor(np.min(allCorners[:, 0, 0] - 0.5)).astype(int)
        ymin = np.floor(np.min(allCorners[:, 0, 1] - 0.5)).astype(int)
        xmax = np.ceil(np.max(allCorners[:, 0, 0] + 0.5)).astype(int)
        ymax = np.ceil(np.max(allCorners[:, 0, 1] + 0.5)).astype(int)

        # Translation to keep everything positive
        tx, ty = -xmin, -ymin
        T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])

        # Warp imgA into panorama space
        panorama = cv2.warpPerspective(imgA, T @ H, (xmax - xmin, ymax - ymin))

        # Paste imgB into panorama
        panoB = np.zeros_like(panorama)
        panoB[ty : ty + heightB, tx : tx + widthB] = imgB

        # Create masks and blend images in overlapping region
        maskA = (panorama > 0).astype(np.float32)
        maskB = (panoB > 0).astype(np.float32)
        blended = panorama.astype(np.float32) + panoB.astype(np.float32)
        mask = maskA + maskB
        mask[mask == 0] = 1  # avoid division by zero
        blended /= mask
        blended = blended.astype(np.uint8)

        cv2.imwrite("outputs/classical/mypano.png", blended)
        return blended, True
    else:
        return None, False


def main():
    # Add any Command Line arguments here
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--imagesFolder', default='data/panoramas/TestSet1/', help='Folder with .jpg images to stitch, Default:data/panoramas/TestSet1/')
    Parser.add_argument('--NumFeatures', default=200, help='Number of best features to extract from each image, Default:200')
    Parser.add_argument('--matchRatio', default=0.8, help='Threshold ratio for feature matching; lower -> stricter, Default:0.8')
    Parser.add_argument('--RANSAC_iter', default=200, help='Number of iterations for RANSAC, Default:200')
    Parser.add_argument('--RANSAC_tau', default=25, help='Threshold for RANSAC inliers, Default:25')
    Parser.add_argument('--minInliers', default=10, help='Number of inliers required to stitch images, Default:10')

    Args = Parser.parse_args()
    os.makedirs("outputs/classical", exist_ok=True)

    # for each image in a folder
    image_folder = Args.imagesFolder
    filenames = sorted([f for f in os.listdir(image_folder) if f.endswith(".jpg")])
    if not filenames:
        print("No images found")
        return

    images = [cv2.imread(os.path.join(image_folder, f)) for f in filenames]
    baseImg = images[0]

    baseToNew = True
    anyStitch = False
    for i in range(1, len(images), 1):
        newImg = images[i]
        vecCoordBase = createFeatureVectors(baseImg, Args.NumFeatures)
        vecCoordNew = createFeatureVectors(newImg, Args.NumFeatures)
        
        if(baseToNew):

            H, finalInliers = getHomography(
                baseImg,
                newImg,
                vecCoordBase,
                vecCoordNew,
                matchRatio=Args.matchRatio,
                RANSAC_iter=Args.RANSAC_iter,
                RANSAC_tau=Args.RANSAC_tau
            )
            stitched_img, success = blend(baseImg, newImg, H, finalInliers, Args.minInliers)

            if(success == True):
                baseImg = stitched_img
                baseToNew = False
                anyStitch = True
        else:
            H, finalInliers = getHomography(
                newImg,
                baseImg,
                vecCoordNew,
                vecCoordBase,
                matchRatio=Args.matchRatio,
                RANSAC_iter=Args.RANSAC_iter,
                RANSAC_tau=Args.RANSAC_tau,
            )
            stitched_img, success = blend(newImg, baseImg, H, finalInliers, Args.minInliers)

            if(success == True):
                baseImg = stitched_img
                baseToNew = True
                anyStitch = True
    
    if(anyStitch):
        print("Image Stitching Complete!")
    else:
        print("Image stitching failed. Ensure images have common features. Try increasing NumFeatures, matchRatio, RANSAC_iter, or/and RANSAC_tau. Or try decreasing minInliers")


if __name__ == "__main__":
    main()