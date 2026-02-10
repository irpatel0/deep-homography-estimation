import numpy as np
import cv2
import skimage.feature as skf
import matplotlib.pyplot as plt
import argparse
import os

def matchFeatures(vecCoordSrc, vecCoordDest, matchRatio):
    matches = []
    idx_src = 0
    for itemA in vecCoordSrc:
        A = np.asarray(itemA[0])
        idx_dest = 0
        potentialDMatches = []
        # compare it to every other vector
        for itemB in vecCoordDest:
            B = np.asarray(itemB[0])
            # compute the sum of square differences between the vectors
            ssd = np.sum(np.square(A - B))
            # Create a DMatch object which pairs the two vectors with their score
            potentialDMatches.append(cv2.DMatch(idx_src, idx_dest, ssd))
            idx_dest += 1
        # Sort every pair of vectors by their ssd
        sorted_potentialDMatches = sorted(potentialDMatches, key=lambda x: x.distance)
        # If the ratio of lowest dist to second lowest dist is lower than some set ratio, then add it as a DMatch
        if (
            sorted_potentialDMatches[0].distance / sorted_potentialDMatches[1].distance
            < matchRatio
        ):
            matches.append(sorted_potentialDMatches[0])
        idx_src += 1
    return matches

def computeHomography(keyPointsA, keyPointsB, matches):
    # We want Ah = 0
    # Each match gives us 2 equations so we stack them to get 8 equations with 9 total unknowns (for the 3x3 H)
    A = []
    for match in matches:
        keyPointA = keyPointsA[match.queryIdx]
        keyPointB = keyPointsB[match.trainIdx]
        a_x, a_y = keyPointA.pt
        b_x, b_y = keyPointB.pt
        A.append([a_x, a_y, 1, 0, 0, 0, -a_x * b_x, -a_y * b_x, -b_x])
        A.append([0, 0, 0, a_x, a_y, 1, -a_x * b_y, -a_y * b_y, -b_y])

    # We then perform SVD on our equations
    # The last vector of Vh is the one that makes Ah the closest to 0
    U, S, Vh = np.linalg.svd(np.asarray(A))
    H = Vh[-1].reshape(3, 3)
    H = H / H[2, 2]

    return H


def computeSSD(keyPointsA, keyPointsB, DMatches, tau, H):
    inliers = []
    for match in DMatches:
        keyPointA = keyPointsA[match.queryIdx]
        keyPointB = keyPointsB[match.trainIdx]
        pt1 = [keyPointA.pt[0], keyPointA.pt[1], 1]
        pt2 = [keyPointB.pt[0], keyPointB.pt[1], 1]

        # Take our known point 2 and see how off it is (ssd) from the guessed point 2
        pt2_guess = np.dot(H, pt1)
        if pt2_guess[2] == 0:
            continue
        pt2_guess = pt2_guess / pt2_guess[2]
        ssd = np.sum((pt2_guess - pt2) ** 2)

        # If the ssd is within tau, consider it an inlier
        if ssd < tau:
            inliers.append(match)

    return inliers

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
    plt.close()

    return vector_coords


def getHomography(imgA, imgB, vecCoordA, vecCoordB, matchRatio, RANSAC_iter, RANSAC_tau):
    """
    Feature Matching
    Save Feature Matching output as matching.png
    """

    #Get all the matches from A -> B
    matchesAB = matchFeatures(vecCoordA, vecCoordB, matchRatio)

    #Get all the matches from B -> A
    matchesBA = matchFeatures(vecCoordB, vecCoordA, matchRatio)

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
        sampleH = computeHomography(keyPointsA, keyPointsB, random_matches)
        # Get a list of inliers from that H
        sampleInliers = computeSSD(
            keyPointsA, keyPointsB, DMatches, RANSAC_tau, sampleH
        )

        # Store the inliers if it has the highest length
        if len(sampleInliers) > len(bestInliers):
            bestInliers = sampleInliers

    # Find a homography that matches with our inliers
    H = computeHomography(keyPointsA, keyPointsB, bestInliers)
    # Do a final check of inliers with our final H
    finalInliers = computeSSD(keyPointsA, keyPointsB, DMatches, RANSAC_tau, H)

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

    return H, finalInliers

