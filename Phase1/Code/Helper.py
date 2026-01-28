import numpy as np
import cv2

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
