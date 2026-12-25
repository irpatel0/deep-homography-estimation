import os
import numpy as np
import cv2
import skimage.feature as skf


max_pertubation_pxl = 16
max_translation_pxl = 16
buffer = max_pertubation_pxl + max_translation_pxl
patch_size_pxl = 128


def generatePatchAndDeltaCoords(imgDir):

    img = cv2.cvtColor(cv2.imread(imgDir), cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (320, 240))
    H, W = img.shape

    CA_tl = (
        np.random.randint(buffer, W - (buffer + patch_size_pxl)),
        np.random.randint(buffer, H - (buffer + patch_size_pxl)),
    )

    # Start by making a square patch of size patch_size_pxl at the top left
    CA = np.array(
        [
            [0, 0],
            [patch_size_pxl, 0],
            [0, patch_size_pxl],
            [patch_size_pxl, patch_size_pxl],
        ]
    )

    # Translate everything according to where the top left corner should be
    CA = CA + CA_tl

    # Get a random pertubation for each pixel
    pertubations = np.random.randint(
        -max_pertubation_pxl, max_pertubation_pxl + 1, (4, 2)
    )

    # Get a random translation that is consistent for each pixel
    translation = np.random.randint(
        -max_translation_pxl, max_translation_pxl + 1, (1, 2)
    )

    # CA and CB are the same size; translation gets broadcasted
    CB = CA + pertubations + translation

    H_AB = cv2.getPerspectiveTransform(CA.astype(np.float32), CB.astype(np.float32))
    H_BA = np.linalg.inv(H_AB)

    warped_img = cv2.warpPerspective(img, H_BA, (W, H))

    P_a = img[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    P_b = warped_img[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    P_a = P_a.astype(np.float32)
    P_b = P_b.astype(np.float32)

    H_4Pt = (np.ravel(CB - CA)).astype(np.float32)

    return P_a, P_b, H_4Pt, CA.astype(np.float32)


def createFeatureVectors(img, numFeatures):
    greyscale_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # cornerHarris() returns a map of the corner score at each pixel
    cornerHarris = cv2.cornerHarris(greyscale_img, 2, 5, 0.05)

    # ANMS is basically taking each pixel and finding out how far away is the next pixel with a better score
    # Then we can sort those pixels by the distance and keep the top k pixels
    # This means that we get a good distribution of corner coordinates

    # Only take a pixel if it is the highest intensity within the surrounding 5 pixels
    # AND the pixel intensity is greater than threshold
    # Returns a list of local max coords (row, col)
    local_maxes = skf.peak_local_max(cornerHarris, min_distance=5, threshold_abs=0.001)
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

    """
    Feature Descriptors
    """

    vector_coords = []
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

    return vector_coords


def extractPatches(baseImg, newImg, vecCoordSrc, vecCoordDest):
    smallestSSD = float("inf")
    bestMatch = None
    idx_src = 0
    for itemA in vecCoordSrc:
        A = np.asarray(itemA[0])
        idx_dest = 0
        # compare it to every other vector
        for itemB in vecCoordDest:
            B = np.asarray(itemB[0])
            # compute the sum of square differences between the vectors
            ssd = np.sum(np.square(A - B))
            if ssd < smallestSSD:
                smallestSSD = ssd
                bestMatch = (idx_src, idx_dest)
            idx_dest += 1
        idx_src += 1

    baseImg = cv2.cvtColor(baseImg, cv2.COLOR_BGR2GRAY)
    newImg = cv2.cvtColor(newImg, cv2.COLOR_BGR2GRAY)

    baseImg_patch = baseImg[
        vecCoordSrc[bestMatch[0]][1][0] - 64 : vecCoordSrc[bestMatch[0]][1][0] + 65,
        vecCoordSrc[bestMatch[0]][1][1] - 64 : vecCoordSrc[bestMatch[0]][1][1] + 65,
    ]

    newImg_patch = newImg[
        vecCoordDest[bestMatch[1]][1][0] - 64 : vecCoordDest[bestMatch[1]][1][0] + 65,
        vecCoordDest[bestMatch[1]][1][1] - 64 : vecCoordDest[bestMatch[1]][1][1] + 65,
    ]

    os.makedirs("outputs/deep", exist_ok=True)
    cv2.imwrite("outputs/deep/baseImg_patch.png", baseImg_patch)
    cv2.imwrite("outputs/deep/newImg_patch.png", newImg_patch)

    return baseImg_patch, newImg_patch


def computeHomography(DestPoints):

    SourcePoints = np.array(
        [
            [0, 0],
            [patch_size_pxl - 1, 0],
            [0, patch_size_pxl - 1],
            [patch_size_pxl - 1, patch_size_pxl - 1],
        ]
    )

    DestPoints = DestPoints.reshape(4, 2)
    DestPoints = SourcePoints + DestPoints

    # We want Ah = 0
    # Each match gives us 2 equations so we stack them to get 8 equations with 9 total unknowns (for the 3x3 H)
    A = []

    for (a_x, a_y), (b_x, b_y) in zip(SourcePoints, DestPoints):
        A.append([a_x, a_y, 1, 0, 0, 0, -a_x * b_x, -a_y * b_x, -b_x])
        A.append([0, 0, 0, a_x, a_y, 1, -a_x * b_y, -a_y * b_y, -b_y])

    # We then perform SVD on our equations
    # The last vector of Vh is the one that makes Ah the closest to 0
    U, S, Vh = np.linalg.svd(np.asarray(A))
    H = Vh[-1].reshape(3, 3)
    H = H / H[2, 2]

    return H


def warpAndBlendImages(baseImg, newImg, H):
    heightA, widthA = baseImg.shape[:2]
    heightB, widthB = newImg.shape[:2]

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
    panorama = cv2.warpPerspective(baseImg, T @ H, (xmax - xmin, ymax - ymin))

    # Paste imgB into panorama
    panoB = np.zeros_like(panorama)
    panoB[ty : ty + heightB, tx : tx + widthB] = newImg

    # Create masks and blend images in overlapping region
    maskA = (panorama > 0).astype(np.float32)
    maskB = (panoB > 0).astype(np.float32)
    blended = panorama.astype(np.float32) + panoB.astype(np.float32)
    mask = maskA + maskB
    mask[mask == 0] = 1  # avoid division by zero
    blended /= mask
    blended = blended.astype(np.uint8)

    return blended
