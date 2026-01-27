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
import Helper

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
    #cornerHarris() returns a map of the corner score at each pixel
    cornerHarris = cv2.cornerHarris(greyscale_img, 2, 5, 0.05)

    #This is just for visualization;
    #marking a pixel red wherever the corner score is bigger than ratio * the greatest score on the map
    corner_img[cornerHarris>0.0001*cornerHarris.max()]=[0,0,255]
    cv2.imwrite('corners.png', corner_img)


    """
    Perform ANMS: Adaptive Non-Maximal Suppression
    Save ANMS output as anms.png
    """
    #ANMS is basically taking each pixel and finding out how far away is the next pixel with a better score
    #Then we can sort those pixels by the distance and keep the top k pixels
    #This means that we get a good distribution of corner coordinates 


    #Only take a pixel if it is the highest intensity within the surrounding 5 pixels
    #AND the pixel intensity is greater than threshold
    #Returns a list of local max coords (row, col)
    local_maxes = skf.peak_local_max(cornerHarris, min_distance=5, threshold_abs=0.0001)
    radii = []
    #For each pixel
    for coord1 in local_maxes:
        coord1_row, coord1_col = coord1
        r_i = float('inf')
        #compare against every other pixel
        for coord2_row, coord2_col in local_maxes:
            #If the corner score is greater then compute the euclidean dist
            if(cornerHarris[coord2_row][coord2_col] > cornerHarris[coord1_row][coord1_col]):
                ED = (coord2_row-coord1_row)**2 + (coord2_col-coord1_col)**2
                #set r_i if the computed distance is lower
                if(ED < r_i):
                    r_i = ED
        radii.append([r_i, coord1])
    #Sort every pixel by the distance and keep the top k coordinates
    sorted_radii = sorted(radii, key=lambda x : x[0], reverse=True)
    top_k = sorted_radii[:numFeatures]
    top_coords = [t[1] for t in top_k]

    anms_image = img.copy()
    for row, col in top_coords:
        cv2.circle(anms_image, center=(col, row), radius=2, color=(0, 0, 255), thickness=-1)

    cv2.imwrite('ANMS.png', anms_image)

    """
    Feature Descriptors
    Save Feature Descriptor output as FD.png
    """

    vector_coords = []
    #Safety padding
    padded_img = cv2.copyMakeBorder(greyscale_img, 20, 20, 20, 20, cv2.BORDER_REFLECT)
    OFFSET = 40
    #for each pixel
    for row, col in top_coords:
        #Take a 41x41 patch cenetered at that pixel
        patch = padded_img[row - 20 + OFFSET: row + 21 + OFFSET, col - 20 + OFFSET: col + 21 + OFFSET]
        #apply a blur -> downsample to 8x8 -> resize to 64 x 1
        blur_patch = cv2.GaussianBlur(patch, (0, 0), 1)
        downSample = cv2.resize(blur_patch, (8, 8))
        vector = downSample.flatten()
        #normalize the vector and add a tuple of (vector, coords) to the list
        normalized_vector = (vector - np.mean(vector)) / np.std(vector)
        vector_coords.append((normalized_vector, (row, col)))

    return vector_coords

def stitchImages(imgA, imgB, vecCoordA, vecCoordB, matchRatio, RANSAC_iter, RANSAC_tau):

    """
    Feature Matching
    Save Feature Matching output as matching.png
    """
    
    DMatches = []
    idx_a = 0
    #take each vector
    for itemA in vecCoordA:
        A = np.asarray(itemA[0])
        idx_b = 0
        potentialDMatches = []
        #compare it to every other vector
        for itemB in vecCoordB:
            B = np.asarray(itemB[0])
            #compute the sum of square differences between the vectors
            ssd = np.sum(np.square(A - B))
            #Create a DMatch object which pairs the two vectors with their score
            potentialDMatches.append(cv2.DMatch(idx_a, idx_b, ssd))
            idx_b += 1

        #Sort every pair of vectors by their ssd
        sorted_potentialDMatches = sorted(potentialDMatches, key=lambda x : x.distance)
        #If the ratio of lowest dist to second lowest dist is lower than some set ratio, then add it as a DMatch
        if (sorted_potentialDMatches[0].distance / sorted_potentialDMatches[1].distance < matchRatio):
            DMatches.append(sorted_potentialDMatches[0])
        idx_a += 1

    #Create keyPoint objects of each of the corner coordinates in each image
    keyPointsA = []
    for item in vecCoordA:
        row, col = item[1]
        keyPointsA.append(cv2.KeyPoint(float(col), float(row), 1))

    keyPointsB = []
    for item in vecCoordB:
        row, col = item[1]
        keyPointsB.append(cv2.KeyPoint(float(col), float(row), 1))

    
    #keyPoints A & B now have coordinates for all corners in images A & B, respectively
    #DMatches has the indices that match a keyPointA to a keyPointB
    matchedImg = cv2.drawMatches(imgA, keyPointsA, imgB, keyPointsB, DMatches, outImg=None, matchColor=(240, 207, 137), singlePointColor=(0, 0, 255))
    cv2.imwrite('matches.png', matchedImg)


    """
    Refine: RANSAC, Estimate Homography
    """
    #TODO rn we are using the cv function; switch to implementing it ourselves

    bestInliers = []
    for i in range(RANSAC_iter):
        random_idxs = np.random.randint(0, len(DMatches), 4)
        random_matches = [DMatches[i] for i in random_idxs]

        #Get a predicted H from 4 random matches
        sampleH = Helper.computeHomography(keyPointsA, keyPointsB, random_matches)
        #Get a list of inliers from that H
        sampleInliers = Helper.computeSSD(keyPointsA, keyPointsB, DMatches, RANSAC_tau, sampleH)

        #Store the inliers if it has the highest length
        if len(sampleInliers) > len(bestInliers):
            bestInliers = sampleInliers

    #Find a homography that matches with our inliers
    H = Helper.computeHomography(keyPointsA, keyPointsB, bestInliers)
    #Do a final check of inliers with our final H
    finalInliers = Helper.computeSSD(keyPointsA, keyPointsB, DMatches, RANSAC_tau, H)
    
    inlierMatchedImg = cv2.drawMatches(imgA, keyPointsA, imgB, keyPointsB, finalInliers, outImg=None, matchColor=(240, 207, 137), singlePointColor=(0, 0, 255))
    cv2.imwrite('inlierMatches.png', inlierMatchedImg)

    """
    Image Warping + Blending
    Save Panorama output as mypano.png
    """

    # height, width, depth = imgB.shape
    # warpedA = cv2.warpPerspective(imgA, H, (width, height))

    # cv2.imwrite('warped.png', warpedA)

def main():
    # Add any Command Line arguments here
    # Parser = argparse.ArgumentParser()
    # Parser.add_argument('--NumFeatures', default=100, help='Number of best features to extract from each image, Default:100')

    # Args = Parser.parse_args()
    # NumFeatures = Args.NumFeatures

    #for each image in a folder
    imgA = cv2.imread('Phase1/Data/Train/Set1/{}.jpg'.format(2))
    imgB = cv2.imread('Phase1/Data/Train/Set1/{}.jpg'.format(1))

    vecCoordA = createFeatureVectors(imgA, numFeatures=250)
    vecCoordB = createFeatureVectors(imgB, numFeatures=250)

    #lower matchRatio -> more strict
    #RANSAC Tau: 9-> 3 pixel allowance; 16 -> 4 pixel allowance; 25 -> 5 pixel allowance, etc.
    stitchImages(imgA, imgB, vecCoordA, vecCoordB, matchRatio=0.75, RANSAC_iter=10000, RANSAC_tau=100)


if __name__ == "__main__":
    main()
