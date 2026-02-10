import numpy as np
import cv2
import skimage.feature as skf
import Helper
import torch
from Network.Network import HomographyModel
import os
import time
from TEMPHelper import createFeatureVectors, getHomography


max_pertubation_pxl = 16
max_translation_pxl = 16
buffer = max_pertubation_pxl + max_translation_pxl
patch_size_pxl = 128

def generatePatchAndDeltaCoords(imgDir):
    
    img = cv2.imread(imgDir)
    img = cv2.resize(img, (320, 240))
    gray_scale_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray_scale_image.shape

    CA_tl = (np.random.randint(buffer, W - (buffer + patch_size_pxl)), np.random.randint(buffer, H - (buffer + patch_size_pxl)))

    #Start by making a square patch of size patch_size_pxl at the top left  
    CA = np.array([
        [0, 0],
        [patch_size_pxl , 0],
        [0, patch_size_pxl],
        [patch_size_pxl, patch_size_pxl]
    ])

    #Translate everything according to where the top left corner should be
    CA = CA + CA_tl

    #Get a random pertubation for each pixel
    pertubations = np.random.randint(-max_pertubation_pxl, max_pertubation_pxl+1, (4,2))

    #Get a random translation that is consistent for each pixel
    translation = np.random.randint(-max_translation_pxl, max_translation_pxl+1, (1, 2))

    #CA and CB are the same size; translation gets broadcasted
    CB = CA + pertubations + translation

    H_AB = cv2.getPerspectiveTransform(CA.astype(np.float32), CB.astype(np.float32))
    H_BA = np.linalg.inv(H_AB)

    warped_img = cv2.warpPerspective(gray_scale_image, H_BA, (W, H))
    color_warped_img = cv2.warpPerspective(img, H_BA, (W, H))

    P_a = gray_scale_image[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    P_b = warped_img[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    P_a = P_a.astype(np.float32)
    P_b = P_b.astype(np.float32)

    H_4Pt = (np.ravel(CB - CA)).astype(np.float32)

    return img, color_warped_img, CA, CB, P_a, P_b, H_4Pt

def getH4Pt(patchA, patchB, model):
    """
	Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
	"""
    Pa_Batch = []
    Pb_Batch = []

    Pa_Batch.append(torch.from_numpy(patchA)[None, :, :].float() / 255.0)
    Pb_Batch.append(torch.from_numpy(patchB)[None, :, :].float() / 255.0)

    Pa = torch.stack(Pa_Batch)
    Pb = torch.stack(Pb_Batch)

    start = time.time()
    pred_H4Pt = model(Pa, Pb)
    end = time.time()
    print("Inference Time: ", end - start)
    pred_H4Pt = pred_H4Pt.detach().numpy()[0]

    return pred_H4Pt

def drawHomography(img, truth, predSupervised, predPhase1, name):

    copyImg = img.copy()

    p1 = (truth[0][0], truth[0][1])
    p2 = (truth[1][0], truth[1][1])
    p3 = (truth[2][0], truth[2][1])
    p4 = (truth[3][0], truth[3][1])

    cv2.line(copyImg, p1, p2, (0, 255, 0), 2)
    cv2.line(copyImg, p1, p3, (0, 255, 0), 2)
    cv2.line(copyImg, p2, p4, (0, 255, 0), 2)
    cv2.line(copyImg, p3, p4, (0, 255, 0), 2)

    q1 = (predSupervised[0][0], predSupervised[0][1])
    q2 = (predSupervised[1][0], predSupervised[1][1])
    q3 = (predSupervised[2][0], predSupervised[2][1])
    q4 = (predSupervised[3][0], predSupervised[3][1])

    cv2.line(copyImg, q1, q2, (0, 0, 255), 2)
    cv2.line(copyImg, q1, q3, (0, 0, 255), 2)
    cv2.line(copyImg, q2, q4, (0, 0, 255), 2)
    cv2.line(copyImg, q3, q4, (0, 0, 255), 2)

    r1 = (predPhase1[0][0], predPhase1[0][1])
    r2 = (predPhase1[1][0], predPhase1[1][1])
    r3 = (predPhase1[2][0], predPhase1[2][1])
    r4 = (predPhase1[3][0], predPhase1[3][1])

    cv2.line(copyImg, r1, r2, (255, 0, 0), 2)
    cv2.line(copyImg, r1, r3, (255, 0, 0), 2)
    cv2.line(copyImg, r2, r4, (255, 0, 0), 2)
    cv2.line(copyImg, r3, r4, (255, 0, 0), 2)

    cv2.imwrite(name + ".jpg", copyImg)

def createOverlay(imgPath, modelPath, saveName):
    img, warped_img, CA, CB, P_a, P_b, H_4Pt = generatePatchAndDeltaCoords(imgPath)

    #Phase 1
    H, _ = getHomography(img, 
                        warped_img, 
                        createFeatureVectors(img, 200), 
                        createFeatureVectors(warped_img, 200),
                        matchRatio=0.8, 
                        RANSAC_iter=200,
                        RANSAC_tau=25)
    
    CA_reshape = CA.reshape(-1, 1, 2).astype(np.float32)
    Phase1_pred = cv2.perspectiveTransform(CA_reshape, H)
    Phase1_pred = Phase1_pred.reshape(4, 2).astype(np.int32)
    Phase1_pred = np.round(Phase1_pred).astype(np.int32)

    model = HomographyModel()
    CheckPoint = torch.load(modelPath)
    model.load_state_dict(CheckPoint["model_state_dict"])

    supervised_pred_H4Pt = getH4Pt(P_a, P_b, model)
    supervised_pred_H4Pt = supervised_pred_H4Pt * 32.0
    supervised_pred_H4Pt = supervised_pred_H4Pt.reshape(4, 2)
    supervised_pred = CA + np.round(supervised_pred_H4Pt).astype(np.int32)

    drawHomography(img, CB, supervised_pred, Phase1_pred, saveName)





createOverlay(imgPath="Phase2/Data/Test/2.jpg", 
              modelPath="Phase2/Checkpoints/49model.ckpt", 
              saveName="overlay2")

createOverlay(imgPath="Phase2/Data/Test/8.jpg", 
              modelPath="Phase2/Checkpoints/49model.ckpt", 
              saveName="overlay8")

createOverlay(imgPath="Phase2/Data/Test/9.jpg", 
              modelPath="Phase2/Checkpoints/49model.ckpt", 
              saveName="overlay9")

createOverlay(imgPath="Phase2/Data/Test/13.jpg", 
              modelPath="Phase2/Checkpoints/49model.ckpt", 
              saveName="overlay13")



