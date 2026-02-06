import numpy as np
import cv2

max_pertubation_pxl = 24
max_translation_pxl = 24
buffer = max_pertubation_pxl + max_translation_pxl
patch_size_pxl = 128

def generatePatchAndDeltaCoords(imgDir):
    
    img = cv2.imread(imgDir)
    H, W, C = img.shape

    #Get a random point in the possible range for top left corner
    max_width = W - (buffer + patch_size_pxl)
    max_height = H - (buffer + patch_size_pxl)
    if(buffer >= max_width or buffer >= max_height):
        return None, None, None

    CA_tl = (np.random.randint(buffer, W - (buffer + patch_size_pxl)), np.random.randint(buffer, H - (buffer + patch_size_pxl)))

    #Start by making a square patch of size patch_size_pxl at the top left  
    CA = np.array([
        [0, 0],
        [patch_size_pxl, 0],
        [0, patch_size_pxl],
        [patch_size_pxl, patch_size_pxl]
    ])

    #Translate everything according to where the top left corner should be
    CA = CA + CA_tl

    #Get a random pertubation for each pixel
    pertubations = np.random.randint(-max_pertubation_pxl, max_pertubation_pxl, (4,2))

    #Get a random translation that is consistent for each pixel
    translation = np.random.randint(-max_translation_pxl, max_translation_pxl, (1, 2))

    #CA and CB are the same size; translation gets broadcasted
    CB = CA + pertubations + translation

    H_AB = cv2.getPerspectiveTransform(CA.astype(np.float32), CB.astype(np.float32))
    H_BA = np.linalg.inv(H_AB)

    warped_img = cv2.warpPerspective(img, H_BA, (W, H))

    P_a = img[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    P_b = warped_img[CA[0][1] : CA[3][1], CA[0][0] : CA[3][0]]
    H_4Pt = (np.ravel(CB - CA)).astype(np.float32)

    return P_a, P_b, H_4Pt