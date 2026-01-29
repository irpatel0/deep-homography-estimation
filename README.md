# My AutoPano

## Phase 1:

This program takes in a sequence of images and stitches them into a single panoramic image. Images should have at least 30% of overlap for proper results.

### Requirements

Install dependencies:

```
pip install -r requirements.txt
```

### Usage:

Open the Phase1/Code directory and run the following command:

```
python Wrapper.py --imagesFolder [path_to_images]
```

Or run with additional arguments (use --help for info)
```
python Wrapper.py \
    --imagesFolder [path_to_images] 
    --NumFeatures [int] \
    --matchRatio [float, 0 to 1] \
    --RANSAC_iter [int] \
    --RANSAC_tau [int] \
    --minInliers [int]
```

The resulting panorama will be stored in Phase1\Results as mypano.png.

