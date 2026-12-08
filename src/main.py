# This is the main call script for the multi-view geometry object model builder.
#
# To build up a model of the object of interest, we do the following.
#   1) Read in from two cameras simultaneously.
#   2) Segment out the object of interest (have user click on object in one frame to start the process).
#   3) Identify keypoints on the object.
#   4) In each frame, transform the object to align its scale and pose to a canonical one.
#   5) Give each keypoint and the object itself a Kalman filter, if they don't already have one.
#       - The keypoint trackers track relative position on the object.
#       - The object tracker tracks scale and pose.
#   6) As the object moves, we'll build up a model of all keypoints on the object.
#   7) Build a mesh between keypoints to fill in the gaps on the object.
#   8) At a certain point, we have a good model, so we can save it for visualization later.
#
# In this script, we display both one camera's view of the scene as well as the current object model.

import numpy as np
import cv2
from camera_utils.utils import Camera, CameraPair
import matplotlib.pyplot as plt
import time

if __name__ == '__main__':
    # Build camera pair.
    pair = CameraPair(Camera(0), Camera(1))

    time_differences = []
    count = 0
    while True:
        #### GEOM. CALIBRATE CAMERAS ####

        #### CAPTURE ####
        # Capture from camera.
        pair.parallel_capture()
        count += 1
        if count > 5:
            # Get frames with the closest timestamps.
            min_diff = float('inf')
            best_pair = None
            frame_1 = pair.camera_1.most_recent_frames[2] # Accept a small delay of 2 frames.
            for frame_2 in pair.camera_2.most_recent_frames:
                diff = abs(frame_1.timestamp - frame_2.timestamp)
                if diff < min_diff:
                    min_diff = diff
                    best_pair = (frame_1, frame_2, min_diff)
            if min_diff > 0.03:
                continue

            # Display
            cv2.imshow(f"Cam {pair.camera_1.cam_index}", best_pair[0].frame)
            cv2.imshow(f"Cam {pair.camera_2.cam_index}", best_pair[1].frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            #### SEGMENT ####

            #### GET KEYPOINTS ####

cv2.destroyAllWindows()