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
            time_differences.append(best_pair[0].timestamp - best_pair[1].timestamp)
    time.sleep(1)
    time_differences_old = []
    while True: # OLD METHOD, NO HARD SYNC.
        # Capture from camera.
        pair.parallel_capture()
        # Display
        cv2.imshow(f"Cam {pair.camera_1.cam_index}", pair.camera_1.most_recent_frames[0].frame)
        cv2.imshow(f"Cam {pair.camera_2.cam_index}", pair.camera_2.most_recent_frames[0].frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time_differences_old.append(pair.camera_1.most_recent_frames[0].timestamp - pair.camera_2.most_recent_frames[0].timestamp)

    # Now we plot the time differences.
    bins = np.linspace(-0.1, 0.1, 100)
    plt.hist(time_differences, bins=bins, label="Improved")
    plt.hist(time_differences_old, bins=bins, label="Old")
    plt.legend()
    plt.show()
cv2.destroyAllWindows()