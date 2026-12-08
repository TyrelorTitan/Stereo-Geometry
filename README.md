This is just a fun project to try to take two USB cameras and use them to build a 3D model of an object.

I don't do a lot with 3D imaging, so I wanted to get more experience with it. I worked out an algorithm to do this that I'm trying, which goes roughly as follows (subject to change):

1) Online geometric camera calibration via a Fisher information approach, where the information from each frame is computed and used to determine whether the frame should be used in calibration. 
The user can then move a checkerboard around the scene and the system will determine which frames form a complete usable set. This will be used for both intrinsic and extrinsic calibration.
2) After geometric calibration is complete, each camera will read in roughly (within 1 frame) simultaneous imagery. The user will select an object in the scene, which will be segmented by some method 
(TBD depending on speed, but I'm currently considering a SAM-like network or a graph cuts method).
3) Keypoints on the object, or rather the segmented region, will be identified (likely via a fast feature transform like ORB).
4) The keypoint locations will be used to transform the segmentation region to a canonical scale and pose.
5) Assign each keypoint an EKF. The keypoint estimates will be used to compute the map to the target's stationary canonical frame.
6) Save a stereo pair and the corresponding map when we start, and also each time we lose measurements on some number of keypoints after they move to the mask's edge (i.e. they go out of view).
The goal of this being to save a stereo pair whenever we have a sufficiently new view of the object.
7) Once we have at least one stereo pair, we start running a Gaussian splat optimizer on a separate thread to try to fit splats to all the data we've accumulated so far, initialized from a standard disparity-based starting point.
We do this to be efficient with time, so that as the object is moving and we're collecting data, we're simultaneously trying to figure out a 3D model that fits the data.

This has a lot of moving parts, so as this gets built out, things may change as I get a feel for the speed of different algorithms. The main goal of this is just to get experience working with 3D geometry, practice using 
information theory for online decision making, and play a little with Gaussian splatting.
