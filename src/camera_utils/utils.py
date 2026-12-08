# This is a class file that contains common utilities for using cameras.
from re import PatternError

import cv2
import numpy as np
import itertools
import threading
from collections import deque
from datetime import datetime
import time

# Default checkerboard pattern dimensions for calibration.
PATTERN = (9, 6)

class Frame():
    """Class to hold a frame from the camera, along with relevant metadata.
    It will also contain some useful frame processing methods.
    """
    def __init__(self, frame: np.ndarray|None = None, timestamp: float|None = None):
        """

        Args:
            frame: (np.ndarray) The frame pulled off the camera.
            timestamp: (int) The timestamp of the frame.
        """
        self.frame = frame
        self.timestamp = timestamp
        # Convert timestamp to str for display.
        hours = int(timestamp // 3600)
        minutes = int((timestamp % 3600) // 60)
        seconds = int(timestamp % 60)
        milliseconds = int((timestamp % 1) * 1000)
        timestamp_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
        self.timestamp_str = timestamp_str

class Camera():
    """Basic camera class that stores useful information about the camera we are using.
    """
    id_iter = itertools.count()

    def __init__(self, cam_index: int):
        """Initialize the camera object and get the camera's width and height.

        Args:
            cam_index: (int) The cv2 index for the camera.
        """
        self.id = next(Camera.id_iter) # Give object unique id.
        self.cam_index = cam_index
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise Exception(f"Could not open camera {cam_index}.")
        # Make a deque to store camera frames.from
        self.most_recent_frames = deque(maxlen=5)
        # Get some camera parameters.
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Make a calibrator object.
        # TODO: Does this make more sense in CameraPair, or should I keep this here and just have a method there that
        #       does the joint calibration based on the single? Or a CalibratorPair object that handles that?
        self.calibrator = Calibrator()

    def capture(self):
        """Read off a frame from the camera and stores it in self.most_recent_frame.
        """
        ret, frame = self.cap.read()
        if not ret:
            raise Exception(f"Failed to grab frame from camera {self.cam_index}.")
        # Get timestamp.
        t = time.perf_counter()
        frame_with_timestamp = Frame(frame, t)
        # Store.
        self.most_recent_frames.append(frame_with_timestamp)

    def __del__(self):
        # Clean up by ending capture.
        self.cap.release()

class CameraPair():
    """Class to hold a pair of cameras that should be read-off simultaneously.
    This class also includes methods for parallel reading from each camera via multithreading.
    """
    def __init__(self, camera_1: Camera, camera_2: Camera):
        """

        Args:
             camera_1: (Camera) The left-hand camera.
             camera_2: (Camera) The right-hand camera.
        """
        self.camera_1 = camera_1
        self.camera_2 = camera_2

    def _start_threads(self):
        """Create one thread per camera that is in charge of reading off frames.
        """
        self.threads = []
        thread_1 = threading.Thread(target=self.camera_1.capture, args=())
        thread_1.start()
        self.threads.append(thread_1)
        thread_2 = threading.Thread(target=self.camera_2.capture, args=())
        thread_2.start()
        self.threads.append(thread_1)

    def parallel_capture(self):
        # Run threads
        self._start_threads()
        # Wait for the threads to stop.
        for thread in self.threads:
            thread.join()

class Calibrator():
    """Class to hold the methods and parameters associated with camera calibration. Each camera should have a
    Calibrator object in it to store these things.
    """
    def __init__(self, cam_size: tuple, pattern: tuple = PATTERN, m_per_square_side: float = 0.0254):
        """
        Args:
            cam_size: (tuple) The sidelengths of the camera imagery this Calibrator is associated with.
            pattern: (tuple) The number of squares in each row and column of the calibration board.
            m_per_square_side: (float) The number of meters per side in each square of the calibration board.
        """
        self.pattern = pattern
        self.corner_std_dev = np.ones((2,2)) / 0.5
        self.cb_in_cb_coords = np.zeros((pattern[0]*pattern[1], 3))
        self.cb_in_cb_coords[:,:2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) \
                                         * m_per_square_side
        self.points_to_use = [] # List of checkerboard points we are going to use for calibration.

        # Fisher information
        self.I_total = np.zeros((6,6)) # The total information about the calibration params accumulated so far.
        self.I_prior = np.eye(6,6) # The prior uncertainty about the calibration parameter values.
        self.I_total += self.I_prior # Total is just the prior to begin with. This gets refined over time.

        # We use this intrinsic matrix as a starting point and update it as we go.
        self.K = np.array([[1, 0, cam_size[0]//2],
                           [0, 1, cam_size[1]//2],
                           [0, 0,        1      ]])
        self.distortion_coeffs = np.zeros((5,))

    def run_calibration_pass(self, frame: Frame):
        """Run a calibration pass with an input Frame object.

        Args:
            frame: (Frame) The frame we want to run the calibration on.
        """
        points = None
        if frame.frame is not None:
            points = self.detect_checkerboard(frame.frame)
        if points is None:
            return None

        new_info = self.compute_calibration_frame_information(points)

        new_info = self.compute_calibration_information_gain()

    def detect_checkerboard(self, frame: np.ndarray):
        """Detects a checkerboard pattern in the frame for calibration.

        Args:
            frame: (np.ndarray) The array we want to detect the checkerboard in.

        Returns:
            Nx2 matrix with the (row, col) coordinates of the corner locations, or None if detection failed.
        """
        ret, checkerboard = cv2.findChessboardCornersSB(
            frame,
            self.pattern,
            flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )
        return checkerboard.reshape(-1, 2) if ret else None

    def compute_calibration_frame_information(self, points: np.ndarray):
        """Computes Fisher information for a new frame from the standpoint of how much it shrinks the uncertainty
        of the calibration parameters.

        Args:
            points: (np.ndarray) The calibration checkerboard points for the frame.

        Returns:
            The 6x6 Fisher Information matrix over u and v for this frame.
        """
        # Solve PnP problem to get pose.
        ret, rodrigues_rot, translation = cv2.solvePnP(self.cb_in_cb_coords, points, self.K, self.distortion_coeffs,
                                                       flags=cv2.SOLVEPNP_ITERATIVE)
        pose = cv2.Rodrigues(rodrigues_rot) # Convert from vector to rotation matrix.
        pose = np.hstack((pose, translation))
        if not ret:
            return None
        # Get param and pose Jacobians
        jac_params = self._get_Jacobian_of_corners_wrt_params(points, pose)
        jac_pose = self._get_Jacobian_of_corners_wrt_pose(points, pose)

        # We don't want information explainable by pose changes.
        q_pose, _ = np.linalg.qr(jac_pose)
        jac_params_with_pose_removed = jac_params - q_pose @ q_pose.T @ jac_params

        # Compute information
        info_params = jac_params_with_pose_removed.T @ np.linalg.inv(self.corner_std_dev) @ jac_params_with_pose_removed

        return info_params

    def compute_calibration_information_gain(self, new_info: np.ndarray):
        """We use the log(det(.)) approach rather than the trace approach, since we want to minimize error in all
        directions.

        Args:
            new_info: (np.ndarray) The 6x6 Fisher information matrix for the new frame.

        Returns:
            The information gain obtained by adding this new frame into the calibration.
        """
        return 0.5 * (np.log(np.linalg.det(self.I_total + new_info)) - np.log(np.linalg.det(self.I_total)))

    def check_if_calibration_frame_is_informative(self, info_frame: np.ndarray):
        """Checks whether the latest frame should be added to the calibration set based on the frames we already have.
        We do this by checking the information gain and comparing it to a minimum gain gate.
        """
    pass

    def _get_Jacobian_of_corners_wrt_params(self, points: np.ndarray, pose: np.ndarray):
        """Computes Jacobian of the corner locations with respect to the calibration parameters. We want this
        because the information in the scene is computed as I=(J^T)(J)/noise. This is used with the information about
        calibration parameters with respect to pose, which is given as Iparams = Iparams - proj_Ipose(Iparams).

        We have 6 calibration parameters that we care about: fx, fy, cx, cy, k1, k2.
        We have 2 camera coordinates: u, v.
        So we compute the 12 Jacobian components and assemble them into the full matrix.

        Args:
            points: (np.ndarray) The calibration checkerboard points for the frame.
            pose: (np.ndarray) 3x4 matrix describing [rotation; translation] in XYZ.
        """
        # Pull some parameters for ease of reference.
        fx, fy = self.K[0.0], self.K[1,1]
        k1, k2 = self.distortion_coeffs[0], self.distortion_coeffs[1]
        # Convert corners from CB coordinates to camera coordinates
        cb_in_camera_coords = self.cb_in_cb_coords[0] @ pose[:2, :2].T + pose[:, 3]
        xc, yc, zc = cb_in_camera_coords[:, 0], cb_in_camera_coords[:, 1], cb_in_camera_coords[:, 2]
        xn, yn = xc/zc, yc/zc
        # Apply distortion model.
        r2 = xn**2 + yn**2
        xd, yd = xn*(1 + k1*r2 + k2*(r2**2)), yn*(1 + k1*r2 + k2*(r2**2))
        # # Apply pinhole lens model.
        # u, v = fx*xd + cx, fy*yd + cy

        # Now use this to compute Jacobian components.
        du_dfx, du_dfy, dv_dfx, dv_dfy = xd, 0, 0, yd
        du_dcx, du_dcy, dv_dcx, dv_dcy = 1, 0, 0, 1
        du_dk1, dv_dk1 = fx*xn*r2, fy*yn*r2
        du_dk2, dv_dk2 = fx*xn*(r2**2), fy*yn*(r2**2)

        # Construct the Jacobian.
        jac_params = np.array([[du_dfx, du_dfy, du_dcx, du_dcy, du_dk1, du_dk2],
                               [dv_dfx, dv_dfy, dv_dcx, dv_dcy, dv_dk1, dv_dk2]])

        return jac_params

    def _get_Jacobian_of_corners_wrt_pose(self, points: np.ndarray, pose: np.ndarray):
        """Computes Jacobian of the corner locations with respect to the pose. This is used with the information about
        calibration parameters with respect to pose, which is given as Iparams = Iparams - proj_Ipose(Iparams).

        We have 6 pose parameters: 3 from the Rodrigues rotation vector and 3 from the translation.
        We have 2 camera coordinates: u, v.
        So we compute the 12 Jacobian coordinates and assemble them into the full matrix.

        Args:
            points: (np.ndarray) The calibration checkerboard points for the frame.
            pose: (np.ndarray) 3x4 matrix describing [rotation; translation] in XYZ.
        """
        # Pull some parameters for ease of reference.
        fx, fy = self.K[0.0], self.K[1,1]
        k1, k2 = self.distortion_coeffs[0], self.distortion_coeffs[1]
        # Convert corners from CB coordinates to camera coordinates
        rotation_matrix = pose[:2, :2]
        translation_vector = pose[:, 3]
        cb_rotated = self.cb_in_cb_coords[0] @ rotation_matrix.T
        cb_in_camera_coords = cb_rotated + translation_vector
        xc, yc, zc = cb_in_camera_coords[:, 0], cb_in_camera_coords[:, 1], cb_in_camera_coords[:, 2]
        xn, yn = xc/zc, yc/zc
        # Apply distortion model.
        r2 = xn**2 + yn**2
        s = 1 + k1*r2 + k2*(r2**2)
        q = k1 + 2*k2*r2
        xd, yd = xn*s, yn*s
        # # Apply pinhole lens model.
        # u, v = fx*xd + cx, fy*yd + cy

        # Compute the translation Jacobian components.
        du_dtx, dv_dtx = fx*(s + 2*q*(xn**2))/zc, fy*(2*xn*yn*q)/zc
        du_dty, dv_dty = fx*(2*xn*yn*q)/zc, fy*(s + 2*q*(yn**2))/zc
        du_dtz, dv_dtz = fx*(-xn*s - 2*xn*q*r2)/zc, fy*(-yn*s + 2*yn*q*r2)/zc

        du_dt = np.array([du_dtx, du_dty, du_dtz])
        dv_dt = np.array([dv_dtx, dv_dty, dv_dtz])

        # Compute the rotation Jacobian components.
        # Using eqn. III.7 (result 2) from Gallego and Yezzi (2013), it can be shown that:
        #
        #                       du/dr = Cm @ (cb_rotated.cross(grad_u))
        #
        # Where Cm are the stacked vectors, one per direction, where each vector is read off from the components of the
        # skew-symmetric matrix in III.7 (call it C_i for direction i), such that dR/dr_i = C_i @ R. Note that for each
        # row Cm_i in Cm, for vector A, we have C_i @ A = Cm_i.cross(A).

        # First we need to compute grad(u) and grad(v).
        ds_dxc = 4*k1*xn + 4*k2*xn*r2
        ds_dyc = 4*k1*yn + 4*k2*yn*r2
        ds_dzc = (4*k1*r2 + 4*k2*(r2**2))/zc

        du_dxc = fx*(s/zc + xn*ds_dxc)
        du_dyc = fx*ds_dyc
        du_dzc = fx*xn*(ds_dzc - s)/zc
        dv_dxc = fy*ds_dxc
        dv_dyc = fy*(s/zc + yn*ds_dyc)
        dv_dzc = fy*yn*(ds_dzc - s)/zc

        grad_u = np.concatenate((du_dxc[None,:,:], du_dyc[None,:,:], du_dzc[None,:,:]), axis=0)
        grad_v = np.concatenate((dv_dxc[None,:,:], dv_dyc[None,:,:], dv_dzc[None,:,:]), axis=0)

        # Define a helper function for this next step.
        def make_skew_symmetric_matrix(v):
            """Turns a vector into a skew-symmetric matrix."""
            return np.array([[0, -v[2], v[1]],
                             [v[2], 0, -v[0]],
                             [-v[1], v[0], 0]])
        # Now we compute Cm.
        axis, angle = cv2.Rodrigues(rotation_matrix)
        rodrigues_vector = angle * axis
        r_cross = make_skew_symmetric_matrix(rodrigues_vector)
        cross_term_x = make_skew_symmetric_matrix(np.cross(rodrigues_vector, (np.eye(3) - rotation_matrix)[:,0]))
        cross_term_y = make_skew_symmetric_matrix(np.cross(rodrigues_vector, (np.eye(3) - rotation_matrix)[:,1]))
        cross_term_z = make_skew_symmetric_matrix(np.cross(rodrigues_vector, (np.eye(3) - rotation_matrix)[:,2]))

        C_x = (rodrigues_vector[0] * r_cross + cross_term_x) / angle
        C_y = (rodrigues_vector[1] * r_cross + cross_term_y) / angle
        C_z = (rodrigues_vector[2] * r_cross + cross_term_z) / angle

        Cm_x = np.array([C_x[2,1], C_x[0,2], C_x[1,0]])
        Cm_y = np.array([C_y[2,1], C_y[0,2], C_y[1,0]])
        Cm_z = np.array([C_z[2,1], C_z[0,2], C_z[1,0]])

        Cm = np.vstack((Cm_x, Cm_y, Cm_z))

        # Combine into the rotation Jacobian components.
        du_dr = Cm @ np.cross(cb_rotated, grad_u)
        dv_dr = Cm @ np.cross(cb_rotated, grad_v)

        # Assemble full pose Jacobian.
        J_pose = np.vstack((np.hstack((du_dr, du_dt)), np.hstack(dv_dr, dv_dt)))

        return J_pose

    def _compute_information_from_Jacobians(self, J_params, J_pose):
        """Computes the information content of the frame given the Jacobians of the corner locations with respect to the
        calibration parameters and with respect to the board pose.

        Args:
            J_params: Jacobian of the corner locations with respect to the calibration parameters.
            J_pose: Jacobian of the corner locations with respect to the board pose.

        Returns:
            Information content of the board given existing calibration images.
        """
        pass