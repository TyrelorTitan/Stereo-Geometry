# This is a class file that contains common utilities for using cameras.

import cv2
import numpy as np
import itertools
import threading
from collections import deque
from datetime import datetime
import time

class Frame():
    """Class to hold a frame from the camera, along with relevant metadata.
    It will also contain some useful frame processing methods.
    """
    def __init__(self, frame: np.ndarray|None = None, timestamp: float|None = None):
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