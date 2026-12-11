import cv2
import math
import numpy as np
import time
from pyapriltags import Detector
from picamera2 import Picamera2
from pymavlink import mavutil

MAV_CONN = "udpin:0.0.0.0:14550"

master = mavutil.mavlink_connection(MAV_CONN)
master.wait_heartbeat()
print("Connected to SITL")

ACTIVE_MODES = {"LAND"}

#Tag detector initialization
at_detector = Detector(
   families="tag36h11",
   nthreads=2,
   quad_decimate=1.0,
   quad_sigma=0.0,
   refine_edges=1,
   decode_sharpening=0.25,
   debug=0
)

MIN_MARGIN = 20      # reject weak detections

CALIB_W, CALIB_H = 1920, 1080
# 2. Define Camera Intrinsic Parameters (From Calibration)
camera_params = (1636.2, 1625.1, 1104.6, 582.5) # [fx, fy, cx, cy]
DETECT_W, DETECT_H = 960, 540 

tag_sizes = {
    0: 0.15, #big tag
    1: 0.04, #small tag
}  # The physical width of your tag in meters, keyed by tag ID

#center on the small tag
landing_offset = {
    0: np.array([0.0, -0.12312, 0.0]),
    1: np.array([0.0, 0.0, 0.0]),
}

def get_drone_offset(frame, camera_params):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #list of both tags detected
    results = at_detector.detect(gray)

    chosen = None
    for r in results:
        if r.tag_id not in tag_sizes:
            continue
        if r.decision_margin < MIN_MARGIN:
            continue
        if r.tag_id == 1:   # prefer the small tag when visible
            chosen = r
            break
        chosen = r

    if chosen is None:
        return None, None, None

    size = tag_sizes[chosen.tag_id]

    #Using camera parameter to convert to real world coordinates
    fx, fy, cx, cy = camera_params
    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float64)
    object_points = np.array([[-size/2,  size/2, 0],
                              [ size/2,  size/2, 0],
                              [ size/2, -size/2, 0],
                              [-size/2, -size/2, 0]], dtype=np.float64)
    image_points = chosen.corners.astype(np.float64)

    success, rvec, tvec = cv2.solvePnP(object_points, image_points, K, None,
                                       flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not success:
        return None, None, None

    #get yaw
    R, _ = cv2.Rodrigues(rvec)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))

    #get coordinates (shifted to the small tag's center, the landing point)
    t = tvec.flatten() + R @ landing_offset[chosen.tag_id]
    x_dist = float(t[0]) 
    y_dist = float(t[1])
    z_alt = float(t[2])
    
    print(f"ID {chosen.tag_id} | X Distance from center: {x_dist:.2f}m | Y Distance from center: {y_dist:.2f}m | Altitude: {z_alt:.2f}m | Yaw: {yaw:.2f} Degrees")
    return x_dist, y_dist, z_alt

def send_landing_target(x, y, z):
    angle_x = math.atan2(x, z)                       # radians, left/right of image center
    angle_y = math.atan2(y, z)                       # radians, up/down of image center
    distance = math.sqrt(x*x + y*y + z*z)            # meters
    master.mav.landing_target_send(
        int(time.time() * 1e6),                      # time_usec
        0,                                           # target_num
        mavutil.mavlink.MAV_FRAME_BODY_FRD,          # frame
        angle_x, angle_y, distance,
        0, 0)                                        # size_x, size_y (unused)

picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": (CALIB_W, CALIB_H), "format": "RGB888"}))
picam2.start()

#convert intrinsics once, from the calibration size to the detect size
sx = DETECT_W / CALIB_W
sy = DETECT_H / CALIB_H
fx, fy, cx, cy = camera_params
camera_params = (fx * sx, fy * sy, cx * sx, cy * sy)
print("Capture resolution:", CALIB_W, CALIB_H, "| Detect resolution:", DETECT_W, DETECT_H)
print("camera_params:", camera_params)

try:
    while True:
        while master.recv_match(type='HEARTBEAT', blocking=False):
            pass 
        
        if master.flightmode != "LAND":
            time.sleep(.1)
            continue
        
        frame = picam2.capture_array()
        if (DETECT_W, DETECT_H) != (CALIB_W, CALIB_H):
            frame = cv2.resize(frame, (DETECT_W, DETECT_H), interpolation=cv2.INTER_AREA)

        x, y, z = get_drone_offset(frame, camera_params)
        if x is not None:
            send_landing_target(x, y, z)
except KeyboardInterrupt:
    print("Stopping")
finally:
    picam2.stop()
    cv2.destroyAllWindows()


