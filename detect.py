import cv2
import math
import numpy as np
from pupil_apriltags import Detector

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

# 2. Define Camera Intrinsic Parameters (From Calibration)
camera_params = (1179.8, 1167.5, 942.8, 566.1) # [fx, fy, cx, cy]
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

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

success, frame = cap.read()
if not success:
    raise RuntimeError("Camera read failed")

#get video resolution
h, w = frame.shape[:2]
print("Capture resolution:", w, h)

#convert resolutions (once, before the loop)
sx = w / 1920
sy = h / 1080
fx, fy, cx, cy = camera_params
camera_params = (fx * sx, fy * sy, cx * sx, cy * sy)
print("camera_params:", camera_params)

while success:
    get_drone_offset(frame, camera_params)
    cv2.imshow("view", frame)

    #on q key press stop loop (stop program)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    success, frame = cap.read()

cap.release()
cv2.destroyAllWindows()