import cv2
import math
import numpy as np
from pupil_apriltags import Detector

# small tag: tag36h11
small_detector = Detector(
   families="tag36h11",
   nthreads=2,
   quad_decimate=1.0,
   quad_sigma=0.0,
   refine_edges=1,
   decode_sharpening=0.25,
   debug=0
)

# big tag: tagCustom48h12
big_detector = Detector(
   families="tagCustom48h12",
   nthreads=2,
   quad_decimate=2.0,
   quad_sigma=0.0,
   refine_edges=1,
   decode_sharpening=0.25,
   debug=0
)

MIN_MARGIN = 20      # reject weak detections

# 2. Define Camera Intrinsic Parameters (From Calibration)
camera_params = (1179.8, 1167.5, 942.8, 566.1) # [fx, fy, cx, cy]
tag_sizes = {
    "tagCustom48h12": 0.1,
    "tag36h11": 0.02667,
}  # The physical width of your tag in meters, keyed by family (any ID)

def get_drone_offset(frame, camera_params):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #list of both tags detected
    results = list(small_detector.detect(gray)) + list(big_detector.detect(gray))

    chosen = None
    chosen_fam = None
    for r in results:
        fam = r.tag_family.decode() if isinstance(r.tag_family, bytes) else r.tag_family
        if fam not in tag_sizes:
            continue
        if r.decision_margin < MIN_MARGIN:
            continue
        if fam == "tag36h11":   # prefer the small tag when visible
            chosen = r
            chosen_fam = fam
            break
        chosen = r
        chosen_fam = fam

    if chosen is None:
        return None, None, None

    size = tag_sizes[chosen_fam]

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

    #get coordinates    
    t = tvec.flatten()
    x_dist = float(t[0]) 
    y_dist = float(t[1])
    z_alt = float(t[2])

    #get yaw
    R, _ = cv2.Rodrigues(rvec)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    
    print(f"{chosen_fam} ID {chosen.tag_id} | X Distance from center: {x_dist:.2f}m | Y Distance from center: {y_dist:.2f}m | Altitude: {z_alt:.2f}m | Yaw: {yaw:.2f} Degrees")
    return x_dist, y_dist, z_alt

cap = cv2.VideoCapture(0)
printed_res = False
while True:
    success, frame = cap.read()
    if not success:
        break

    #get video resolution
    h, w = frame.shape[:2]
    if not printed_res:
        print("Capture resolution:", w, h)
        printed_res = True

    #convert resolutions
    sx = w / 1920
    sy = h / 1080
    fx, fy, cx, cy = camera_params
    camera_params = (fx * sx, fy * sy, cx * sx, cy * sy)

    get_drone_offset(frame, camera_params)
    cv2.imshow("view", frame)

    #on q key press stop loop (stop program)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()