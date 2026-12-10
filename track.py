import sys
import cv2
import numpy as np

MIN_POINTS = 10  # минимум согласованных точек, чтобы считать объект найденным

src, dst = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else "Object"

cap = cv2.VideoCapture(src)
ok, frame = cap.read()
if not ok:
    sys.exit(f"Не удалось прочитать видео: {src}")

h, w = frame.shape[:2]
out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), cap.get(cv2.CAP_PROP_FPS), (w, h))

# Эталон: ключевые точки первого кадра
sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2)
ref_kp, ref_desc = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
ref_quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


def detect(gray):
    """Ищет объект на кадре по ключевым точкам эталона."""
    kp, desc = sift.detectAndCompute(gray, None)
    if len(kp) < 2:
        return None
    pairs = matcher.knnMatch(ref_desc, desc, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < MIN_POINTS:
        return None
    a = np.float32([ref_kp[m.queryIdx].pt for m in good])
    b = np.float32([kp[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(a, b, cv2.RANSAC, 5.0)
    if H is None or mask.sum() < MIN_POINTS:
        return None
    quad = cv2.perspectiveTransform(ref_quad, H)
    return quad if cv2.isContourConvex(np.int32(quad)) else None


def follow(prev, gray, quad):
    """Сдвигает рамку с прошлого кадра с помощью оптического потока."""
    area = np.zeros_like(prev)
    cv2.fillConvexPoly(area, np.int32(quad), 255)
    p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 3, mask=area)
    if p0 is None:
        return None
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None)
    p0, p1 = p0[status == 1], p1[status == 1]
    if len(p0) < MIN_POINTS:
        return None
    A, mask = cv2.estimateAffine2D(p0, p1)
    if A is None or mask.sum() < MIN_POINTS:
        return None
    return cv2.transform(quad, A)


total = found = by_sift = 0
prev = quad = None
while ok:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    new_quad = detect(gray)
    by_sift += new_quad is not None
    if new_quad is None and quad is not None:
        new_quad = follow(prev, gray, quad)
    prev, quad = gray, new_quad

    if quad is not None:
        found += 1
        cv2.polylines(frame, [np.int32(quad)], True, (0, 255, 0), 2)
        x, y = quad.reshape(-1, 2).min(axis=0)
        pos = (max(int(x), 5), max(int(y) - 8, 20))
        cv2.putText(frame, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    out.write(frame)
    total += 1
    ok, frame = cap.read()

out.release()
print(f"{src}: объект найден на {found} из {total} кадров (SIFT: {by_sift}, поток: {found - by_sift})")
