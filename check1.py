import os, cv2
root = r"D:\FYP"
for r, _, fs in os.walk(root):
    if os.path.basename(r) == "45" and "10.mp4" in fs:
        p = os.path.join(r, "10.mp4"); print(p)
        cap = cv2.VideoCapture(p)
        print("rotation tag:", cap.get(cv2.CAP_PROP_ORIENTATION_META),
              "| auto-rotate:", cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 3000)
        ok, fr = cap.read()
        print("read ok:", ok, fr.shape if ok else None)
        if ok: cv2.imwrite("sub45_label10_opencv_frame.png", fr)