"""Step 1 of a scan: turn a phone video into frames and work out where the camera was for each frame.

    python3 solve_cameras.py VIDEO OUTDIR [--fps 2] [--max-side 1600]

Writes OUTDIR/images/*.jpg (sharpest frame in each slot), OUTDIR/sparse/0 (camera positions and a sparse
point cloud in COLMAP format) and OUTDIR/undistorted (straightened images and cameras), which the
3D-model step (train_splat.py) reads. Runs on an ordinary CPU."""
import argparse, json, pathlib, subprocess, sys, time
import cv2, numpy as np, pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=2.0, help="frames kept per second of video")
ap.add_argument("--max-side", type=int, default=1600, help="longest image side in pixels")
a = ap.parse_args()
out = pathlib.Path(a.out); img = out / "images"; img.mkdir(parents=True, exist_ok=True)

# 1. Frames: read every frame, keep the sharpest one in each 1/fps slot (phone videos blur when walking).
cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
slot = max(1, round(vfps / a.fps)); best, kept, i, src = None, 0, 0, []
while True:
    ok, f = cap.read()
    if ok:
        s = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()   # sharpness
        if best is None or s > best[0]: best = (s, f, i)
    if (not ok or (i + 1) % slot == 0) and best is not None:
        f = best[1]; h, w = f.shape[:2]; k = a.max_side / max(h, w)
        if k < 1: f = cv2.resize(f, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img / f"{kept:04d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95]); src.append(best[2]); kept += 1; best = None
    if not ok: break
    i += 1
print(f"frames kept: {kept} of {i}", flush=True)
json.dump({"video_fps": vfps, "source_frame": src}, open(out / "frames.json", "w"))

# 2. Cameras: features, matching between neighbouring frames (a walk-round video is a sequence), then mapping.
db = out / "database.db"; db.unlink(missing_ok=True); t = time.time()
ro = pycolmap.ImageReaderOptions(); ro.camera_model = "OPENCV"
pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
so = pycolmap.SequentialPairingOptions(); so.overlap = 12; so.loop_detection = False
pycolmap.match_sequential(db, pairing_options=so)
maps = pycolmap.incremental_mapping(db, img, out / "sparse")
if not maps: sys.exit("could not work out the camera positions; film more slowly with more overlap")
best = max(maps.values(), key=lambda r: r.num_reg_images())

# 3. Walk check: a video is one continuous walk, so each camera should sit near the frames either side of it.
# Symmetric pandals can fool the solver into placing a frame at the wrong end of the walk; drop any such jump.
def walk_outliers(rec, factor=6.0):
    """Split the walk wherever one frame jumps much further than a normal step; keep the longest stretch."""
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.images[i].name)
    if len(ids) < 5: return []
    c = np.array([rec.images[i].projection_center() for i in ids])
    steps = np.linalg.norm(np.diff(c, axis=0), axis=1); limit = factor * np.median(steps)
    runs, start = [], 0
    for j, st in enumerate(steps):
        if st > limit: runs.append((start, j)); start = j + 1
    runs.append((start, len(ids) - 1))
    keep = max(runs, key=lambda r: r[1] - r[0])
    return [ids[j] for j in range(len(ids)) if not keep[0] <= j <= keep[1]]
dropped = [best.images[i].name for i in walk_outliers(best)]
for i in walk_outliers(best): best.deregister_frame(best.images[i].frame_id)
for pid in [p for p, pt in best.points3D.items() if pt.track.length() < 2]: best.delete_point3D(pid)   # points left with one view
(out / "sparse" / "0").mkdir(parents=True, exist_ok=True); best.write(out / "sparse" / "0")
# 4. Straighten the images (remove lens bending) for the 3D-model step, which assumes a simple pinhole camera.
und = out / "undistorted"
pycolmap.undistort_images(und, out / "sparse" / "0", img)

rep = {"frames": kept, "cameras_solved": best.num_reg_images(), "dropped_by_walk_check": dropped, "points": best.num_points3D(),
       "mean_reprojection_error_px": round(best.compute_mean_reprojection_error(), 3), "seconds": round(time.time() - t)}
json.dump(rep, open(out / "report.json", "w"), indent=1); print(json.dumps(rep))
