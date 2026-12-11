"""Test only: compare solved camera positions with the known positions of a synthetic video.
Aligns the two paths with the best rotation, shift and scale (the solve has no real-world scale),
then reports how far each solved camera is from the truth, in scene metres."""
import json, sys, numpy as np, pycolmap
run, poses = sys.argv[1], json.load(open(sys.argv[2]))
src = json.load(open(f"{run}/frames.json"))["source_frame"]
rec = pycolmap.Reconstruction(f"{run}/sparse/0")
A, B = [], []
for im in (rec.images[i] for i in rec.reg_image_ids()):
    k = int(im.name.split(".")[0]); A.append(im.projection_center()); B.append(poses[src[k]]["center"])
A, B = np.array(A), np.array(B)
ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
U, S, Vt = np.linalg.svd(b.T @ a); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(); err = np.linalg.norm((s * (R @ a.T)).T - b, axis=1)
span = np.linalg.norm(B.max(0) - B.min(0))
print(json.dumps({"cameras_compared": len(A), "median_error_m": round(float(np.median(err)), 3), "max_error_m": round(float(err.max()), 3),
                  "path_span_m": round(float(span), 2), "median_error_pct_of_span": round(float(100 * np.median(err) / span), 2)}))
