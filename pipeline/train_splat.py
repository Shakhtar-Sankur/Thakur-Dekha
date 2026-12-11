"""Step 2 of a scan: build a 3D model (Gaussian splats) from the straightened frames made by solve_cameras.py.

    python3 train_splat.py OUTDIR [--steps 7000] [--downscale 1] [--sh-degree 1]
    python3 train_splat.py OUTDIR --check-data      # load cameras and starting points only (no GPU needed)

Reads OUTDIR/undistorted, writes OUTDIR/model.ply (standard 3D Gaussian splat file) and OUTDIR/train.json.
Needs an NVIDIA GPU and the gsplat library (free Colab T4 is enough)."""
import argparse, json, math, pathlib, time
import numpy as np, pycolmap, torch, torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--steps", type=int, default=7000)
ap.add_argument("--downscale", type=int, default=1, help="shrink frames by this factor to save memory")
ap.add_argument("--sh-degree", type=int, default=1, help="0 = flat colour, higher = shine that changes with angle")
ap.add_argument("--check-data", action="store_true")
ap.add_argument("--cpu-test", action="store_true", help="testing only: gsplat's slow PyTorch renderer, no GPU")
a = ap.parse_args()
out = pathlib.Path(a.out); und = out / "undistorted"
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Cameras and frames -------------------------------------------------------------------------
rec = pycolmap.Reconstruction(und / "sparse")
views = []
for iid in sorted(rec.reg_image_ids(), key=lambda i: rec.images[i].name):
    im = rec.images[iid]; cam = rec.cameras[im.camera_id]
    fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
    pic = Image.open(und / "images" / im.name).convert("RGB")
    if a.downscale > 1: pic = pic.resize((pic.width // a.downscale, pic.height // a.downscale), Image.LANCZOS)
    s = pic.width / cam.width
    K = torch.tensor([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]], dtype=torch.float32)
    cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world   # differs across pycolmap versions
    w2c = np.eye(4); w2c[:3, :4] = cfw.matrix()
    views.append({"name": im.name, "K": K, "viewmat": torch.tensor(w2c, dtype=torch.float32),
                  "img": torch.from_numpy(np.asarray(pic, dtype=np.float32) / 255.0), "center": im.projection_center()})
centers = np.array([v["center"] for v in views])
test = views[::8]; train = [v for j, v in enumerate(views) if j % 8]          # every 8th frame is held back to score the model
scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)

# ---- Starting points: the sparse cloud from the camera solve ------------------------------------
pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.float32) / 255.0
print(f"views {len(views)} ({len(train)} train, {len(test)} held back), frame size {views[0]['img'].shape[1]}x{views[0]['img'].shape[0]}, start points {len(pts)}, scene scale {scene_scale:.2f}")
if a.check_data:
    raise SystemExit(0)

from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
if a.cpu_test:
    from gsplat.rendering import _rasterization as rasterization

def knn_mean_dist(x, k=3, chunk=4096):
    d = []
    for i in range(0, len(x), chunk):
        dist = torch.cdist(x[i:i + chunk], x); d.append(dist.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(d)

means = torch.from_numpy(pts).to(dev)
n = len(means); K_sh = (a.sh_degree + 1) ** 2
params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(means),
    "scales": torch.nn.Parameter(torch.log(knn_mean_dist(means).clamp_min(1e-7))[:, None].repeat(1, 3)),
    "quats": torch.nn.Parameter(F.normalize(torch.rand(n, 4, device=dev), dim=-1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=dev))),
    "sh0": torch.nn.Parameter(((torch.from_numpy(rgb).to(dev) - 0.5) / 0.28209479)[:, None, :]),
    "shN": torch.nn.Parameter(torch.zeros(n, K_sh - 1, 3, device=dev)),
})
lr = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
opt = {k: torch.optim.Adam([{"params": params[k], "lr": lr[k], "name": k}], eps=1e-15) for k in params}
sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / a.steps))
strategy = DefaultStrategy(refine_stop_iter=int(a.steps * 0.75), reset_every=3000, verbose=False)
strategy.check_sanity(params, opt); state = strategy.initialize_state(scene_scale=scene_scale)

def ssim(x, y, w=11):
    g = torch.exp(-((torch.arange(w, device=x.device) - w // 2) ** 2) / (2 * 1.5 ** 2)); g = (g / g.sum())
    k = (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda z: F.conv2d(z, k, padding=w // 2, groups=3)
    mx, my = f(x), f(y); sx, sy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx ** 2 + my ** 2 + 1e-4) * (sx + sy + 9e-4))).mean()

t0 = time.time(); log = []
for step in range(a.steps):
    v = train[np.random.randint(len(train))]
    gt = v["img"].to(dev); H, W = gt.shape[:2]
    sh_now = min(a.sh_degree, step // 1000)                       # add shine gradually
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    img, alpha, info = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                     torch.sigmoid(params["opacities"]), colors,
                                     v["viewmat"][None].to(dev), v["K"][None].to(dev), W, H, sh_degree=sh_now, packed=False)
    img = img[0]
    strategy.step_pre_backward(params, opt, state, step, info)
    l1 = (img - gt).abs().mean()
    loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
    loss.backward()
    strategy.step_post_backward(params, opt, state, step, info, packed=False)
    for o in opt.values(): o.step(); o.zero_grad(set_to_none=True)
    sched.step()
    if step % 500 == 0 or step == a.steps - 1:
        psnr = float(-10 * torch.log10(((img.detach() - gt) ** 2).mean()))
        log.append({"step": step, "loss": round(float(loss), 4), "psnr": round(psnr, 2), "splats": len(params["means"])})
        print(log[-1], f"{time.time() - t0:.0f}s", flush=True)

# ---- Quality on the held-back frames the model never trained on ---------------------------------
with torch.no_grad():
    ps = []
    for v in test:
        gt = v["img"].to(dev); H, W = gt.shape[:2]
        img = rasterization(params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                            torch.cat([params["sh0"], params["shN"]], 1), v["viewmat"][None].to(dev), v["K"][None].to(dev),
                            W, H, sh_degree=a.sh_degree, packed=False)[0][0].clamp(0, 1)
        ps.append(float(-10 * torch.log10(((img - gt) ** 2).mean())))

# ---- Save the model: standard .ply, plus the compact .splat for the website ---------------------
from splat_io import save_ply, ply_to_splat
pn = {k: v.detach().cpu().numpy() for k, v in params.items()}
save_ply(out / "model.ply", pn["means"], pn["scales"], pn["quats"], pn["opacities"], pn["sh0"], pn["shN"])
web = ply_to_splat(out / "model.ply", out / "model.splat")

rep = {"views": len(views), "steps": a.steps, "sh_degree": a.sh_degree, "splats": len(params["means"]),
       "web_file": web, "held_back_frames": len(test), "mean_psnr_db_held_back": round(float(np.mean(ps)), 2), "minutes": round((time.time() - t0) / 60, 1), "log": log}
json.dump(rep, open(out / "train.json", "w"), indent=1)
print({k: v for k, v in rep.items() if k != "log"})
