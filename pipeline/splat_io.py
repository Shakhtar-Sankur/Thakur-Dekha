"""Read and write 3D Gaussian splat files.

save_ply  - the standard .ply layout used by 3D Gaussian splatting tools and web viewers.
ply_to_splat - the compact .splat web format (32 bytes per splat, flat colour), after removing
               near-invisible splats and stray splats far from the scene."""
import numpy as np

SH_C0 = 0.28209479177387814

def save_ply(path, means, scales_log, quats, opacity_logit, sh0, shN):
    """means [N,3], scales_log [N,3], quats [N,4] (w,x,y,z), opacity_logit [N], sh0 [N,1,3], shN [N,K-1,3]."""
    n = len(means); rest = shN.transpose(0, 2, 1).reshape(n, -1)          # channel-major, as viewers expect
    cols = [means[:, 0], means[:, 1], means[:, 2], np.zeros(n), np.zeros(n), np.zeros(n)]
    names = ["x", "y", "z", "nx", "ny", "nz"]
    cols += [sh0[:, 0, i] for i in range(3)]; names += [f"f_dc_{i}" for i in range(3)]
    cols += [rest[:, i] for i in range(rest.shape[1])]; names += [f"f_rest_{i}" for i in range(rest.shape[1])]
    cols += [opacity_logit]; names += ["opacity"]
    cols += [scales_log[:, i] for i in range(3)]; names += [f"scale_{i}" for i in range(3)]
    cols += [quats[:, i] for i in range(4)]; names += [f"rot_{i}" for i in range(4)]
    data = np.stack(cols, 1).astype("<f4")
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {c}\n" for c in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode()); f.write(data.tobytes())

def read_ply(path):
    with open(path, "rb") as f:
        names, n = [], 0
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"): n = int(line.split()[-1])
            elif line.startswith("property float"): names.append(line.split()[-1])
        data = np.frombuffer(f.read(), dtype="<f4").reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}

def ply_to_splat(ply_path, splat_path, min_opacity=0.05, keep_radius=None):
    """Write the compact .splat file; returns how many splats were kept and dropped."""
    p = read_ply(ply_path)
    xyz = np.stack([p["x"], p["y"], p["z"]], 1)
    alpha = 1 / (1 + np.exp(-p["opacity"]))
    keep = alpha >= min_opacity
    if keep_radius is None:                       # drop strays: further from the middle than 99.5% of splats, x1.5
        d = np.linalg.norm(xyz - np.median(xyz, 0), axis=1); keep_radius = np.quantile(d, 0.995) * 1.5
    keep &= np.linalg.norm(xyz - np.median(xyz, 0), axis=1) <= keep_radius
    scale = np.exp(np.stack([p["scale_0"], p["scale_1"], p["scale_2"]], 1))
    rgb = np.clip(0.5 + SH_C0 * np.stack([p["f_dc_0"], p["f_dc_1"], p["f_dc_2"]], 1), 0, 1)
    q = np.stack([p["rot_0"], p["rot_1"], p["rot_2"], p["rot_3"]], 1); q /= np.linalg.norm(q, axis=1, keepdims=True)
    idx = np.where(keep)[0]; order = idx[np.argsort(-(scale.prod(1) * alpha)[idx])]     # biggest, most solid first
    rec = np.zeros(len(order), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    rec["pos"] = xyz[order]; rec["scale"] = scale[order]
    rec["rgba"] = np.concatenate([rgb[order], alpha[order, None]], 1).__mul__(255).round().clip(0, 255)
    rec["rot"] = (q[order] * 128 + 128).round().clip(0, 255)
    rec.tofile(splat_path)
    return {"kept": int(len(order)), "dropped": int(len(alpha) - len(order)), "bytes": int(rec.nbytes)}
