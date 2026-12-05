from pathlib import Path
import re
import numpy as np
from PIL import Image
from scipy.ndimage import convolve
import matplotlib.pyplot as plt


BASE_DIR = Path.home() / "Desktop" / "Documents" / "Masters" / "SYDE 671" / "Assignment 5"
IMAGE_EXTS = {".pgm", ".ppm", ".png", ".jpg", ".jpeg"}


def load_grayscale_01(path: str | Path) -> np.ndarray:
    """Load an image, convert to grayscale, and normalize intensities to [0, 1]."""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)


def _natural_key(path: Path):
    """Sort filenames numerically by embedded numbers (e.g., sphere.2.ppm before sphere.10.ppm)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def load_sequence_by_prefix(prefix: str, folder: Path = BASE_DIR) -> tuple[list[np.ndarray], list[Path]]:
    """Load matching sequence images starting with `prefix` in sorted order."""
    paths = sorted(
        [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name.startswith(prefix)
        ],
        key=_natural_key,
    )
    if len(paths) < 2:
        raise FileNotFoundError(f"Found fewer than 2 images with prefix '{prefix}' in {folder}.")

    frames = [load_grayscale_01(p) for p in paths]
    base_shape = frames[0].shape
    for p, f in zip(paths, frames):
        if f.shape != base_shape:
            raise ValueError(f"Frame {p.name} has shape {f.shape}, expected {base_shape}.")

    return frames, paths


def compute_hs_derivatives(I1: np.ndarray, I2: np.ndarray):
    """
    Compute spatial derivatives (Ix, Iy) and temporal derivative (It)
    using standard 2x2x2 spatiotemporal finite differences.
    """
    # Average spatial gradients across both frames (x = axis 1, y = axis 0)
    dx_kernel = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    dy_kernel = np.array([[-0.5, -0.5], [0.5, 0.5]], dtype=np.float64)
    avg_kernel = np.full((2, 2), 0.25, dtype=np.float64)

    Ix = 0.5 * (
        convolve(I1, dx_kernel, mode="nearest") + convolve(I2, dx_kernel, mode="nearest")
    )
    Iy = 0.5 * (
        convolve(I1, dy_kernel, mode="nearest") + convolve(I2, dy_kernel, mode="nearest")
    )
    It = (
        convolve(I2, avg_kernel, mode="nearest") - convolve(I1, avg_kernel, mode="nearest")
    )
    return Ix, Iy, It


def local_average_4(field: np.ndarray) -> np.ndarray:
    """4-neighbor average matching the horizontal and vertical difference terms in E."""
    # Note: for isotropic 8-neighbor Horn-Schunck averaging, replace with:
    # [[1/12, 1/6, 1/12], [1/6, 0, 1/6], [1/12, 1/6, 1/12]]
    kernel_4 = np.array(
        [
            [0.0, 0.25, 0.0],
            [0.25, 0.0, 0.25],
            [0.0, 0.25, 0.0],
        ],
        dtype=np.float64,
    )
    return convolve(field, kernel_4, mode="nearest")


def horn_schunck_flow(
    I1: np.ndarray,
    I2: np.ndarray,
    alpha_lambda: float = 150.0,
    n_iter: int = 100,
    tol: float = 1e-6,
):
    """
    Compute dense Horn-Schunck optical flow (u, v) between I1 and I2.

    Parameters
    ----------
    I1, I2 : np.ndarray
        2D grayscale images in [0, 1] with identical shape.
    alpha_lambda : float
        Smoothness weight lambda in the Horn-Schunck energy functional (default: 150.0).
    n_iter : int
        Maximum number of fixed-point iterations.
    tol : float
        Early stopping threshold on maximum flow change between iterations.

    Returns
    -------
    u, v : np.ndarray
        Dense horizontal (x) and vertical (y) optical flow components.
    """
    if I1.shape != I2.shape:
        raise ValueError("I1 and I2 must have the same dimensions.")

    Ix, Iy, It = compute_hs_derivatives(I1, I2)
    u = np.zeros(I1.shape, dtype=np.float64)
    v = np.zeros(I1.shape, dtype=np.float64)

    denom = float(alpha_lambda) + Ix * Ix + Iy * Iy
    denom = np.where(denom > 1e-12, denom, 1e-12)

    for _ in range(n_iter):
        u_avg = local_average_4(u)
        v_avg = local_average_4(v)

        num = Ix * u_avg + Iy * v_avg + It
        u_new = u_avg - (Ix * num) / denom
        v_new = v_avg - (Iy * num) / denom

        diff = max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v)))
        u, v = u_new, v_new
        if diff < tol:
            break

    return u, v


def plot_quiver(
    I1: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    title: str,
    step: int = 6,
    scale: float | None = None,
):
    """Plot optical flow (u, v) as a quiver plot over I1."""
    h, w = I1.shape
    yg, xg = np.mgrid[0:h:step, 0:w:step]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(I1, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(
        xg,
        yg,
        u[::step, ::step],
        v[::step, ::step],
        color="red",
        angles="xy",
        scale_units="xy",
        scale=scale,
    )
    ax.set_title(title)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    plt.tight_layout()
    return fig, ax


def run_hs_sequence_for_prefix(
    prefix: str,
    alpha_lambda: float = 150.0,
    n_iter: int = 100,
    step: int = 6,
    scale: float | None = None,
    out_root: Path = BASE_DIR / "outputs_hs",
):
    """Compute Horn-Schunck flow across all consecutive pairs (t, t+1) in a sequence."""
    frames, paths = load_sequence_by_prefix(prefix, BASE_DIR)
    out_dir = out_root / f"{prefix.rstrip('.')}_lambda_{int(alpha_lambda)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    U_list, V_list = [], []
    for t in range(len(frames) - 1):
        u, v = horn_schunck_flow(
            frames[t], frames[t + 1], alpha_lambda=alpha_lambda, n_iter=n_iter
        )
        U_list.append(u)
        V_list.append(v)

        fig, _ = plot_quiver(
            frames[t],
            u,
            v,
            title=f"HS {paths[t].name} -> {paths[t+1].name} | lambda={alpha_lambda:g}",
            step=step,
            scale=scale,
        )
        fig.savefig(out_dir / f"quiver_hs_{t:02d}_{t+1:02d}.png", dpi=200)
        plt.close(fig)

    U_seq = np.stack(U_list, axis=0)
    V_seq = np.stack(V_list, axis=0)
    np.savez(out_dir / "flow_hs_sequence.npz", U=U_seq, V=V_seq, frames=[p.name for p in paths])
    print(f"[HS {prefix}] Processed {len(frames) - 1} pairs -> {out_dir}")
    return U_seq, V_seq, paths


def run_part_b_pairs(alpha_lambda: float = 150.0, n_iter: int = 100):
    """Run Horn-Schunck on the standard test pairs in BASE_DIR if present."""
    out_dir = BASE_DIR / "outputs_hs" / f"pairs_lambda_{int(alpha_lambda)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("SYNTH", "synth_000.pgm", "synth_001.pgm", 5),
        ("SPHERE", "sphere.0.ppm", "sphere.1.ppm", 6),
        ("CORRIDOR", "bt.000.pgm", "bt.001.pgm", 8),
    ]

    for label, f1, f2, step in pairs:
        p1, p2 = BASE_DIR / f1, BASE_DIR / f2
        if not (p1.exists() and p2.exists()):
            print(f"Skipping {label} ({f1}, {f2}): file(s) not found in {BASE_DIR}")
            continue

        I1 = load_grayscale_01(p1)
        I2 = load_grayscale_01(p2)
        u, v = horn_schunck_flow(I1, I2, alpha_lambda=alpha_lambda, n_iter=n_iter)

        fig, _ = plot_quiver(
            I1,
            u,
            v,
            title=f"HS {label} ({f1} -> {f2}) | lambda={alpha_lambda:g}",
            step=step,
        )
        out_file = out_dir / f"quiver_hs_{label.lower()}_lambda_{int(alpha_lambda)}.png"
        fig.savefig(out_file, dpi=200)
        plt.close(fig)
        print(f"Saved {out_file}")


if __name__ == "__main__":
    run_part_b_pairs(alpha_lambda=150.0, n_iter=100)
    run_hs_sequence_for_prefix("bt.", alpha_lambda=150.0, n_iter=100, step=8)
    run_hs_sequence_for_prefix("sphere.", alpha_lambda=150.0, n_iter=100, step=6)
