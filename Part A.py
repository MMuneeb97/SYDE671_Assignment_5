from pathlib import Path
import re
import numpy as np
from PIL import Image
from scipy.ndimage import convolve, uniform_filter
import matplotlib.pyplot as plt


# Path to your Assignment 5 folder (uses current user's home directory)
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
    """
    Load matching sequence images starting with `prefix` (e.g., 'bt.' or 'sphere.')
    in sorted order, excluding non-image files such as '.pcm'.
    """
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


def compute_derivatives(I1: np.ndarray, I2: np.ndarray):
    """Compute smoothed spatial (Ix, Iy) and temporal (It) derivatives."""
    smooth_1d = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    deriv_1d = np.array([-0.5, 0.0, 0.5])

    I_avg = 0.5 * (I1 + I2)
    Ix = convolve(convolve(I_avg, smooth_1d[:, None], mode="nearest"), deriv_1d[None, :], mode="nearest")
    Iy = convolve(convolve(I_avg, deriv_1d[:, None], mode="nearest"), smooth_1d[None, :], mode="nearest")
    It = convolve(convolve(I2 - I1, smooth_1d[:, None], mode="nearest"), smooth_1d[None, :], mode="nearest")
    return Ix, Iy, It


def optical_flow(I1: np.ndarray, I2: np.ndarray, windowSize, threshold: float = 0.01):
    """
    Single-scale Lucas-Kanade optical flow between I1 and I2.
    Leaves pixels where smallest eigenvalue <= threshold as np.nan.
    """
    if I1.shape != I2.shape:
        raise ValueError("I1 and I2 must have the same dimensions.")

    win_w, win_h = int(windowSize[0]), int(windowSize[1])
    Ix, Iy, It = compute_derivatives(I1, I2)

    area = float(win_w * win_h)
    box = (win_h, win_w)

    Sxx = uniform_filter(Ix * Ix, size=box, mode="nearest") * area
    Sxy = uniform_filter(Ix * Iy, size=box, mode="nearest") * area
    Syy = uniform_filter(Iy * Iy, size=box, mode="nearest") * area
    Sxt = uniform_filter(Ix * It, size=box, mode="nearest") * area
    Syt = uniform_filter(Iy * It, size=box, mode="nearest") * area

    trace = Sxx + Syy
    det = Sxx * Syy - Sxy * Sxy
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    lambda_min = np.minimum(0.5 * (trace + disc), 0.5 * (trace - disc))

    valid = (lambda_min > threshold) & (np.abs(det) > 1e-12)
    u = np.full(I1.shape, np.nan, dtype=np.float64)
    v = np.full(I1.shape, np.nan, dtype=np.float64)

    u[valid] = (-Syy[valid] * Sxt[valid] + Sxy[valid] * Syt[valid]) / det[valid]
    v[valid] = (Sxy[valid] * Sxt[valid] - Sxx[valid] * Syt[valid]) / det[valid]
    return u, v


def plot_quiver(I1: np.ndarray, u: np.ndarray, v: np.ndarray, title: str, step: int = 6, scale: float | None = None):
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


def run_sequence_for_prefix(
    prefix: str,
    windowSize=(15, 15),
    threshold: float = 0.01,
    step: int = 6,
    scale: float | None = None,
    out_root: Path = BASE_DIR / "outputs",
):
    """Compute flow across all consecutive pairs (t, t+1) for a sequence prefix."""
    frames, paths = load_sequence_by_prefix(prefix, BASE_DIR)
    out_dir = out_root / f"{prefix.rstrip('.')}_{windowSize[0]}x{windowSize[1]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    U_list, V_list = [], []
    for t in range(len(frames) - 1):
        u, v = optical_flow(frames[t], frames[t + 1], windowSize=windowSize, threshold=threshold)
        U_list.append(u)
        V_list.append(v)

        fig, _ = plot_quiver(
            frames[t],
            u,
            v,
            title=f"{paths[t].name} -> {paths[t+1].name} | win={windowSize[0]}x{windowSize[1]}",
            step=step,
            scale=scale,
        )
        fig.savefig(out_dir / f"quiver_{t:02d}_{t+1:02d}.png", dpi=200)
        plt.close(fig)

    U_seq = np.stack(U_list, axis=0)
    V_seq = np.stack(V_list, axis=0)
    np.savez(out_dir / "flow_sequence.npz", U=U_seq, V=V_seq, frames=[p.name for p in paths])
    print(f"[{prefix}] Processed {len(frames) - 1} pairs -> {out_dir}")
    return U_seq, V_seq, paths


def run_part_a_required_pairs(threshold: float = 0.01):
    """Run the specific image pairs requested in Part A if present in BASE_DIR."""
    out_dir = BASE_DIR / "outputs" / "part_a_pairs"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("SYNTH", "synth_000.pgm", "synth_001.pgm", (9, 9), 5),
        ("SYNTH", "synth_000.pgm", "synth_001.pgm", (15, 15), 5),
        ("SPHERE", "sphere.0.ppm", "sphere.1.ppm", (15, 15), 6),
        ("SPHERE", "sphere.0.ppm", "sphere.1.ppm", (21, 21), 6),
        ("CORRIDOR", "bt.000.pgm", "bt.001.pgm", (15, 15), 8),
        ("CORRIDOR", "bt.000.pgm", "bt.001.pgm", (21, 21), 8),
    ]

    for label, f1, f2, win, step in pairs:
        p1, p2 = BASE_DIR / f1, BASE_DIR / f2
        if not (p1.exists() and p2.exists()):
            print(f"Skipping {label} ({f1}, {f2}): file(s) not found in {BASE_DIR}")
            continue

        I1 = load_grayscale_01(p1)
        I2 = load_grayscale_01(p2)
        u, v = optical_flow(I1, I2, windowSize=win, threshold=threshold)

        fig, _ = plot_quiver(
            I1,
            u,
            v,
            title=f"{label} ({f1} -> {f2}) | win={win[0]}x{win[1]} | thresh={threshold}",
            step=step,
        )
        out_file = out_dir / f"quiver_{label.lower()}_{win[0]}x{win[1]}.png"
        fig.savefig(out_file, dpi=200)
        plt.close(fig)
        print(f"Saved {out_file}")


if __name__ == "__main__":
    # 0. Run all consecutive pairs in the synth sequence (synth_000.pgm, synth_001.pgm, ...)
    run_sequence_for_prefix("synth_", windowSize=(9, 9), threshold=0.01, step=5)
    run_sequence_for_prefix("synth_", windowSize=(15, 15), threshold=0.01, step=5)

    # 1. Run all consecutive pairs in the corridor sequence (bt.000.pgm .. bt.010.pgm)
    run_sequence_for_prefix("bt.", windowSize=(15, 15), threshold=0.01, step=8)
    run_sequence_for_prefix("bt.", windowSize=(21, 21), threshold=0.01, step=8)

    # 2. Run all consecutive pairs in the sphere sequence (sphere.0.ppm, sphere.1.ppm, ...)
    run_sequence_for_prefix("sphere.", windowSize=(15, 15), threshold=0.01, step=6)
    run_sequence_for_prefix("sphere.", windowSize=(21, 21), threshold=0.01, step=6)

    # 3. Also generate the exact Part A required pair plots whenever their files are present
    run_part_a_required_pairs(threshold=0.01)
