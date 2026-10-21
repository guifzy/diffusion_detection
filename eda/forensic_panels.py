"""Make matched visualizations of spatial and temporal forensic domains.

These maps are diagnostic views of the transformations, not localization of
manipulation. Use videos with comparable content and acquisition conditions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from src.shared.video import standardize_frame


def frames(path: Path, second: float, delta: float) -> tuple[np.ndarray, np.ndarray, dict]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0 or delta <= 0 or second < 0:
        capture.release()
        raise ValueError("Invalid FPS or requested timestamps")
    images = []
    indices = []
    for time_s in (second, second + delta):
        frame_index = round(time_s * fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Cannot read frame at {time_s:.2f}s: {path}")
        images.append(standardize_frame(frame)[0])
        indices.append(frame_index)
    capture.release()
    if indices[0] == indices[1]:
        raise ValueError("Requested interval selects the same frame twice")
    return images[0], images[1], {"fps": fps, "frame_id": indices[0], "next_frame_id": indices[1],
                                  "actual_t_s": indices[0] / fps, "actual_delta_s": (indices[1] - indices[0]) / fps,
                                  "width": images[0].shape[1], "height": images[0].shape[0]}


def maps(frame: np.ndarray, later: np.ndarray) -> dict[str, np.ndarray]:
    gray_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float64)
    next_gray = cv2.cvtColor(later, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    smooth = cv2.bilateralFilter(gray_u8, 9, 75, 75)
    window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    frequency = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))
    return {
        "Frame RGB": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        "Sobel |gradiente|": cv2.magnitude(gx, gy),
        "Laplaciano |resposta|": np.abs(lap),
        "LBP uniforme (P=8,R=1)": local_binary_pattern(gray_u8, 8, 1, method="uniform"),
        "Resíduo bilateral |I-B(I)|": np.abs(gray - smooth),
        "FFT frame inteiro log(1+|F|)": np.log1p(np.abs(frequency)),
        "Diferença entre frames |ΔI|": np.abs(next_gray - gray),
    }


def panel(real_path: Path, fake_path: Path, output: Path, second: float = 1.0, delta: float = .2) -> dict:
    real_a, real_b, real_info = frames(real_path, second, delta)
    fake_a, fake_b, fake_info = frames(fake_path, second, delta)
    left, right = maps(real_a, real_b), maps(fake_a, fake_b)
    names = list(left)
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.3 * len(names)))
    for row, name in enumerate(names):
        scale = None
        if row:
            scale = max(float(np.quantile(left[name], .99)), float(np.quantile(right[name], .99)), 1e-9)
        for col, (label, content) in enumerate((("Real", left), ("Gerado por IA", right))):
            image = content[name]
            axes[row, col].imshow(image, cmap=None if row == 0 else "magma", vmin=0 if row else None,
                                  vmax=scale if row else None)
            axes[row, col].set_title(f"{label}: {name}", fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle(f"Domínios forenses, t={second:.2f}s, Δt={delta:.2f}s", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .99))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    slugs = ("rgb", "sobel", "laplaciano", "lbp", "residuo", "fft", "delta_frame")
    for row, (name, slug) in enumerate(zip(names, slugs)):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
        scale = max(float(np.quantile(left[name], .99)), float(np.quantile(right[name], .99)), 1e-9) if row else None
        for ax, (label, content) in zip(axes, (("Real", left), ("Gerado por IA", right))):
            ax.imshow(content[name], cmap="magma" if row else None, vmin=0 if row else None, vmax=scale)
            ax.set_title(f"{label}: {name}", fontsize=10)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_{row:02d}_{slug}.png"), dpi=160)
        plt.close(fig)
    return {**{f"real_{key}": value for key, value in real_info.items()},
            **{f"fake_{key}": value for key, value in fake_info.items()}, "max_size": 640}


def paired_panels(manifest: Path, output_dir: Path, generator: str, limit: int, second: float, delta: float) -> int:
    rows = pd.read_csv(manifest, usecols=["label", "df26_clip_id", "df26_scenario", "df26_generator_family", "storage_path"])
    real = rows.loc[rows.label == "Real", ["df26_clip_id", "df26_scenario", "storage_path"]]
    fake = rows.loc[(rows.label == "Fake") & (rows.df26_generator_family == generator)]
    pairs = fake.merge(real, on=["df26_clip_id", "df26_scenario"], suffixes=("_fake", "_real"))
    made = 0
    inventory = []
    for row in pairs.itertuples(index=False):
        real_path, fake_path = Path(row.storage_path_real), Path(row.storage_path_fake)
        if not real_path.is_file() or not fake_path.is_file():
            continue
        try:
            details = panel(real_path, fake_path, output_dir / f"{generator}_{made + 1:02d}.png", second, delta)
        except ValueError:
            continue
        made += 1
        inventory.append({"panel": f"{generator}_{made:02d}.png", "generator": generator,
                          "clip_id": row.df26_clip_id, "scenario": row.df26_scenario,
                          "real_path": str(real_path), "fake_path": str(fake_path),
                          "second": second, "delta_requested": delta, **details})
        if made >= limit:
            break
    if inventory:
        pd.DataFrame(inventory).to_csv(output_dir / f"{generator}_panels.csv", index=False)
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-video", type=Path)
    parser.add_argument("--fake-video", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--generator", type=str)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("data/reports/df26_eda/forensic_pair.png"))
    parser.add_argument("--second", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=.2)
    args = parser.parse_args()
    if args.manifest and args.generator:
        count = paired_panels(args.manifest, args.output.parent, args.generator, args.limit, args.second, args.delta)
        print(f"Generated {count} matched pairs")
    elif args.real_video and args.fake_video:
        panel(args.real_video, args.fake_video, args.output, args.second, args.delta)
    else:
        parser.error("provide --real-video and --fake-video, or --manifest and --generator")


if __name__ == "__main__":
    main()
