"""Convert VGGT pointcloud.pcd + cameras.npz + video/images into a COLMAP dataset for 2DGS."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image

from scene.colmap_loader import rotmat2qvec
from scene.dataset_readers import storePly


def load_pcd_xyz_rgb(pcd_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (N, 3) float32 points and (N, 3) uint8 RGB colors from a PCD file."""
    with open(pcd_path, "rb") as f:
        header_lines: list[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF while reading PCD header: {pcd_path}")
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line.startswith("DATA"):
                break

        header = {}
        for line in header_lines:
            parts = line.split()
            if parts and not line.startswith("#"):
                header[parts[0]] = parts[1:]

        fields = header.get("FIELDS", [])
        data_mode = header.get("DATA", [""])[0].lower()
        num_points = int(header.get("POINTS", ["0"])[0])
        if fields == ["x", "y", "z", "rgb"] and data_mode == "binary":
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
            cloud = np.fromfile(f, dtype=dt, count=num_points)
            xyz = np.column_stack([cloud["x"], cloud["y"], cloud["z"]]).astype(np.float32)
            rgb_u32 = cloud["rgb"].view(np.uint32)
            rgb = np.column_stack(
                [(rgb_u32 >> 16) & 0xFF, (rgb_u32 >> 8) & 0xFF, rgb_u32 & 0xFF]
            ).astype(np.uint8)
            return xyz, rgb

    pcd = o3d.io.read_point_cloud(str(pcd_path))
    xyz = np.asarray(pcd.points, dtype=np.float32)
    if pcd.has_colors():
        rgb = np.clip(np.asarray(pcd.colors) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
    return xyz, rgb


def downsample_point_cloud(
    xyz: np.ndarray,
    rgb_u8: np.ndarray,
    voxel_size: float = 0.005,
    max_points: int = 250000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Spatially downsample a dense point cloud cleanly for 2DGS initialization."""
    if voxel_size > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(rgb_u8.astype(np.float64) / 255.0)
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
        xyz = np.asarray(pcd.points, dtype=np.float32)
        rgb_u8 = np.clip(np.asarray(pcd.colors) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    if max_points > 0 and len(xyz) > max_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(xyz), size=int(max_points), replace=False)
        keep.sort()
        xyz = xyz[keep]
        rgb_u8 = rgb_u8[keep]

    return xyz, rgb_u8


def _preprocess_pil_to_size(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize/crop a frame identically to VGGT's crop preprocessing for target (W, H)."""
    img = img.convert("RGB")
    orig_w, orig_h = img.size
    if (orig_w, orig_h) == (target_w, target_h):
        return img

    new_w = target_w
    new_h = round(orig_h * (new_w / orig_w) / 14) * 14
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    if new_h > target_h:
        start_y = (new_h - target_h) // 2
        img = img.crop((0, start_y, new_w, start_y + target_h))
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
    return img


def export_frames(
    filenames: list[str],
    target_hw: tuple[int, int],
    images_out_dir: Path,
    video_path: Path | None = None,
    video_fps: float = 1.0,
    images_dir: Path | None = None,
) -> None:
    """Populate <output>/images/ matching cameras.npz filenames and resolution."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    images_out_dir.mkdir(parents=True, exist_ok=True)

    if images_dir is not None:
        for name in filenames:
            src = images_dir / name
            if not src.is_file():
                src = images_dir / f"{Path(name).stem}.png"
            if not src.is_file():
                raise FileNotFoundError(f"Missing frame {name} in {images_dir}")
            dst = images_out_dir / name
            with Image.open(src) as im:
                if im.size == (target_w, target_h) and src.suffix.lower() == dst.suffix.lower():
                    shutil.copy2(src, dst)
                else:
                    _preprocess_pil_to_size(im, target_w, target_h).save(dst)
        return

    if video_path is None:
        raise ValueError("Provide either --video or --images_dir to populate images/.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or math.isnan(src_fps) or src_fps <= 0:
            src_fps = 30.0
        frame_interval = max(1, round(src_fps / video_fps))

        frame_idx = 0
        saved_idx = 0
        while saved_idx < len(filenames):
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % frame_interval == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil_img = _preprocess_pil_to_size(Image.fromarray(rgb), target_w, target_h)
                pil_img.save(images_out_dir / filenames[saved_idx])
                saved_idx += 1
            frame_idx += 1
    finally:
        cap.release()

    if saved_idx != len(filenames):
        raise RuntimeError(
            f"Extracted {saved_idx} frames from {video_path}, expected {len(filenames)} from cameras.npz"
        )


def write_colmap_sparse(
    sparse_dir: Path,
    filenames: list[str],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    image_hw: tuple[int, int],
    xyz: np.ndarray,
    rgb_u8: np.ndarray,
) -> None:
    """Write COLMAP sparse/0/{cameras.txt, images.txt, points3D.ply} compatible with 2DGS."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    height, width = int(image_hw[0]), int(image_hw[1])

    cameras_txt = sparse_dir / "cameras.txt"
    with open(cameras_txt, "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(filenames)}\n")
        for idx in range(len(filenames)):
            K = intrinsics[idx]
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            f.write(f"{idx + 1} PINHOLE {width} {height} {fx:.8f} {fy:.8f} {cx:.8f} {cy:.8f}\n")

    images_txt = sparse_dir / "images.txt"
    with open(images_txt, "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(filenames)}, mean observations per image: 0\n")
        for idx, name in enumerate(filenames):
            ext = extrinsics[idx]
            qvec = rotmat2qvec(ext[:3, :3])
            tvec = ext[:3, 3]
            f.write(
                f"{idx + 1} {qvec[0]:.10f} {qvec[1]:.10f} {qvec[2]:.10f} {qvec[3]:.10f} "
                f"{tvec[0]:.10f} {tvec[1]:.10f} {tvec[2]:.10f} {idx + 1} {name}\n\n"
            )

    storePly(str(sparse_dir / "points3D.ply"), xyz, rgb_u8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert VGGT output (cameras.npz + pointcloud.pcd + video/images) to COLMAP format for 2DGS."
    )
    parser.add_argument(
        "--vggt_dir",
        required=True,
        type=Path,
        help="VGGT output directory containing cameras.npz and pointcloud.pcd.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination COLMAP dataset directory (creates images/ and sparse/0/).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Source video file to extract frames from (used when --images_dir is omitted).",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=1.0,
        help="Frame sampling FPS used when VGGT processed --video (default: 1.0).",
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=None,
        help="Optional existing preprocessed images directory (e.g. output_tsdf/images).",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.005,
        help="Voxel downsample size for initial points3D.ply (0 disables, default: 0.005).",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=250000,
        help="Maximum initial 3D points in points3D.ply (default: 250000).",
    )
    args = parser.parse_args()

    cam_data = np.load(args.vggt_dir / "cameras.npz")
    filenames = [str(n) for n in cam_data["filenames"]]
    intrinsics = np.asarray(cam_data["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(cam_data["extrinsics"], dtype=np.float64)
    image_hw = tuple(int(v) for v in cam_data["image_size"])

    images_dir = args.images_dir
    if images_dir is None and (args.vggt_dir / "images").is_dir() and args.video is None:
        images_dir = args.vggt_dir / "images"

    print(f"Exporting {len(filenames)} frames ({image_hw[1]}x{image_hw[0]}) to {args.output / 'images'}...")
    export_frames(
        filenames=filenames,
        target_hw=image_hw,
        images_out_dir=args.output / "images",
        video_path=args.video,
        video_fps=args.video_fps,
        images_dir=images_dir,
    )

    pcd_path = args.vggt_dir / "pointcloud.pcd"
    print(f"Loading and downsampling {pcd_path}...")
    xyz, rgb_u8 = load_pcd_xyz_rgb(pcd_path)
    orig_n = len(xyz)
    xyz, rgb_u8 = downsample_point_cloud(
        xyz, rgb_u8, voxel_size=args.voxel_size, max_points=args.max_points
    )
    print(f"Downsampled point cloud: {orig_n} -> {len(xyz)} points")

    sparse_dir = args.output / "sparse" / "0"
    write_colmap_sparse(
        sparse_dir=sparse_dir,
        filenames=filenames,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        image_hw=image_hw,
        xyz=xyz,
        rgb_u8=rgb_u8,
    )
    print(f"Wrote COLMAP dataset to {args.output} ({sparse_dir})")


if __name__ == "__main__":
    main()
