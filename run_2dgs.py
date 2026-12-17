"""Unified 2DGS pipeline: convert VGGT output -> COLMAP, train 2DGS, extract mesh, and bake UV textures."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pipeline_utils import (  # noqa: E402
    bake_mesh_textures,
    load_pcd_xyz_rgb,
    resolve_frame_stems,
)
from scene.colmap_loader import rotmat2qvec  # noqa: E402
from scene.dataset_readers import storePly  # noqa: E402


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


def populate_colmap_images(
    vggt_images_dir: Path,
    colmap_images_dir: Path,
    filenames: list[str],
    target_hw: tuple[int, int],
) -> None:
    """Copy or resize VGGT preprocessed images/ into <colmap_dir>/images/ matching COLMAP names."""
    if not vggt_images_dir.is_dir():
        raise FileNotFoundError(
            f"Preprocessed VGGT images/ folder not found: {vggt_images_dir}. "
            "Run vggt/export_pcd.py without --no_save_rgbd."
        )

    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    colmap_images_dir.mkdir(parents=True, exist_ok=True)
    stems = resolve_frame_stems(filenames)

    for name, stem in zip(filenames, stems):
        src = vggt_images_dir / f"{stem}.png"
        if not src.is_file():
            src = vggt_images_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing preprocessed RGB frame for '{name}' in {vggt_images_dir}")

        dst = colmap_images_dir / name
        with Image.open(src) as im:
            if im.size == (target_w, target_h) and src.suffix.lower() == dst.suffix.lower():
                shutil.copy2(src, dst)
            else:
                _preprocess_pil_to_size(im, target_w, target_h).save(dst)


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


def prepare_colmap_dataset(
    vggt_dir: Path,
    colmap_dir: Path,
    cameras_prefix: str = "cameras",
    pcd_filename: str = "pointcloud.pcd",
    pcd_voxel_size: float = 0.005,
    max_init_points: int = 250000,
    seed: int = 42,
) -> int:
    """Convert VGGT cameras.npz + images/ + pointcloud.pcd into a COLMAP dataset."""
    cam_npz = vggt_dir / f"{cameras_prefix}.npz"
    pcd_path = vggt_dir / pcd_filename
    if not cam_npz.is_file():
        raise FileNotFoundError(f"Camera parameters not found: {cam_npz}")
    if not pcd_path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {pcd_path}")

    cam = np.load(cam_npz)
    filenames = [str(n) for n in cam["filenames"]]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(cam["extrinsics"], dtype=np.float64)
    if "image_size" in cam:
        target_hw = (int(cam["image_size"][0]), int(cam["image_size"][1]))
    else:
        target_hw = (int(cam["image_sizes"][0, 0]), int(cam["image_sizes"][0, 1]))

    print(f"Preparing COLMAP dataset in {colmap_dir} ({len(filenames)} views, {target_hw[1]}x{target_hw[0]})...")
    populate_colmap_images(
        vggt_images_dir=vggt_dir / "images",
        colmap_images_dir=colmap_dir / "images",
        filenames=filenames,
        target_hw=target_hw,
    )

    xyz_raw, rgb_raw = load_pcd_xyz_rgb(pcd_path)
    xyz_ds, rgb_ds = downsample_point_cloud(
        xyz_raw,
        rgb_raw,
        voxel_size=pcd_voxel_size,
        max_points=max_init_points,
        seed=seed,
    )
    print(f"Initial point cloud: {len(xyz_raw)} -> {len(xyz_ds)} points (voxel_size={pcd_voxel_size})")

    write_colmap_sparse(
        sparse_dir=colmap_dir / "sparse" / "0",
        filenames=filenames,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        image_hw=target_hw,
        xyz=xyz_ds,
        rgb_u8=rgb_ds,
    )
    return len(filenames)


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    """Execute a subprocess command and raise on non-zero exit."""
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end 2DGS from a VGGT output folder and automatically bake UV textures."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="VGGT output folder containing cameras.npz, pointcloud.pcd, and images/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output folder for colmap/, model/, mesh.ply, and textured_mesh.* (default: <input>/2dgs).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional source video or full-res image folder override for UV texture baking (auto-read from source_meta.json).",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=None,
        help="Video sampling FPS override when --video is set (auto-read from source_meta.json).",
    )
    parser.add_argument(
        "--cameras_prefix",
        default="cameras",
        help="Filename prefix for VGGT camera .npz (default: cameras).",
    )
    parser.add_argument(
        "--pcd_filename",
        default="pointcloud.pcd",
        help="Point cloud filename inside --input (default: pointcloud.pcd).",
    )
    parser.add_argument(
        "--pcd_voxel_size",
        type=float,
        default=0.005,
        help="Voxel downsample size for initial points3D.ply (default: 0.005).",
    )
    parser.add_argument(
        "--max_init_points",
        type=int,
        default=250000,
        help="Maximum initial points in points3D.ply (default: 250000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when subsampling points3D.ply (default: 42).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=30000,
        help="2DGS training iterations (default: 30000).",
    )
    parser.add_argument(
        "--lambda_dist",
        type=float,
        default=10.0,
        help="Depth distortion regularization weight (default: 10.0).",
    )
    parser.add_argument(
        "--lambda_normal",
        type=float,
        default=0.05,
        help="Normal consistency regularization weight (default: 0.05).",
    )
    parser.add_argument(
        "--depth_ratio",
        type=float,
        default=0.0,
        help="2DGS depth rendering ratio: 0.0 median, 1.0 expected (default: 0.0).",
    )
    parser.add_argument(
        "--densify_grad_threshold",
        type=float,
        default=0.0006,
        help="Densification gradient threshold (default: 0.0006).",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Use LLFF 1/8 train/test split during 2DGS training.",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.0025,
        help="Bounded TSDF voxel size in render.py mesh extraction (default: 0.0025).",
    )
    parser.add_argument(
        "--depth_trunc",
        type=float,
        default=2.5,
        help="Bounded TSDF max depth truncation in render.py (default: 2.5).",
    )
    parser.add_argument(
        "--sdf_trunc",
        type=float,
        default=-1.0,
        help="Bounded TSDF truncation distance (-1 uses 5.0 * voxel_size).",
    )
    parser.add_argument(
        "--num_cluster",
        type=int,
        default=50,
        help="Number of largest connected clusters to keep in render.py post-processing (default: 50).",
    )
    parser.add_argument(
        "--unbounded",
        action="store_true",
        help="Use unbounded TSDF mesh extraction in render.py.",
    )
    parser.add_argument(
        "--mesh_res",
        type=int,
        default=1024,
        help="Grid resolution for --unbounded mesh extraction (default: 1024).",
    )
    parser.add_argument(
        "--skip_train",
        action="store_true",
        help="Skip COLMAP regeneration (if already present) and 2DGS training.",
    )
    parser.add_argument(
        "--skip_render",
        action="store_true",
        help="Skip render.py mesh extraction and reuse existing extracted mesh.",
    )
    parser.add_argument(
        "--no_bake_texture",
        action="store_true",
        help="Skip automatic UV unwrapping and multi-view texture baking after mesh extraction.",
    )
    parser.add_argument(
        "--textured_prefix",
        default="textured_mesh",
        help="Filename prefix for UV-textured outputs (.obj/.mtl/.png/.glb, default: textured_mesh).",
    )
    parser.add_argument(
        "--tex_size",
        type=int,
        default=4096,
        help="UV texture atlas resolution (default: 4096).",
    )
    parser.add_argument(
        "--tex_gutter",
        type=float,
        default=4.0,
        help="UV chart gutter padding in pixels (default: 4.0).",
    )
    parser.add_argument(
        "--parallel_partitions",
        type=int,
        default=32,
        help="Parallel partition count for Open3D UV unwrapping (default: 32).",
    )
    parser.add_argument(
        "--occ_eps",
        type=float,
        default=0.015,
        help="Ray-hit occlusion tolerance in VGGT scene units (default: 0.015).",
    )
    parser.add_argument(
        "--angle_power",
        type=float,
        default=4.0,
        help="Grazing-angle weighting exponent for multi-view blending (default: 4.0).",
    )
    parser.add_argument(
        "--min_cos",
        type=float,
        default=0.15,
        help="Minimum camera-to-surface cosine angle for texture contribution (default: 0.15).",
    )
    parser.add_argument(
        "--no_orig_res",
        action="store_true",
        help="Use preprocessed VGGT images/ instead of transient original-resolution frames for texture baking.",
    )
    parser.add_argument(
        "--no_glb",
        action="store_true",
        help="Skip writing a .glb file alongside textured .obj/.mtl/.png.",
    )
    parser.add_argument(
        "--tex_device",
        default=None,
        help="PyTorch device for UV texture baking (default: cuda if available else cpu).",
    )
    args = parser.parse_args()

    input_dir = args.input.resolve()
    output_dir = (args.output if args.output is not None else input_dir / "2dgs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    colmap_dir = output_dir / "colmap"
    model_dir = output_dir / "model"

    colmap_ready = (colmap_dir / "sparse" / "0" / "cameras.txt").is_file() and (
        colmap_dir / "sparse" / "0" / "points3D.ply"
    ).is_file()
    if not args.skip_train or not colmap_ready:
        prepare_colmap_dataset(
            vggt_dir=input_dir,
            colmap_dir=colmap_dir,
            cameras_prefix=args.cameras_prefix,
            pcd_filename=args.pcd_filename,
            pcd_voxel_size=args.pcd_voxel_size,
            max_init_points=args.max_init_points,
            seed=args.seed,
        )

    if not args.skip_train:
        eval_iters = sorted({i for i in (7000, 15000, int(args.iterations)) if i <= int(args.iterations)})
        train_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "train.py"),
            "-s",
            str(colmap_dir),
            "-m",
            str(model_dir),
            "--iterations",
            str(args.iterations),
            "--lambda_dist",
            str(args.lambda_dist),
            "--lambda_normal",
            str(args.lambda_normal),
            "--depth_ratio",
            str(args.depth_ratio),
            "--densify_grad_threshold",
            str(args.densify_grad_threshold),
            "--test_iterations",
            *[str(i) for i in eval_iters],
            "--save_iterations",
            *[str(i) for i in eval_iters],
        ]
        if args.eval:
            train_cmd.append("--eval")
        _run_cmd(train_cmd, cwd=SCRIPT_DIR)

    if not args.skip_render:
        render_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "render.py"),
            "-m",
            str(model_dir),
            "-s",
            str(colmap_dir),
            "--iteration",
            str(args.iterations),
            "--skip_train",
            "--skip_test",
            "--num_cluster",
            str(args.num_cluster),
        ]
        if args.unbounded:
            render_cmd.extend(["--unbounded", "--mesh_res", str(args.mesh_res)])
        else:
            render_cmd.extend(["--voxel_size", str(args.voxel_size), "--depth_trunc", str(args.depth_trunc)])
            if args.sdf_trunc > 0:
                render_cmd.extend(["--sdf_trunc", str(args.sdf_trunc)])
        _run_cmd(render_cmd, cwd=SCRIPT_DIR)

    train_ours = model_dir / "train" / f"ours_{args.iterations}"
    mesh_name = "fuse_unbounded_post.ply" if args.unbounded else "fuse_post.ply"
    raw_mesh_path = train_ours / mesh_name
    if not raw_mesh_path.is_file():
        fallback_path = train_ours / mesh_name.replace("_post.ply", ".ply")
        if fallback_path.is_file():
            raw_mesh_path = fallback_path
        else:
            raise FileNotFoundError(
                f"Expected 2DGS mesh not found at {raw_mesh_path} (or {fallback_path})."
            )

    mesh_out_path = output_dir / "mesh.ply"
    if raw_mesh_path.resolve() != mesh_out_path.resolve():
        shutil.copy2(raw_mesh_path, mesh_out_path)
    print(f"2DGS mesh ready at {mesh_out_path} (source: {raw_mesh_path})")

    if not args.no_bake_texture:
        mesh = o3d.io.read_triangle_mesh(str(mesh_out_path))
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            raise RuntimeError(f"Loaded empty 2DGS mesh from {mesh_out_path}")
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        obj_p, mtl_p, tex_p, glb_p = bake_mesh_textures(
            vggt_dir=input_dir,
            mesh=mesh,
            output_dir=output_dir,
            prefix=args.textured_prefix,
            video_path=args.video,
            video_fps=args.video_fps,
            tex_size=args.tex_size,
            gutter=args.tex_gutter,
            parallel_partitions=args.parallel_partitions,
            occ_eps=args.occ_eps,
            angle_power=args.angle_power,
            min_cos=args.min_cos,
            use_depth_check=False,
            export_glb=not args.no_glb,
            prefer_orig=not args.no_orig_res,
            device=args.tex_device,
        )
        print(
            f"Saved UV-textured 2DGS mesh: {obj_p}, {mtl_p}, {tex_p}"
            + (f", {glb_p}" if glb_p else "")
        )


if __name__ == "__main__":
    main()
