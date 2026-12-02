import gc, json, os, shutil, subprocess, sys, time, zipfile

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
DRIVE_DIR = os.environ.get("PANCHAVATI_DRIVE_OUT", "")
OUT_DIR = os.path.join(WORK, "v25_photoreal_glbs")
SHAPES_DIR = "/tmp/prebuilt_shapes"
REPO_DIR = "/tmp/Hunyuan3D-2"
REFS_DIR = "/tmp/refs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SHAPES_DIR, exist_ok=True)
os.makedirs(REFS_DIR, exist_ok=True)

def sh(cmd, check=True):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode

# 1. Fetch 111 clean 3-view studio PNGs + 10 pre-built 30-step Colab shapes
if not os.path.exists(os.path.join(REFS_DIR, "manifest.json")):
    sh('curl -fsSL "https://github.com/mahabharattells/panchavati-3d-factory/releases/download/v25-refs/Panchavati_37_AllAssets_3View_Pack.zip" -o /tmp/refs.zip')
    sh(f"unzip -qo /tmp/refs.zip -d {REFS_DIR}")

sh('curl -fsSL "https://github.com/mahabharattells/panchavati-3d-factory/releases/download/v25-refs/completed_10_colab.zip" -o /tmp/completed_10.zip', check=False)
if os.path.exists("/tmp/completed_10.zip"):
    sh(f"unzip -qo /tmp/completed_10.zip -d {SHAPES_DIR}", check=False)

# 2. Clone Hunyuan3D-2 and install exact compatible packages (including pybind11 & ninja for Hunyuan3D-Paint!)
if not os.path.exists(REPO_DIR):
    sh(f"git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git {REPO_DIR}")

sh('pip install -q pybind11 ninja xatlas rembg onnxruntime kornia "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub==0.36.2" accelerate einops omegaconf safetensors trimesh pygltflib pymeshlab timm opencv-python-headless imageio pyyaml')
sh(f"pip install -q --no-deps -e {REPO_DIR}")

# 3. Compile Hunyuan3D-Paint CUDA rasterizer & differentiable renderer (strictly required for native PBR textures!)
sh(f"cd {REPO_DIR}/hy3dgen/texgen/custom_rasterizer && pip install -q --no-build-isolation .")
sh(f"cd {REPO_DIR}/hy3dgen/texgen/differentiable_renderer && python3 setup.py build_ext --inplace")
print("[OK] Hunyuan3D-Paint CUDA extensions compiled cleanly!", flush=True)

import torch, trimesh
from PIL import Image
sys.path.insert(0, REPO_DIR)
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover, DegenerateFaceRemover
from hy3dgen.texgen import Hunyuan3DPaintPipeline

n_gpus = torch.cuda.device_count()
shape_dev = "cuda:0" if n_gpus >= 1 else "cpu"
print(f"[GPU] Detected {n_gpus} CUDA device(s) -> using {shape_dev}", flush=True)

with open(os.path.join(REFS_DIR, "manifest.json")) as f:
    MANIFEST = json.load(f)

t0 = time.time()
pipe_shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2mv",
    subfolder="hunyuan3d-dit-v2-mv",
    use_safetensors=True,
    device=shape_dev,
)
print(f"[OK] Loaded Hunyuan3D-2mv shape pipeline in {time.time()-t0:.1f}s", flush=True)

t1 = time.time()
pipe_paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
print(f"[OK] Loaded Hunyuan3D-Paint native PBR texture pipeline in {time.time()-t1:.1f}s", flush=True)

floater_rm = FloaterRemover()
degen_rm = DegenerateFaceRemover()
reducer = FaceReducer()

ASSETS = list(MANIFEST.keys())
for idx, asset in enumerate(ASSETS, 1):
    out_glb = os.path.join(OUT_DIR, f"{asset}.glb")
    if os.path.exists(out_glb) and os.path.getsize(out_glb) > 600_000:
        print(f"[{idx}/{len(ASSETS)}] SKIP {asset} (already painted)", flush=True)
        continue

    info = MANIFEST[asset]
    views = {v: Image.open(os.path.join(REFS_DIR, "inputs_mv", asset, f"{v}.png")).convert("RGBA") for v in info["views"]}
    prebuilt_path = os.path.join(SHAPES_DIR, f"{asset}.glb")

    if os.path.exists(prebuilt_path) and os.path.getsize(prebuilt_path) > 50_000:
        print(f"\n[{idx}/{len(ASSETS)}] Loaded pre-built 24k-face 30-step 3-view shape for {asset}!", flush=True)
        mesh = trimesh.load(prebuilt_path, force="mesh")
    else:
        t_s = time.time()
        print(f"\n[{idx}/{len(ASSETS)}] Generating 30-step 3-view shape for {asset} ({list(views.keys())})...", flush=True)
        with torch.inference_mode():
            mesh = pipe_shape(
                image=views,
                num_inference_steps=30,
                octree_resolution=380,
                num_chunks=20000,
                generator=torch.manual_seed(42),
                output_type="trimesh",
            )[0]
        mesh = floater_rm(mesh)
        mesh = degen_rm(mesh)
        mesh = reducer(mesh, max_facenum=24000)
        print(f"  Shape done in {time.time()-t_s:.1f}s ({len(mesh.faces)} faces)", flush=True)

    # Native Hunyuan3D-Paint 360-degree PBR texturing
    torch.cuda.empty_cache()
    t_p = time.time()
    mesh = pipe_paint(mesh, image=views["front"])
    print(f"  Native Hunyuan3D-Paint PBR done in {time.time()-t_p:.1f}s", flush=True)

    mesh.export(out_glb)
    if DRIVE_DIR:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        shutil.copy2(out_glb, os.path.join(DRIVE_DIR, f"{asset}.glb"))
    print(f"  SAVED PAINTED GLB {out_glb} ({os.path.getsize(out_glb)/1024:.1f} KB)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

zip_path = os.path.join(WORK, "Panchavati_v25_All37_Photoreal_GLBs.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for asset in ASSETS:
        p = os.path.join(OUT_DIR, f"{asset}.glb")
        if os.path.exists(p):
            zf.write(p, f"{asset}.glb")
if DRIVE_DIR:
    os.makedirs(DRIVE_DIR, exist_ok=True)
    shutil.copy2(zip_path, os.path.join(DRIVE_DIR, os.path.basename(zip_path)))
print(f"\nALL 37 PAINTED MODELS DONE! Packed {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)
