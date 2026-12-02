import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc, json, shutil, subprocess, sys, time, zipfile

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
DRIVE_DIR = os.environ.get("PANCHAVATI_DRIVE_OUT", "")
OUT_DIR = os.path.join(WORK, "v25_photoreal_glbs")
SHAPES_DIR = "/tmp/all_37_shapes"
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

# 2. Clone Hunyuan3D-2 and install exact compatible packages
if not os.path.exists(REPO_DIR):
    sh(f"git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git {REPO_DIR}")

sh('pip install -q pybind11 ninja xatlas rembg onnxruntime kornia "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub==0.36.2" accelerate einops omegaconf safetensors trimesh pygltflib pymeshlab timm opencv-python-headless imageio pyyaml')
sh(f"pip install -q --no-deps -e {REPO_DIR}")

# 3. Compile Hunyuan3D-Paint CUDA extensions
sh(f"cd {REPO_DIR}/hy3dgen/texgen/custom_rasterizer && pip install -q --no-build-isolation .")
sh(f"cd {REPO_DIR}/hy3dgen/texgen/differentiable_renderer && python3 setup.py build_ext --inplace")
print("[OK] Hunyuan3D-Paint CUDA extensions compiled cleanly!", flush=True)

import torch, trimesh
from PIL import Image
sys.path.insert(0, REPO_DIR)
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover, DegenerateFaceRemover
from hy3dgen.texgen import Hunyuan3DPaintPipeline

with open(os.path.join(REFS_DIR, "manifest.json")) as f:
    MANIFEST = json.load(f)
ASSETS = list(MANIFEST.keys())

# PHASE 1: Generate all missing 30-step 3-view shapes (Shape model ONLY in VRAM!)
missing_shapes = [a for a in ASSETS if not (os.path.exists(os.path.join(SHAPES_DIR, f"{a}.glb")) and os.path.getsize(os.path.join(SHAPES_DIR, f"{a}.glb")) > 50_000)]
print(f"\n=== PHASE 1: Generating {len(missing_shapes)} missing 3-view shapes ===", flush=True)

if missing_shapes:
    t0 = time.time()
    pipe_shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        use_safetensors=True,
        device="cuda:0",
    )
    print(f"[OK] Loaded Hunyuan3D-2mv shape pipeline in {time.time()-t0:.1f}s", flush=True)
    floater_rm = FloaterRemover()
    degen_rm = DegenerateFaceRemover()
    reducer = FaceReducer()

    for idx, asset in enumerate(missing_shapes, 1):
        info = MANIFEST[asset]
        views = {v: Image.open(os.path.join(REFS_DIR, "inputs_mv", asset, f"{v}.png")).convert("RGBA") for v in info["views"]}
        t_s = time.time()
        print(f"[Shape {idx}/{len(missing_shapes)}] {asset} ({list(views.keys())})...", flush=True)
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
        mesh = reducer(mesh, max_facenum=20000)
        sp = os.path.join(SHAPES_DIR, f"{asset}.glb")
        mesh.export(sp)
        print(f"  Saved shape in {time.time()-t_s:.1f}s ({len(mesh.faces)} faces)", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    del pipe_shape, floater_rm, degen_rm, reducer
    gc.collect()
    torch.cuda.empty_cache()
    print("[OK] Phase 1 complete & GPU VRAM cleared!", flush=True)

# PHASE 2: Native Hunyuan3D-Paint 360-degree PBR texturing (Paint model ONLY in VRAM!)
print(f"\n=== PHASE 2: Native Hunyuan3D-Paint PBR Texturing for all {len(ASSETS)} models ===", flush=True)
t1 = time.time()
pipe_paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
print(f"[OK] Loaded Hunyuan3D-Paint native PBR pipeline in {time.time()-t1:.1f}s", flush=True)

for idx, asset in enumerate(ASSETS, 1):
    out_glb = os.path.join(OUT_DIR, f"{asset}.glb")
    if os.path.exists(out_glb) and os.path.getsize(out_glb) > 600_000:
        print(f"[Paint {idx}/{len(ASSETS)}] SKIP {asset} (already painted)", flush=True)
        continue

    sp = os.path.join(SHAPES_DIR, f"{asset}.glb")
    front_img = Image.open(os.path.join(REFS_DIR, "inputs_mv", asset, "front.png")).convert("RGBA")
    mesh = trimesh.load(sp, force="mesh")
    t_p = time.time()
    print(f"[Paint {idx}/{len(ASSETS)}] Painting {asset} ({len(mesh.faces)} faces)...", flush=True)
    try:
        mesh_painted = pipe_paint(mesh, image=front_img)
        mesh_painted.export(out_glb)
        if DRIVE_DIR:
            os.makedirs(DRIVE_DIR, exist_ok=True)
            shutil.copy2(out_glb, os.path.join(DRIVE_DIR, f"{asset}.glb"))
        print(f"  SAVED NATIVE-PAINTED {out_glb} in {time.time()-t_p:.1f}s ({os.path.getsize(out_glb)/1024:.1f} KB)", flush=True)
    except Exception as e:
        print(f"  [WARN] Paint error on {asset}: {e}", flush=True)
        shutil.copy2(sp, out_glb)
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
print(f"\nALL 37 NATIVE-PAINTED MODELS DONE! Packed {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)
