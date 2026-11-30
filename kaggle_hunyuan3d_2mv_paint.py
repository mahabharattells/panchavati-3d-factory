import gc, json, os, subprocess, sys, time, zipfile

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
DRIVE_DIR = os.environ.get("PANCHAVATI_DRIVE_OUT", "")
OUT_DIR = os.path.join(WORK, "v25_photoreal_glbs")
REPO_DIR = "/tmp/Hunyuan3D-2"
REFS_DIR = "/tmp/refs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REFS_DIR, exist_ok=True)

def sh(cmd, check=True):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode

# 1. Fetch 60 clean 3-view studio PNGs
if not os.path.exists(os.path.join(REFS_DIR, "manifest.json")):
    sh('curl -fsSL "https://github.com/mahabharattells/panchavati-3d-factory/releases/download/v25-refs/Panchavati_37_AllAssets_3View_Pack.zip" -o /tmp/refs.zip')
    sh(f"unzip -qo /tmp/refs.zip -d {REFS_DIR}")

# 2. Clone Hunyuan3D-2 and install exact compatible packages
if not os.path.exists(REPO_DIR):
    sh(f"git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git {REPO_DIR}")

sh('pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub==0.36.2" accelerate einops omegaconf safetensors trimesh pygltflib pymeshlab timm opencv-python-headless imageio pyyaml')
sh(f"pip install -q --no-deps -e {REPO_DIR}")

# 3. Compile Hunyuan3D-Paint CUDA rasterizer & differentiable renderer
paint_ready = False
try:
    sh(f"cd {REPO_DIR}/hy3dgen/texgen/custom_rasterizer && pip install -q --no-build-isolation .")
    sh(f"cd {REPO_DIR}/hy3dgen/texgen/differentiable_renderer && python3 setup.py build_ext --inplace")
    paint_ready = True
    print("[OK] Hunyuan3D-Paint CUDA extensions compiled successfully!", flush=True)
except Exception as e:
    print(f"[WARN] Paint CUDA extension build failed ({e}); will still generate 30-step octree-380 3-view shapes!", flush=True)

import torch
from PIL import Image
sys.path.insert(0, REPO_DIR)
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover, DegenerateFaceRemover

n_gpus = torch.cuda.device_count()
shape_dev = "cuda:0" if n_gpus >= 1 else "cpu"
paint_dev = "cuda:1" if n_gpus >= 2 else shape_dev
print(f"[GPU] Detected {n_gpus} CUDA device(s) -> shape={shape_dev}, paint={paint_dev}", flush=True)

with open(os.path.join(REFS_DIR, "manifest.json")) as f:
    MANIFEST = json.load(f)

# Load 30-step full Hunyuan3D-2mv shape pipeline
t0 = time.time()
pipe_shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2mv",
    subfolder="hunyuan3d-dit-v2-mv",
    use_safetensors=True,
    device=shape_dev,
)
print(f"[OK] Loaded Hunyuan3D-2mv shape pipeline in {time.time()-t0:.1f}s", flush=True)

pipe_paint = None
if paint_ready:
    try:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        t1 = time.time()
        pipe_paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
        if hasattr(pipe_paint, "to"):
            pipe_paint.to(paint_dev)
        print(f"[OK] Loaded Hunyuan3D-Paint PBR pipeline in {time.time()-t1:.1f}s", flush=True)
    except Exception as e:
        print(f"[WARN] Could not load Hunyuan3D-Paint ({e}); continuing with shape-only.", flush=True)
        pipe_paint = None

floater_rm = FloaterRemover()
degen_rm = DegenerateFaceRemover()
reducer = FaceReducer()

ASSETS = list(MANIFEST.keys())
for idx, asset in enumerate(ASSETS, 1):
    out_glb = os.path.join(OUT_DIR, f"{asset}.glb")
    if os.path.exists(out_glb) and os.path.getsize(out_glb) > 50_000:
        print(f"[{idx}/{len(ASSETS)}] SKIP {asset} (already done)", flush=True)
        continue

    info = MANIFEST[asset]
    views = {v: Image.open(os.path.join(REFS_DIR, "inputs_mv", asset, f"{v}.png")).convert("RGBA") for v in info["views"]}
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

    # Clean & reduce to crisp game-ready high-detail polycount before PBR painting
    mesh = floater_rm(mesh)
    mesh = degen_rm(mesh)
    mesh = reducer(mesh, max_facenum=24000)
    print(f"  Shape done in {time.time()-t_s:.1f}s ({len(mesh.faces)} faces)", flush=True)

    if pipe_paint is not None:
        try:
            torch.cuda.empty_cache()
            t_p = time.time()
            # Pass crisp front RGBA image to Hunyuan3D-Paint for seamless 360 PBR texture generation
            mesh = pipe_paint(mesh, image=views["front"])
            print(f"  PBR Paint done in {time.time()-t_p:.1f}s", flush=True)
        except Exception as pe:
            print(f"  [WARN] Paint failed for {asset} ({pe}); saving clean untextured shape.", flush=True)

    mesh.export(out_glb)
    if DRIVE_DIR:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        import shutil; shutil.copy2(out_glb, os.path.join(DRIVE_DIR, f"{asset}.glb"))
    print(f"  SAVED {out_glb} ({os.path.getsize(out_glb)/1024:.1f} KB)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

# Pack all 20 photorealistic GLBs into a single zip in /kaggle/working
zip_path = os.path.join(WORK, "Panchavati_v25_All37_Photoreal_GLBs.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for asset in ASSETS:
        p = os.path.join(OUT_DIR, f"{asset}.glb")
        if os.path.exists(p):
            zf.write(p, f"{asset}.glb")
if DRIVE_DIR:
    os.makedirs(DRIVE_DIR, exist_ok=True)
    import shutil; shutil.copy2(zip_path, os.path.join(DRIVE_DIR, os.path.basename(zip_path)))
print(f"\nALL DONE! Packed {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)
