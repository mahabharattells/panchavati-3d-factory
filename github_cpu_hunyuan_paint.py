import gc
import json
import os
import subprocess
import sys
import time
import zipfile

ASSET = os.environ["ASSET"]
REPO_DIR = "/tmp/Hunyuan3D-2"
REFS_DIR = "/tmp/refs"
SHAPES_DIR = "/tmp/shapes"
OUT_DIR = "/tmp/out_glbs"
os.makedirs(REFS_DIR, exist_ok=True)
os.makedirs(SHAPES_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def sh(cmd, check=True):
    print(f"\n>>> {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode


def patch_file(path, replacements):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
        else:
            print(f"[WARN] Pattern not found in {path}: {old[:60]}", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# 1. Fetch 3-view pack + 10 pre-built 24k-tri Colab shapes
if not os.path.exists(os.path.join(REFS_DIR, "manifest.json")):
    sh('curl -fsSL "https://github.com/mahabharattells/panchavati-3d-factory/releases/download/v25-refs/Panchavati_37_AllAssets_3View_Pack.zip" -o /tmp/refs.zip')
    sh(f"unzip -qo /tmp/refs.zip -d {REFS_DIR}")

sh('curl -fsSL "https://github.com/mahabharattells/panchavati-3d-factory/releases/download/v25-refs/completed_10_colab.zip" -o /tmp/completed_10.zip', check=False)
if os.path.exists("/tmp/completed_10.zip"):
    sh(f"unzip -qo /tmp/completed_10.zip -d {SHAPES_DIR}", check=False)

# 2. Re-engineer Hunyuan3D-Paint for pure CPU execution
print("=== Re-engineering Hunyuan3D-Paint for Pure CPU ===", flush=True)

# 2a. Patch custom_rasterizer to compile with CppExtension (zero CUDA)
cr_dir = os.path.join(REPO_DIR, "hy3dgen/texgen/custom_rasterizer")
patch_file(
    os.path.join(cr_dir, "lib/custom_rasterizer_kernel/rasterizer.h"),
    [
        ("#include <ATen/cuda/CUDAContext.h> // For CUDA context", "#ifndef __host__\n#define __host__\n#define __device__\n#endif"),
        ("#include <ATen/cuda/CUDAContext.h>", "#ifndef __host__\n#define __host__\n#define __device__\n#endif"),
    ],
)
patch_file(
    os.path.join(cr_dir, "lib/custom_rasterizer_kernel/rasterizer.cpp"),
    [
        (
            "return rasterize_image_gpu(V, F, D, width, height, occlusion_truncation, use_depth_prior);",
            "return rasterize_image_cpu(V, F, D, width, height, occlusion_truncation, use_depth_prior);",
        ),
    ],
)
with open(os.path.join(cr_dir, "setup.py"), "w", encoding="utf-8") as f:
    f.write(
        """from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension

custom_rasterizer_module = CppExtension(
    'custom_rasterizer_kernel',
    [
        'lib/custom_rasterizer_kernel/rasterizer.cpp',
        'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
    ],
    extra_compile_args=['-O3'],
)

setup(
    packages=find_packages(),
    version='0.1',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=[custom_rasterizer_module],
    cmdclass={'build_ext': BuildExtension},
)
"""
    )

# Compile both pure-CPU C++ extensions
sh(f"cd {cr_dir} && pip install --no-build-isolation --no-deps .")
sh(f"cd {REPO_DIR}/hy3dgen/texgen/differentiable_renderer && python3 setup.py build_ext --inplace")
print("[OK] Pure-CPU custom_rasterizer & mesh_processor compiled cleanly!", flush=True)

# 2b. Patch texgen Python modules for CPU + float32
patch_file(
    os.path.join(REPO_DIR, "hy3dgen/texgen/pipelines.py"),
    [
        ("self.device = 'cuda'", "self.device = 'cpu'"),
        ("self.render_size = 2048", "self.render_size = 1024"),
        ("self.texture_size = 2048", "self.texture_size = 1024"),
        (
            "self.render = MeshRender(\n            default_resolution=self.config.render_size,\n            texture_size=self.config.texture_size)",
            "self.render = MeshRender(\n            default_resolution=self.config.render_size,\n            texture_size=self.config.texture_size,\n            device=self.config.device)",
        ),
        ("torch.cuda.empty_cache()", "if torch.cuda.is_available(): torch.cuda.empty_cache()"),
    ],
)
patch_file(
    os.path.join(REPO_DIR, "hy3dgen/texgen/utils/dehighlight_utils.py"),
    [
        ("torch_dtype=torch.float16,", "torch_dtype=torch.float32,"),
        ("self.pipeline = pipeline.to(self.device, torch.float16)", "self.pipeline = pipeline.to(self.device, torch.float32)"),
    ],
)
patch_file(
    os.path.join(REPO_DIR, "hy3dgen/texgen/utils/multiview_utils.py"),
    [
        ("torch_dtype=torch.float16)", "torch_dtype=torch.float32)"),
        ("num_inference_steps=30", "num_inference_steps=15"),
    ],
)
patch_file(
    os.path.join(REPO_DIR, "hy3dgen/texgen/hunyuanpaint/pipeline.py"),
    [
        (").to('cuda')", ").to(self._execution_device)"),
        ('.half().to("cuda")', ".to(device=self._execution_device, dtype=self.vae.dtype)"),
        ("device='cuda'", "device=device"),
    ],
)
patch_file(
    os.path.join(REPO_DIR, "hy3dgen/texgen/hunyuanpaint/unet/modules.py"),
    [
        ("position = position.half()", "position = position.float()"),
    ],
)

import torch
import trimesh
from PIL import Image

torch.set_num_threads(os.cpu_count() or 4)
sys.path.insert(0, REPO_DIR)

with open(os.path.join(REFS_DIR, "manifest.json")) as f:
    MANIFEST = json.load(f)

info = MANIFEST[ASSET]
shape_path = os.path.join(SHAPES_DIR, f"{ASSET}.glb")

# PHASE 1: Generate 24k-tri 3-view shape if not already pre-built from Colab
if not (os.path.exists(shape_path) and os.path.getsize(shape_path) > 50_000):
    print(f"\n=== [{ASSET}] PHASE 1: Generating 24k-tri 3-view shape on CPU ===", flush=True)
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    t0 = time.time()
    pipe_shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv-turbo",
        use_safetensors=True,
        device="cpu",
        dtype=torch.float32,
    )
    pipe_shape.to(dtype=torch.float32)
    views = {
        v: Image.open(os.path.join(REFS_DIR, f"inputs_mv/{ASSET}/{v}.png")).convert("RGBA")
        for v in info["views"]
    }
    with torch.inference_mode(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        mesh = pipe_shape(
            image=views,
            num_inference_steps=10,
            octree_resolution=320,
            num_chunks=8000,
            generator=torch.manual_seed(42),
            output_type="trimesh",
        )[0]
    # Pure trimesh postprocessing (avoids headless Ubuntu pymeshlab PLY plugin bug)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: len(m.faces))
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > 24000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=24000)
        except Exception as e:
            print(f"[WARN] simplify_quadric_decimation fallback ({e}), using raw", flush=True)
    mesh.export(shape_path)
    print(f"[{ASSET}] Shape ready: {len(mesh.faces)} faces in {time.time()-t0:.1f}s", flush=True)
    del pipe_shape, mesh
    gc.collect()
else:
    print(f"[{ASSET}] Using pre-built 24k-tri Colab shape: {shape_path}", flush=True)

# PHASE 2: Native CPU-Reengineered Hunyuan3D-Paint
print(f"\n=== [{ASSET}] PHASE 2: Native CPU Hunyuan3D-Paint (1024px 360 PBR) ===", flush=True)
from hy3dgen.texgen import Hunyuan3DPaintPipeline

t1 = time.time()
pipe_paint = Hunyuan3DPaintPipeline.from_pretrained(
    "tencent/Hunyuan3D-2",
    subfolder="hunyuan3d-paint-v2-0-turbo",
)
print(f"[{ASSET}] Hunyuan3D-Paint loaded on CPU in {time.time()-t1:.1f}s", flush=True)

loaded = trimesh.load(shape_path, force="mesh")
if isinstance(loaded, trimesh.Scene):
    loaded = trimesh.util.concatenate(
        [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
    )

front_img = Image.open(os.path.join(REFS_DIR, f"inputs_mv/{ASSET}/front.png")).convert("RGBA")

t2 = time.time()
with torch.inference_mode():
    textured_mesh = pipe_paint(loaded, image=front_img)

out_glb = os.path.join(OUT_DIR, f"{ASSET}.glb")
textured_mesh.export(out_glb)
size_kb = os.path.getsize(out_glb) / 1024
print(
    f"[DONE] {ASSET}.glb painted natively on CPU! {len(textured_mesh.faces)} faces, {size_kb:.1f} KB in {time.time()-t2:.1f}s",
    flush=True,
)
