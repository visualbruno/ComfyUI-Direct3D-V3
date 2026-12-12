"""ComfyUI nodes for Direct3D-V3: refine a coarse mesh into a detailed one, guided by a reference image."""

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

from .direct3d.models import int8
from .direct3d.pipeline import DEFAULT_MAX_TOKENS, DEFAULT_TARGET_FACES, RESOLUTIONS, Direct3DV3Pipeline, free_memory
from .direct3d.utils.image import prepare_image

log = logging.getLogger("ComfyUI-Direct3D-V3")

MODEL_FOLDER = "direct3d_v3"
folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))

# Models offered in the loader even before they are downloaded: folder name -> Hugging Face repository.
# 1.1 (22 blocks, BF16) gives finer detail on many inputs; 1.0 (17 blocks, FP16) is kept for comparison.
HF_MODELS = {
    "Direct3D-V3-1.1-INT8": "visualbruno/Direct3D-V3-1.1-int8",
    "Direct3D-V3-1.1": "wushuang98/Direct3D-V3-1.1",
    "Direct3D-V3-INT8": "MostAadTech/Direct3D-V3-INT8",
    "Direct3D-V3": "wushuang98/Direct3D-V3",
}
DEFAULT_MODEL = "Direct3D-V3-1.1-INT8"
DINOV3 = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINOV3_MIRROR = "visualbruno/dinov3-vith16plus-pretrain-lvd1689m"  # ungated, byte-identical copy of DINOV3
BIREFNET = "ZhengPeng7/BiRefNet"
PRECISIONS = {
    "auto": None,  # keep what the checkpoint stores: INT8 / FP8 stay quantized, FP32 / FP16 run in FP16 (BF16 for 1.1)
    "fp16": False,  # expand quantized weights to the compute dtype (more VRAM, slightly faster)
    "fp8": True,  # store full-precision checkpoints in FP8 (half the VRAM of FP16, less accurate than INT8)
}
OFFLOAD_MODES = ("model", "disk", "none")
# VRAM freed from other ComfyUI models before generating, by output resolution (measured peaks plus headroom).
VRAM_REQUIRED = {512: 6 * 1024**3, 1024: 11 * 1024**3, 1536: 12 * 1024**3}

Direct3DModel = IO.Custom("DIRECT3D_V3_MODEL")


def _model_stages(path):
    """Return the resolutions whose weights are present in a model folder (empty if it is not one)."""
    try:
        index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    return tuple(
        stage for stage in RESOLUTIONS
        if (path / index.get(f"shape_transformers_{stage}", f"shape_transformers_{stage}") / "model.safetensors").is_file()
    )


def _local_models():
    """Map folder name -> path for every Direct3D-V3 model under the configured direct3d_v3 folders."""
    found = {}
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        root = Path(root)
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name not in found and _model_stages(child):
                found[child.name] = child
    return found


def _ensure_model(name):
    """Return the folder of model ``name``, downloading it from Hugging Face first if needed."""
    path = _local_models().get(name)
    if path is not None:
        return path
    if name not in HF_MODELS:
        raise FileNotFoundError(f"Direct3D-V3 model folder '{name}' not found in models/{MODEL_FOLDER}/")
    from huggingface_hub import snapshot_download

    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / name
    log.info("Downloading %s to %s", HF_MODELS[name], target)
    snapshot_download(HF_MODELS[name], local_dir=target)
    if not _model_stages(target):
        raise FileNotFoundError(f"Download of {HF_MODELS[name]} to {target} is incomplete")
    return target


def _in_hf_cache(repo_id):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)


def _image_encoder(path, choice):
    """Pick the DINOv3 image encoder: None lets the pipeline use the folder listed in model_index.json."""
    if choice != "auto":
        return choice
    index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
    entry = index.get("image_encoder")
    if isinstance(entry, str) and entry.startswith("./"):
        if (path / entry).is_dir():
            return None
    elif entry != DINOV3:
        return None
    # The model has no image_encoder folder (the INT8 repository ships none), or names Meta's DINOv3,
    # which is a gated repository: use a cached copy of it, else the ungated mirror.
    return DINOV3 if _in_hf_cache(DINOV3) else DINOV3_MIRROR


def _is_int8(path, stage):
    from safetensors import safe_open

    index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
    weights = path / index.get(f"shape_transformers_{stage}", f"shape_transformers_{stage}") / "model.safetensors"
    with safe_open(weights, "pt") as handle:
        return any(key.endswith(int8.Q_SUFFIX) for key in handle.keys())


def _to_pil(image, mask):
    """Convert one ComfyUI IMAGE item (H, W, C) and optional MASK (H, W) to PIL.

    A mask (foreground = 1) or a 4th image channel becomes the alpha channel. Without either,
    the image is returned as RGB and the foreground is segmented with BiRefNet.
    """
    pixels = (image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    if mask is None:
        if pixels.shape[-1] == 4:
            return Image.fromarray(pixels, "RGBA")
        return Image.fromarray(pixels[..., :3], "RGB")
    height, width = pixels.shape[:2]
    if mask.shape[-2:] != (height, width):
        mask = F.interpolate(mask[None, None].float(), size=(height, width), mode="bilinear")[0, 0]
    alpha = (mask.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(np.dstack((pixels[..., :3], alpha)), "RGBA")


def _mesh_items(mesh):
    """Split a ComfyUI MESH batch (possibly zero-padded) into trimesh objects."""
    items = []
    for index in range(mesh.vertices.shape[0]):
        vertices, faces = mesh.vertices[index], mesh.faces[index]
        if mesh.vertex_counts is not None:
            vertices = vertices[: int(mesh.vertex_counts[index])]
            faces = faces[: int(mesh.face_counts[index])]
        items.append(
            trimesh.Trimesh(vertices.float().cpu().numpy(), faces.long().cpu().numpy(), process=False)
        )
    return items


MESH_EXTENSIONS = (".obj", ".glb", ".gltf", ".ply", ".stl", ".off")


def _input_meshes():
    """Mesh files under ComfyUI's input folder (including input/3d), relative to it with forward slashes."""
    root = Path(folder_paths.get_input_directory())
    if not root.is_dir():
        return []
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in MESH_EXTENSIONS
    )


def _mesh_path(mesh_file, path):
    if path.strip():
        return Path(path.strip().strip('"')).expanduser()
    if not mesh_file or mesh_file == "none":
        raise ValueError("Choose a mesh file, upload one, or enter a path.")
    return Path(folder_paths.get_annotated_filepath(mesh_file))


class Direct3DV3LoadMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3LoadMesh",
            display_name="Load Mesh",
            category="Direct3D-V3",
            description=(
                "Loads a triangle mesh (OBJ, GLB, glTF, PLY, STL, OFF) as a MESH, e.g. a coarse mesh for "
                "Direct3D-V3 Refine Mesh. All parts of a scene are merged with their transforms applied; "
                "coordinates are kept as stored in the file."
            ),
            inputs=[
                IO.Combo.Input("mesh_file", options=["none", *_input_meshes()], upload=IO.UploadType.model,
                               tooltip="A mesh file in ComfyUI's input folder (or input/3d)."),
                IO.String.Input("path", default="", optional=True,
                                tooltip="Absolute path to a mesh file anywhere on disk. Overrides mesh_file."),
            ],
            outputs=[IO.Mesh.Output(display_name="mesh")],
        )

    @classmethod
    def validate_inputs(cls, mesh_file, path="", **kwargs):
        if path and path.strip():
            source = Path(path.strip().strip('"')).expanduser()
            if source.suffix.lower() not in MESH_EXTENSIONS:
                return f"Unsupported mesh format: {source.suffix} (use {', '.join(MESH_EXTENSIONS)})"
            return True if source.is_file() else f"Mesh file not found: {source}"
        if mesh_file and mesh_file != "none" and not folder_paths.exists_annotated_filepath(mesh_file):
            return f"Mesh file not found: {mesh_file}"
        return True

    @classmethod
    def fingerprint_inputs(cls, mesh_file, path="", **kwargs):
        # Reload when the file changes on disk, not only when the selection changes.
        try:
            source = _mesh_path(mesh_file, path or "")
            return f"{source}:{source.stat().st_mtime_ns}"
        except (OSError, ValueError):
            return f"{mesh_file}:{path}"

    @classmethod
    def execute(cls, mesh_file, path="") -> IO.NodeOutput:
        source = _mesh_path(mesh_file, path or "")
        mesh = trimesh.load(source, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError(f"{source} contains no triangles.")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError(f"{source} contains invalid vertices or face indices.")
        log.info("Loaded %s: %d vertices, %d faces", source, len(vertices), len(faces))
        return IO.NodeOutput(Types.MESH(torch.from_numpy(vertices)[None], torch.from_numpy(faces)[None]))


class Direct3DV3ModelLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list(dict.fromkeys([*HF_MODELS, *_local_models()]))
        return IO.Schema(
            node_id="Direct3DV3ModelLoader",
            display_name="Load Direct3D-V3 Model",
            category="Direct3D-V3",
            description=(
                "Prepares a Direct3D-V3 model from a folder in models/direct3d_v3/. Models listed here but not "
                "downloaded yet are fetched from Hugging Face into that folder. Stage weights are only read "
                "when a generation needs them."
            ),
            inputs=[
                IO.Combo.Input(
                    "model", options=models, default=DEFAULT_MODEL,
                    tooltip=f"Folder in models/{MODEL_FOLDER}/. Direct3D-V3-1.1 is the newer version (finer detail on "
                            "many inputs); Direct3D-V3 is version 1.0. INT8 models are 1.7 GB (1.1) or 1.3 GB (1.0) "
                            "per stage; the originals are 6 GB (1.1) or 5 GB (1.0) per stage.",
                ),
                IO.Combo.Input(
                    "precision", options=list(PRECISIONS), default="auto",
                    tooltip="auto: keep the stored format (INT8 stays INT8; full-precision runs in FP16, or BF16 for 1.1 models). "
                            "fp16: expand quantized weights to FP16 (BF16 for 1.1 models; about 1 GB more VRAM). "
                            "fp8: store full-precision weights in FP8 (less accurate than INT8; not for INT8 models).",
                ),
                IO.Combo.Input(
                    "offload", options=list(OFFLOAD_MODES), default="model",
                    tooltip="model: models wait in RAM and only the active one is on the GPU. "
                            "disk: models are read from disk when needed and freed after (least RAM, slower). "
                            "none: every stage stays on the GPU (fastest, needs the most VRAM).",
                ),
                IO.Combo.Input(
                    "image_encoder", options=["auto", DINOV3], default="auto",
                    tooltip="auto: the model's image_encoder folder; if it is missing, a cached DINOv3, "
                            f"else DINOv3 is downloaded from {DINOV3_MIRROR} (no Hugging Face login needed).",
                ),
            ],
            outputs=[Direct3DModel.Output(display_name="direct3d_model")],
        )

    @classmethod
    def execute(cls, model, precision, offload, image_encoder) -> IO.NodeOutput:
        path = _ensure_model(model)
        stages = _model_stages(path)
        fp8 = PRECISIONS[precision]
        if fp8 and _is_int8(path, stages[0]):
            raise ValueError(f"{model} is already INT8, which is more accurate than FP8. Use precision 'auto'.")
        encoder = _image_encoder(path, image_encoder)
        cached = (encoder is None or _in_hf_cache(encoder)) and _in_hf_cache(BIREFNET)
        log.info("Loading Direct3D-V3 from %s (stages %s, offload %s)", path, stages, offload)
        pipeline = Direct3DV3Pipeline.from_pretrained(
            str(path), stages=stages, offload=offload, fp8=fp8, image_encoder=encoder,
            # Skip Hugging Face update checks when every helper model is already cached.
            local_files_only=cached,
        )
        pipeline.to(mm.get_torch_device())
        return IO.NodeOutput(pipeline)


def _refine_inputs():
    """Inputs shared by the single-view and multiview refine nodes."""
    return [
        Direct3DModel.Input("direct3d_model"),
        IO.Image.Input("image", tooltip="Front reference image. Each batch item produces one mesh."),
        IO.Mesh.Input("coarse_mesh", tooltip="Coarse mesh aligned with the image, e.g. VecShape's output. "
                                             "A batch must have one mesh or one per image."),
        IO.Combo.Input("resolution", options=[str(r) for r in RESOLUTIONS], default="1024",
                       tooltip="Final voxel resolution. 1536 needs about 12 GB of VRAM and takes much longer."),
        IO.Combo.Input("start_from", options=[str(r) for r in RESOLUTIONS], default=str(RESOLUTIONS[0]),
                       tooltip="First stage. 512 runs the full cascade (512 → … → resolution), as the "
                               "model was designed. A higher value skips the lower stages and voxelizes "
                               "the coarse mesh directly at that stage: faster, but the coarse mesh must "
                               "already be close to the final shape."),
        IO.Int.Input("seed", default=2026, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                     tooltip="Batch item i uses seed + i."),
        IO.Int.Input("steps", default=15, min=1, max=100, tooltip="Sampling steps for every stage."),
        IO.Float.Input("guidance_scale", default=4.0, min=0.0, max=20.0, step=0.1, round=0.01,
                       tooltip="Classifier-free guidance for every stage. 1 or less runs one pass "
                               "per step instead of two (about twice as fast)."),
        IO.Int.Input("target_faces", default=DEFAULT_TARGET_FACES, min=0, max=50_000_000, step=10_000,
                     tooltip="Simplify the final mesh to this many triangles (minimum 10000). "
                             "0 keeps every triangle."),
        IO.Int.Input("max_tokens", default=DEFAULT_MAX_TOKENS, min=1000, max=1_000_000, step=1000,
                     advanced=True,
                     tooltip="Maximum sparse voxel patches per stage. Lower it if you run out of VRAM; "
                             "the mesh may lose fine surface detail."),
        IO.Float.Input("mc_threshold", default=-1.0, min=-1.0, max=1.0, step=0.01, round=0.001,
                       advanced=True,
                       tooltip="Surface extraction threshold for every stage. -1 uses each stage's own "
                               "value (0.1 at 512, 0 above)."),
        IO.Mask.Input("mask", optional=True,
                      tooltip="Foreground mask (white = object). Without one (and without an alpha "
                              "channel), the foreground is segmented with BiRefNet. Load Image's MASK is "
                              "inverted alpha; pass it through Invert Mask."),
    ]


def _item(batch, index):
    """Item index of an IMAGE / MASK batch, cycling when the batch is shorter (a single item is reused)."""
    if batch is None:
        return None
    if batch.dim() == 2:  # one MASK without a batch dimension
        return batch
    return batch[index % batch.shape[0]]


def _foreground(pipe, image, mask):
    source = _to_pil(image, mask)
    return source if source.mode == "RGBA" else pipe.remove_background(source)


def _preview(foreground):
    # prepare_image returns BGR (the channel order the model was trained with); show it as RGB.
    return prepare_image(foreground)[0].permute(1, 2, 0)[..., [2, 1, 0]].float()


def _refine(pipe, image, coarse_mesh, resolution, start_from, seed, steps, guidance_scale, target_faces,
            max_tokens, mc_threshold, mask, views=None, view_sharpness=2.0):
    """Shared execution. views: {name: (IMAGE batch, MASK batch or None)} for the multiview node."""
    if 0 < target_faces < 10000:
        raise ValueError("target_faces must be 0 (keep all) or at least 10000")
    resolution, start = int(resolution), int(start_from)
    if start > resolution:
        raise ValueError(f"start_from ({start}) cannot be higher than resolution ({resolution}).")
    # A model folder may hold only some stages: start at the first available one.
    start = min((stage for stage in pipe._stages if stage >= start), default=start)
    if resolution not in pipe._stages or start > resolution:
        raise ValueError(f"This model folder only has the stages {pipe._stages}; choose one of them.")
    views = views or {}
    coarse = _mesh_items(coarse_mesh)
    count = max(len(image), len(coarse))
    for name, size in (("image", len(image)), ("coarse_mesh", len(coarse)),
                       *((f"{view}_image", len(batch)) for view, (batch, _) in views.items())):
        if size not in (1, count):
            raise ValueError(f"{name} has {size} items; use 1 or {count} to match the other inputs.")

    device = mm.get_torch_device()
    pipe.to(device)
    stages = [stage for stage in pipe._stages if start <= stage <= resolution]
    pbar = comfy.utils.ProgressBar(count * steps * len(stages))

    def on_step(_stage, completed, _total):
        mm.throw_exception_if_processing_interrupted()
        if completed:
            pbar.update(1)

    vertices, faces, previews = [], [], []
    for index in range(count):
        # Make room: other ComfyUI models leave the GPU if Direct3D-V3 needs the space.
        mm.free_memory(VRAM_REQUIRED[resolution], device)
        mm.soft_empty_cache()
        try:
            foreground = _foreground(pipe, image[index % len(image)], _item(mask, index))
            extra = {
                view: _foreground(pipe, batch[index % len(batch)], _item(view_mask, index))
                for view, (batch, view_mask) in views.items()
            }
            previews.extend(_preview(source) for source in (foreground, *extra.values()))
            result = pipe(
                foreground, coarse[index % len(coarse)],
                resolution=resolution,
                start_resolution=start,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=(seed + index) % 2**64,
                max_tokens=max_tokens,
                mc_threshold=None if mc_threshold < 0 else mc_threshold,
                target_faces=target_faces or None,
                background_removed=True,
                on_sampling_step=on_step,
                views=extra,
                view_sharpness=view_sharpness,
            )
        finally:
            free_memory()
        log.info("Direct3D-V3 mesh %d/%d: %d vertices, %d faces", index + 1, count,
                 len(result.vertices), len(result.faces))
        vertices.append(torch.from_numpy(np.asarray(result.vertices, dtype=np.float32)))
        faces.append(torch.from_numpy(np.asarray(result.faces, dtype=np.int64)))
        del result

    if count == 1:
        out_mesh = Types.MESH(vertices[0][None], faces[0][None])
    else:
        out_mesh = pack_variable_mesh_batch(vertices, faces)
    return IO.NodeOutput(out_mesh, torch.stack(previews))


class Direct3DV3RefineMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3RefineMesh",
            display_name="Direct3D-V3 Refine Mesh",
            category="Direct3D-V3",
            description=(
                "Generates a detailed mesh from a reference image and a coarse mesh aligned with it "
                "(for example from VecShape). Runs the 512 stage, then each higher stage up to the chosen resolution."
            ),
            inputs=_refine_inputs(),
            outputs=[
                IO.Mesh.Output(display_name="mesh"),
                IO.Image.Output(display_name="conditioning_image",
                                tooltip="The cropped, centered image the model was conditioned on."),
            ],
        )

    @classmethod
    def execute(cls, direct3d_model, image, coarse_mesh, resolution, start_from, seed, steps, guidance_scale,
                target_faces, max_tokens, mc_threshold, mask=None) -> IO.NodeOutput:
        return _refine(direct3d_model, image, coarse_mesh, resolution, start_from, seed, steps, guidance_scale,
                       target_faces, max_tokens, mc_threshold, mask)


EXTRA_VIEWS = {
    "back": "Photo of the back (camera behind the object; the model's left side appears on the image's left).",
    "left": "The model's left side (camera on its left; the front of the model is on the image's left).",
    "right": "The model's right side (camera on its right; the front of the model is on the image's right).",
    "top": "Seen from above, with the front of the model at the image's bottom edge.",
    "bottom": "Seen from below, with the front of the model at the image's top edge.",
}


class Direct3DV3RefineMeshMultiview(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        view_inputs = []
        for view, tooltip in EXTRA_VIEWS.items():
            view_inputs.append(IO.Image.Input(f"{view}_image", optional=True, tooltip=tooltip))
            view_inputs.append(IO.Mask.Input(f"{view}_mask", optional=True,
                                             tooltip=f"Foreground mask for {view}_image (white = object)."))
        return IO.Schema(
            node_id="Direct3DV3RefineMeshMultiview",
            display_name="Direct3D-V3 Refine Mesh (Multiview)",
            category="Direct3D-V3",
            description=(
                "Refine Mesh with extra reference images of the other sides (back, left, right, top, bottom). "
                "Each surface patch takes its detail from the views that face it, so the back follows the back "
                "image instead of being guessed. Each connected view adds about one more sampling pass."
            ),
            inputs=[
                *_refine_inputs(),
                IO.Float.Input("view_sharpness", default=2.0, min=0.5, max=16.0, step=0.5, advanced=True,
                               tooltip="How sharply each patch follows the view that faces it most. Higher values "
                                       "blend less between views at the transitions."),
                *view_inputs,
            ],
            outputs=[
                IO.Mesh.Output(display_name="mesh"),
                IO.Image.Output(display_name="conditioning_images",
                                tooltip="The images the model was conditioned on: front, then each connected view."),
            ],
        )

    @classmethod
    def execute(cls, direct3d_model, image, coarse_mesh, resolution, start_from, seed, steps, guidance_scale,
                target_faces, max_tokens, mc_threshold, view_sharpness, mask=None, **view_inputs) -> IO.NodeOutput:
        views = {
            view: (view_inputs[f"{view}_image"], view_inputs.get(f"{view}_mask"))
            for view in EXTRA_VIEWS
            if view_inputs.get(f"{view}_image") is not None
        }
        if not views:
            log.info("Multiview refine without extra views: same as Direct3D-V3 Refine Mesh")
        return _refine(direct3d_model, image, coarse_mesh, resolution, start_from, seed, steps, guidance_scale,
                       target_faces, max_tokens, mc_threshold, mask, views, view_sharpness)


NODES = [Direct3DV3LoadMesh, Direct3DV3ModelLoader, Direct3DV3RefineMesh, Direct3DV3RefineMeshMultiview]
