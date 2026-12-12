import gc
import json
import math
from os import PathLike, environ
from pathlib import Path

import torch
import trimesh
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image

from .schedulers import sample_x0
from .utils.image import BackgroundRemover, prepare_image
from .utils.mesh import export_mesh, load_coarse

RESOLUTIONS = (512, 1024, 1536)
DEFAULT_MODEL_ID = "wushuang98/Direct3D-V3"
DEFAULT_MAX_TOKENS = 150_000
DEFAULT_TARGET_FACES = 2_000_000
# Where the large models live between uses:
#   "none":  loaded denoisers stay on the GPU (fastest, needs the most VRAM).
#   "model": models wait in CPU RAM and only the one in use is moved to the GPU.
#   "disk":  models are read from disk right before use and freed right after (least RAM).
# In every mode, a stage's weights are only read once that stage is actually needed.
OFFLOAD_MODES = ("none", "model", "disk")


def free_memory():
    """Return unreferenced CPU objects and cached CUDA blocks to the system."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stage_overrides(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        if any(stage not in RESOLUTIONS for stage in value):
            raise ValueError(f"Sampling overrides must use resolution keys from {RESOLUTIONS}.")
        return value
    return dict.fromkeys(RESOLUTIONS, value)


class Direct3DV3Pipeline:
    """Generate a mesh from a reference image and aligned coarse geometry."""

    def __init__(
        self,
        repo,
        *,
        image_encoder,
        torch_dtype,
        revision,
        local_files_only,
        stages=RESOLUTIONS,
        checkpoint=None,
        offload="none",
        fp8=None,
    ):
        if offload not in OFFLOAD_MODES:
            raise ValueError(f"offload must be one of {OFFLOAD_MODES}.")
        stages = tuple(sorted(set(stages)))
        if not stages or any(stage not in RESOLUTIONS for stage in stages):
            raise ValueError(f"stages must be a non-empty subset of {RESOLUTIONS}.")
        local = Path(repo).expanduser()
        self.repo = local if local.is_dir() else str(repo)
        self._stages = stages
        self.offload = offload
        self.fp8 = fp8
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = torch.device("cpu")
        try:
            config = self._read_config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            # Earlier releases load model_index.json directly.
            config = {}
        index = self._read_config(config.get("model_index", "model_index.json"))
        if torch_dtype is None:
            # 1.1 checkpoints ask for bfloat16; earlier ones were made for float16.
            torch_dtype = getattr(torch, index.get("inference_dtype", "float16"))
        if torch_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("torch_dtype must be torch.float16 or torch.bfloat16.")
        self.dtype = torch_dtype
        self._encoder_options = (
            self._image_encoder_options(index)
            if image_encoder is None
            else {"model_name_or_path": image_encoder}
        )
        # Configs and weight paths are resolved now; the weights themselves are loaded lazily.
        self._configs = {}
        self._weights = {}
        for stage in stages:
            self._configs[stage], self._weights[stage] = self._stage_source(
                stage, index[f"shape_transformers_{stage}"], checkpoint
            )
        self._allow_wrapped = checkpoint is not None
        self._denoisers = {}
        self._encoder = None
        self._remover = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        stages=RESOLUTIONS,
        offload="none",
        fp8=None,
    ):
        """Load from a Hugging Face model ID or a directory with per-stage safetensors.

        stages limits the pipeline to these resolutions; offload is one of OFFLOAD_MODES.
        torch_dtype=None uses the model index's inference_dtype (float16 if it has none).
        fp8=None keeps each checkpoint's stored precision, True stores full-precision
        weights in FP8 after loading, False expands FP8 checkpoints to torch_dtype.
        """
        return cls(
            pretrained_model_name_or_path,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
            stages=stages,
            offload=offload,
            fp8=fp8,
        )

    @classmethod
    def from_single_file(
        cls,
        checkpoint,
        *,
        resolution,
        config_repo=None,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        offload="none",
        fp8=None,
    ):
        """Load a standalone stage to generate geometry at its native resolution."""
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        if resolution not in RESOLUTIONS:
            raise ValueError("resolution must be 512, 1024 or 1536.")
        if config_repo is None:
            root = path.parent.parent
            if (root / "model_index.json").is_file():
                config_repo = root
            else:
                config_repo = environ.get("DIRECT3D_MODEL") or DEFAULT_MODEL_ID
        return cls(
            config_repo,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
            stages=(resolution,),
            checkpoint=path,
            offload=offload,
            fp8=fp8,
        )

    def _model_file(self, filename):
        if isinstance(self.repo, Path):
            return self.repo / filename
        return Path(
            hf_hub_download(self.repo, filename, revision=self.revision, local_files_only=self.local_files_only)
        )

    def _read_config(self, filename):
        return json.loads(self._model_file(filename).read_text(encoding="utf-8"))

    def _image_encoder_options(self, index):
        if "image_encoder" in index:
            model = index["image_encoder"]
        else:
            # Older model indexes store the encoder in a separate config.
            model = self._read_config(index["image_encoder_config"])["image_encoder"]["model_name_or_path"]

        if model.startswith("./"):
            if isinstance(self.repo, Path):
                if not (self.repo / model).is_dir():
                    raise FileNotFoundError(
                        f"The image encoder folder {self.repo / model} listed in model_index.json is missing. "
                        "Download it, or pass image_encoder= (--image-encoder in infer.py), "
                        "e.g. facebook/dinov3-vith16plus-pretrain-lvd1689m."
                    )
                return {"model_name_or_path": self.repo / model}
            return {"model_name_or_path": self.repo, "subfolder": model[2:], "revision": self.revision}
        return {"model_name_or_path": model}

    def _stage_source(self, resolution, folder, checkpoint):
        config = self._read_config(f"{folder}/config.json")
        if config["resolution"] != resolution:
            raise ValueError(f"Expected the {resolution} stage config in {folder}.")
        return config, checkpoint or self._model_file(f"{folder}/model.safetensors")

    def _denoiser(self, stage):
        """Return the stage denoiser on self.device, loading it first if needed."""
        model = self._denoisers.get(stage)
        if model is None:
            from .models.checkpoint import load_denoiser

            # Offloaded models are kept on the CPU; otherwise load straight onto the GPU.
            target = "cpu" if self.offload == "model" or self.device.type == "cpu" else self.device
            model = load_denoiser(
                self._weights[stage], self._configs[stage]["denoiser"], self.dtype,
                allow_wrapped=self._allow_wrapped, device=target, fp8=self.fp8,
            )
            if self.offload != "disk":
                self._denoisers[stage] = model
        return model.to(self.device)

    def _image_encoder(self):
        encoder = self._encoder
        if encoder is None:
            from .models.image_encoder import DINOv3FeatureExtractor

            encoder = DINOv3FeatureExtractor(
                **self._encoder_options, dtype=self.dtype, local_files_only=self.local_files_only
            )
            if self.offload != "disk":
                self._encoder = encoder
        return encoder

    def _park(self, model):
        """Take a denoiser off the GPU after use, according to the offload mode."""
        if self.offload == "model":
            model.cpu()
        # "disk" models are not cached, so dropping the caller's reference frees them.

    def set_offload(self, mode):
        """Switch the offload mode (see OFFLOAD_MODES) and release what the new mode does not keep."""
        if mode not in OFFLOAD_MODES:
            raise ValueError(f"offload must be one of {OFFLOAD_MODES}.")
        self.offload = mode
        if mode == "disk":
            self._denoisers.clear()
            self._encoder = None
            self._remover = None
        elif mode == "model":
            for model in self._denoisers.values():
                model.cpu()
        elif self.device.type == "cuda":
            self.to(self.device)
        free_memory()
        return self

    def to(self, device):
        """Select the CUDA device. Without offloading, every denoiser is placed on it right away."""
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Direct3D-V3 generation requires CUDA.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        if self.offload == "none":
            for stage in self._stages:
                self._denoiser(stage)
            self._image_encoder()
        return self

    @property
    def sampling_defaults(self):
        return {
            stage: (config["sampling"]["steps"], config["sampling"]["guidance_scale"])
            for stage, config in self._configs.items()
        }

    @torch.inference_mode()
    def remove_background(self, image):
        """Return the full-size RGBA foreground used for image conditioning."""
        if self.device.type == "cpu":
            self.to("cuda")
        remover = self._remover or BackgroundRemover(self.local_files_only)
        # BackgroundRemover moves itself back to the CPU after each call; "disk" drops it entirely.
        self._remover = None if self.offload == "disk" else remover
        with torch.cuda.device(self.device):
            return remover(image, self.device)

    def _encode_images(self, images, stages, keep_on_gpu=True):
        """Encode each image for every stage in one encoder session, then take the encoder off the GPU.

        Returns {stage: [context per image]}. keep_on_gpu=False parks the contexts in CPU RAM (multiview
        runs hold several of them); they are moved back to the GPU when their stage runs.
        """
        encoder = self._image_encoder().to(self.device)
        by_size = {}
        try:
            with torch.autocast("cuda", dtype=self.dtype):
                for stage in stages:
                    size = self._configs[stage]["image_size"]
                    if size not in by_size:
                        by_size[size] = [encoder(pixels, size) for pixels in images]
                        if not keep_on_gpu:
                            by_size[size] = [context.cpu() for context in by_size[size]]
        finally:
            if self.offload != "disk":
                encoder.cpu()
            del encoder
        return {stage: by_size[self._configs[stage]["image_size"]] for stage in stages}

    @torch.inference_mode()
    def __call__(
        self,
        image: Image.Image | str | PathLike,
        coarse_mesh: trimesh.Trimesh | str | PathLike | None = None,
        *,
        resolution: int = 1024,
        start_resolution: int | None = None,
        num_inference_steps: int | dict[int, int] | None = None,
        guidance_scale: float | dict[int, float] | None = None,
        clamp_range: tuple[float, float] | None = None,
        seed: int = 2026,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        mc_threshold: float | None = None,
        target_faces: int | None = DEFAULT_TARGET_FACES,
        background_removed: bool = False,
        on_sampling_step=None,
        views: dict | None = None,
        view_sharpness: float = 2.0,
    ) -> trimesh.Trimesh:
        """Generate a mesh. on_sampling_step(stage, completed, total) reports diffusion progress.

        Stages run from start_resolution (default: the lowest loaded stage) up to resolution; each one
        refines the previous stage's mesh. Starting higher voxelizes the coarse mesh directly at that stage.

        views adds reference images from other sides, keyed by "back", "left", "right", "top" or
        "bottom" (see direct3d.multiview for the camera conventions); image is the front view. Each
        surface patch then follows the views that face it, with view_sharpness controlling how sharply
        (higher = less blending between views). Every extra view adds about one sampling pass.
        """
        from .multiview import VIEWS

        if coarse_mesh is None:
            raise ValueError("Provide a coarse mesh aligned with the reference image.")
        views = {name: view for name, view in (views or {}).items() if view is not None}
        unknown = [name for name in views if name not in VIEWS or name == "front"]
        if unknown:
            raise ValueError(f"Unknown extra views {unknown}; use {VIEWS[1:]} (image is the front view).")
        if not math.isfinite(view_sharpness) or view_sharpness <= 0:
            raise ValueError("view_sharpness must be a positive number.")
        if resolution not in self._stages:
            raise ValueError(f"Available output resolutions for this pipeline: {self._stages}.")
        if start_resolution is None:
            start_resolution = self._stages[0]
        if start_resolution not in self._stages or start_resolution > resolution:
            raise ValueError(
                f"start_resolution must be a loaded stage {self._stages} no higher than resolution ({resolution})."
            )
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        steps = _stage_overrides(num_inference_steps)
        guidance = _stage_overrides(guidance_scale)
        if any(type(n) is not int or n < 1 for n in steps.values()):
            raise ValueError("num_inference_steps must specify a positive integer for each stage.")
        if any(type(g) not in (int, float) or not math.isfinite(g) or g < 0 for g in guidance.values()):
            raise ValueError("guidance_scale must specify a finite nonnegative number for each stage.")
        if target_faces is not None and (not isinstance(target_faces, int) or target_faces < 10000):
            raise ValueError("target_faces must be an integer of at least 10000.")
        mesh = load_coarse(coarse_mesh)
        if self.device.type == "cpu":
            self.to("cuda")
        stages = [stage for stage in self._stages if start_resolution <= stage <= resolution]
        names = ["front", *views]
        with torch.cuda.device(self.device):
            pixels = [
                prepare_image(source if background_removed else self.remove_background(source))
                for source in (image, *views.values())
            ]
            contexts = self._encode_images(pixels, stages, keep_on_gpu=len(pixels) == 1)
            del pixels
            if self.offload != "none":
                free_memory()
            vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=self.device)
            faces = torch.tensor(mesh.faces, dtype=torch.int32, device=self.device)
            del mesh
            generator = torch.Generator(device=self.device).manual_seed(seed)
            for stage in stages:
                sampling = self._configs[stage]["sampling"].copy()
                if stage in steps:
                    sampling["steps"] = steps[stage]
                if stage in guidance:
                    sampling["guidance_scale"] = guidance[stage]
                if clamp_range is not None:
                    sampling["clamp_range"] = clamp_range
                if on_sampling_step is not None:
                    on_sampling_step(stage, 0, sampling["steps"])
                coords, scale = self._stage_patches(vertices, faces, stage, max_tokens)
                stage_contexts = contexts.pop(stage)
                if len(names) == 1:
                    conditioning = stage_contexts[0]
                else:
                    conditioning = self._view_conditioning(
                        names, stage_contexts, vertices, faces, coords, stage, scale, view_sharpness
                    )
                del vertices, faces, stage_contexts  # the previous mesh is no longer needed once voxelized
                vertices, faces = self._generate_stage(
                    coords, conditioning, stage, sampling, generator, mc_threshold, on_sampling_step
                )
                del coords, conditioning
                free_memory()
            result = export_mesh(vertices, faces, target_faces)
            del vertices, faces
        free_memory()
        return result

    def _stage_patches(self, vertices, faces, stage, max_tokens):
        from .utils.voxelization import mesh_patches

        patch_size = self._configs[stage]["denoiser"]["patch_size"]
        return mesh_patches(vertices, faces, stage, patch_size, max_tokens, return_scale=True)

    def _view_conditioning(self, names, contexts, vertices, faces, coords, stage, scale, sharpness):
        """Frames, GPU contexts and per-patch blend weights of every view for one stage."""
        from .multiview import ViewFrame, patch_normals, view_weights

        patch_size = self._configs[stage]["denoiser"]["patch_size"]
        grid = stage // patch_size
        index = coords.int()
        frames = [ViewFrame(name, index, patch_size, grid) for name in names]
        normals = patch_normals(vertices, faces, coords, stage, patch_size, scale)
        weights = view_weights(normals, coords, frames, grid, sharpness=sharpness)
        share = ", ".join(f"{name} {100 * weight:.0f}%" for name, weight in zip(names, weights.mean(0).tolist()))
        print(f"Multiview {stage}³: patch weight per view: {share}", flush=True)
        views = [(frame, context.to(self.device)) for frame, context in zip(frames, contexts)]
        return views, weights

    def _generate_stage(self, coords, conditioning, stage, sampling, generator, threshold, on_sampling_step):
        """conditioning: one image context, or (views, weights) from _view_conditioning."""
        from .multiview import sample_x0_multiview
        from .utils.sparse_mc import sparse_mc_infer

        config = self._configs[stage]
        patch_size = config["denoiser"]["patch_size"]
        denoiser = self._denoiser(stage)
        try:
            with torch.autocast("cuda", dtype=self.dtype):
                options = dict(patch_size=patch_size, resolution=stage, on_sampling_step=on_sampling_step, **sampling)
                if isinstance(conditioning, torch.Tensor):
                    sdf = sample_x0(denoiser, coords.int(), conditioning, generator, **options)
                else:
                    views, weights = conditioning
                    sdf = sample_x0_multiview(denoiser, coords.int(), views, weights, generator, **options)
        finally:
            self._park(denoiser)
            del denoiser
        del conditioning
        # Release the denoiser and its activations before marching cubes and hole filling.
        free_memory()
        if threshold is None:
            threshold = config["mc_threshold"]
        return sparse_mc_infer(sdf.float(), coords[:, 1:], stage, patch_size, mc_threshold=threshold)
