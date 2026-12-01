"""Multiview refinement: condition each surface patch on the reference image that sees it best.

Direct3D-V3 is trained with one image whose camera looks at the mesh front: camera on +z, image up +y,
image right +x. For an extra view (for example a photo of the back), the sparse patch grid is turned
by the quarter-turn rotation that brings that view's camera to the front position. The denoiser runs
there with that view's image, and its prediction is turned back. At every sampling step the views'
predictions are blended per patch, with weights from how directly each view faces the patch. The
shared noisy state keeps the views consistent with each other.

Quarter turns about the grid center are exact re-indexings of voxels (index g -> size - 1 - g along an
axis, or a swap of axes), so the rotated SDF needs no resampling.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm

# Rotation (rows act on x, y, z) that moves each view's camera to the front camera (+z, image up +y).
# Views follow real photos taken around the object: no mirroring.
VIEW_ROTATIONS = {
    "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),  # camera on -z; the model's left (+x) is on the image's left
    "left": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),  # camera on +x: shows the model's left side
    "right": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),  # camera on -x: shows the model's right side
    "top": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),  # camera on +y, model front at the image's bottom edge
    "bottom": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),  # camera on -y, model front at the image's top edge
}
VIEWS = tuple(VIEW_ROTATIONS)
CHUNK = 16384


def _rotate_indices(indices, rotation, size):
    """Rotate integer indices in [0, size) about the grid center (size - 1) / 2, exactly."""
    centered = indices.long() * 2 - (size - 1)
    out = torch.empty_like(centered)
    for row, axes in enumerate(rotation):
        col = max(range(3), key=lambda c: abs(axes[c]))
        out[:, row] = centered[:, col] * axes[col]
    return (out + (size - 1)) // 2


class ViewFrame:
    """One view of one stage: rotated patch coordinates and the voxel order inside a turned patch."""

    def __init__(self, name, coords, patch_size, grid):
        if name not in VIEW_ROTATIONS:
            raise ValueError(f"Unknown view {name!r}; choose from {VIEWS}.")
        self.name = name
        rotation = VIEW_ROTATIONS[name]
        self.identity = name == "front"
        # Unit vector from the object towards this view's camera, in the mesh frame: R^T (0, 0, 1).
        self.direction = torch.tensor(rotation[2], dtype=torch.float32)
        if self.identity:
            self.coords = coords
            return
        self.coords = torch.cat(
            (coords[:, :1], _rotate_indices(coords[:, 1:], rotation, grid).to(coords.dtype)), dim=1
        )
        p = patch_size
        k = torch.arange(p**3, device=coords.device)
        inner = torch.stack((k // p**2, k // p % p, k % p), dim=1)
        moved = _rotate_indices(inner, rotation, p)
        # Voxel k of a patch is voxel scatter[k] of the turned patch.
        self.scatter = (moved[:, 0] * p + moved[:, 1]) * p + moved[:, 2]
        self.gather = torch.empty_like(self.scatter)
        self.gather[self.scatter] = k

    def to_view(self, values, dtype=None):
        """[N, p^3] values in the mesh frame -> the turned frame (row chunks bound the temporaries)."""
        if self.identity:
            return values if dtype is None else values.to(dtype)
        out = torch.empty(values.shape, dtype=dtype or values.dtype, device=values.device)
        for start in range(0, len(values), CHUNK):
            rows = slice(start, start + CHUNK)
            out[rows] = values[rows][:, self.gather]
        return out

    def add_from_view(self, target, values, weight):
        """target += weight * values turned back to the mesh frame (target is float32)."""
        for start in range(0, len(values), CHUNK):
            rows = slice(start, start + CHUNK)
            part = values[rows] if self.identity else values[rows][:, self.scatter]
            target[rows] += part.float() * weight[rows]


def _normalized_vertices(vertices, scale):
    """Vertices in the voxelizer's frame, exactly as mesh_patches places them."""
    low, high = vertices.amin(dim=0), vertices.amax(dim=0)
    return (vertices - (low + high) / 2) * (1.9 / (high - low).max()) * scale * 0.5


def patch_normals(vertices, faces, coords, resolution, patch_size, scale):
    """Area-weighted outward surface normal of each occupied patch, as unit vectors [N, 3].

    Sums run on the CPU in float64 so they are deterministic. Patches without a triangle centroid
    (the voxelizer's dilation adds some) take the average of their neighbours.
    """
    grid = resolution // patch_size
    v = _normalized_vertices(vertices.double().cpu(), scale)
    sums = torch.zeros((grid**3, 3), dtype=torch.float64)
    for part in faces.long().cpu().split(2_000_000):
        tri = v[part]
        normal = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 * area
        voxel = ((tri.mean(1) + 0.5) * (resolution - 1)).floor().long()
        cell = (voxel // patch_size).clamp_(0, grid - 1)
        sums.index_add_(0, (cell[:, 0] * grid + cell[:, 1]) * grid + cell[:, 2], normal)
    c = coords[:, 1:].long().cpu()
    flat = (c[:, 0] * grid + c[:, 1]) * grid + c[:, 2]
    normals = sums[flat]
    empty = normals.norm(dim=1) < 1e-20
    if empty.any():
        dense = sums.T.float().reshape(1, 3, grid, grid, grid)
        smooth = F.avg_pool3d(dense, 3, stride=1, padding=1).reshape(3, -1).T
        normals[empty] = smooth[flat[empty]].double()
    normals = normals / normals.norm(dim=1, keepdim=True).clamp_min(1e-20)
    # Triangle winding differs between mesh sources: orient the normals away from the center on average.
    offset = c.double() - (grid - 1) / 2
    if (offset * normals).sum() < 0:
        normals = -normals
    return normals.float().to(coords.device)


def view_weights(normals, coords, frames, grid, *, sharpness=2.0, feather=1):
    """Per-patch blend weights [N, V] that sum to 1; frames[0] must be the front view.

    A view's weight is max(0, normal . camera direction) ** sharpness: each patch follows the views
    that face it. Patches no view faces (edge-on to all of them) keep the front view. feather passes
    of 3x3x3 neighbour averaging soften the transitions between views.
    """
    if not frames[0].identity:
        raise ValueError("The front view must come first.")
    directions = torch.stack([frame.direction for frame in frames]).to(normals.device)
    weights = (normals @ directions.T).clamp_min(0).pow(sharpness)
    weights[weights.sum(1) < 1e-6, 0] = 1.0
    weights = weights / weights.sum(1, keepdim=True)
    if feather and len(frames) > 1:
        c = coords[:, 1:].long()
        flat = (c[:, 0] * grid + c[:, 1]) * grid + c[:, 2]
        occupied = torch.zeros(grid**3, device=weights.device)
        occupied[flat] = 1
        count = F.avg_pool3d(occupied.view(1, 1, grid, grid, grid), 3, stride=1, padding=1).view(-1)[flat]
        for _ in range(feather):
            dense = torch.zeros((len(frames), grid**3), device=weights.device)
            dense[:, flat] = weights.T
            dense = F.avg_pool3d(dense.view(1, -1, grid, grid, grid), 3, stride=1, padding=1)
            weights = (dense.view(len(frames), -1)[:, flat] / count.clamp_min(1e-6)).T
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    return weights.contiguous()


@torch.inference_mode()
def sample_x0_multiview(
    model,
    latents_index,
    views,
    weights,
    generator,
    *,
    patch_size,
    steps,
    guidance_scale,
    cfg_interval,
    resolution=None,
    clamp_range=(-1.0, 1.0),
    on_sampling_step=None,
):
    """Multiview form of sample_x0 with the same noise, schedule and update rule.

    views: list of (ViewFrame, image context), front first. weights: [N, V] from view_weights.
    Each view costs one conditional pass per step, plus one unconditional pass while CFG is active.
    """
    clamp_min, clamp_max = clamp_range
    device = latents_index.device
    latents = torch.randn(
        (len(latents_index), patch_size**3 * model.out_channels),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    layout = [slice(0, len(latents_index))]
    timesteps = torch.linspace(0.0, 1.0, steps + 1, device=device)
    low, high = cfg_interval
    guided = ((timesteps[:-1] < high) & ((low == 0) | (timesteps[:-1] > low))).tolist()
    weights = weights.to(device=device, dtype=torch.float32)
    # Views no patch uses would only cost time.
    active = [v for v in range(len(views)) if v == 0 or weights[:, v].max() > 0]
    desc = f"Sampling {resolution}³ ({len(active)} views)" if resolution is not None else "Multiview sampling"
    for i in tqdm(range(steps), desc=f"{desc} shape={tuple(latents.shape)}"):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        timestep = t.reshape(1).to(latents.dtype)
        blend = torch.zeros_like(latents)
        for v in active:
            frame, cond = views[v]
            x = frame.to_view(latents, cond.dtype)
            x_cond = model(x, frame.coords, layout, timestep, cond)
            if guidance_scale > 1 and guided[i]:
                x_uncond = model(x, frame.coords, layout, timestep, cond, null_context=True)
                output = x_uncond + guidance_scale * (x_cond - x_uncond)
                del x_uncond
            else:
                output = x_cond
            del x, x_cond
            frame.add_from_view(blend, output, weights[:, v : v + 1])
            del output
        output = blend.clamp(clamp_min, clamp_max)
        del blend
        noise = torch.randn(output.shape, device=device, dtype=output.dtype, generator=generator)
        latents = output * t_next + (1 - t_next) * noise
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents
