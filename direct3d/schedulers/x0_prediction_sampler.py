import torch
from tqdm import tqdm


@torch.inference_mode()
def sample_x0(
    model,
    latents_index,
    cond: torch.Tensor,
    generator,
    *,
    patch_size,
    steps,
    guidance_scale,
    cfg_interval,
    resolution: int | None = None,
    clamp_range: tuple[float, float] = (-1.0, 1.0),
    on_sampling_step=None,
):
    clamp_min, clamp_max = clamp_range
    if not clamp_min <= clamp_max:
        raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")
    device = latents_index.device
    # The entry script passes a float32 image into sample() inside CUDA autocast.
    latents = torch.randn(
        (len(latents_index), patch_size**3 * model.out_channels),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    layout = [slice(0, len(latents_index))]
    timesteps = torch.linspace(0.0, 1.0, steps + 1, device=device)
    low, high = cfg_interval
    # CFG applies only inside cfg_interval; elsewhere its scale is 1 and the result is x_cond, so the
    # unconditional pass is skipped there. Decided on the same float32 timesteps as the reference.
    guided = ((timesteps[:-1] < high) & ((low == 0) | (timesteps[:-1] > low))).tolist()
    desc = "Diffusion sampling"
    if resolution is not None:
        desc = f"Sampling {resolution}³"
    for i in tqdm(range(steps), desc=f"{desc} shape={tuple(latents.shape)}"):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        timestep = t.reshape(1).to(latents.dtype)
        x_cond = model(latents, latents_index, layout, timestep, cond)
        if guidance_scale > 1 and guided[i]:
            # The unconditional context is all zeros; null_context computes that without attending over it.
            x_uncond = model(latents, latents_index, layout, timestep, cond, null_context=True)
            output = x_uncond + guidance_scale * (x_cond - x_uncond)
            del x_uncond
        else:
            output = x_cond
        del x_cond
        output = output.clamp(clamp_min, clamp_max)
        noise = torch.randn(output.shape, device=device, dtype=output.dtype, generator=generator)
        latents = output * t_next + (1 - t_next) * noise
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents
