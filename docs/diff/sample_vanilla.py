@torch.no_grad()
def sample(unet, scheduler, prompt_embed, uncond, x, steps=30, s=7.0):
    scheduler.set_timesteps(steps)
    enc = torch.cat([uncond, prompt_embed])                # [uncond, cond]
    for t in scheduler.timesteps:
        out = unet(x.expand(2, -1, -1, -1), t, encoder_hidden_states=enc).sample
        eps, var = out[:, :3], out[:, 3:]                  # IF: eps + learned variance
        eps = eps[:1] + s * (eps[1:] - eps[:1])            # classifier-free guidance
        v = var[1:]
        x = scheduler.step(torch.cat([eps, v], 1), t, x).prev_sample
    return x
