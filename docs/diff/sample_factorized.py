@torch.no_grad()
def sample(unet, scheduler, prompt_embeds, uncond, x, decomp, steps=30, s=7.0, ref=None):
    scheduler.set_timesteps(steps)
    N = decomp.n                                           # one prompt per component
    enc = torch.cat([uncond, prompt_embeds])               # [uncond, cond_1..cond_N]
    for i, t in enumerate(scheduler.timesteps):
        out = unet(x.expand(N + 1, -1, -1, -1), t, encoder_hidden_states=enc).sample
        eps, var = out[:, :3], out[:, 3:]                  # IF: eps + learned variance
        eps = eps[:1] + s * (eps[1:] - eps[:1])            # CFG, per prompt -> (N,3,H,W)
        eps = sum(decomp.components(eps[k:k+1])[k] for k in range(N))   # Eq.(4) eps~ = sum f_k(eps_k)
        v = var[1:].mean(0, keepdim=True)                  # variance is not noise: just average
        x = scheduler.step(torch.cat([eps, v], 1), t, x).prev_sample
        if ref is not None:                                # Eq.(20) inverse problem: f_0 := f_0(noisy ref)
            ab = scheduler.alphas_cumprod[scheduler.timesteps[i + 1]] if i + 1 < steps else 1.0
            r = decomp.components(ab**.5 * ref + (1 - ab)**.5 * torch.randn_like(ref))
            x = r[0] + sum(decomp.components(x)[1:])
    return x
