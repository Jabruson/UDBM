import torch
import torch.nn.functional as F


def get_t_sche(num_timesteps: int = 1000, device=None) -> torch.Tensor:
    p_min = 0.5
    p_max = 1.0
    epsilon = 1e-9
    d_fixed = torch.full((1, 1, 1, 1), 0.5, device=device)
    t_steps = torch.arange(num_timesteps, device=device)
    t_norm = t_steps.float() / (num_timesteps - 1)
    t_reshaped = t_norm.view(-1, 1, 1, 1)
    p = p_min + d_fixed * (p_max - p_min)
    numerator = t_reshaped ** p
    denominator = numerator + (1 - t_reshaped) ** p + epsilon
    lq_coeff = numerator / denominator
    hq_coeff = 1 - lq_coeff
    return hq_coeff.squeeze(-1).squeeze(-1).squeeze(-1)


def get_betas_cumsum(num_timesteps: int = 1000, device=None) -> torch.Tensor:
    betas = torch.linspace(0.0001, 0.02, num_timesteps, dtype=torch.float32, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    betas2_cumsum = 1 - alphas_cumprod
    return torch.sqrt(betas2_cumsum)


def schedule_xs(t: torch.Tensor, d: torch.Tensor, num_timesteps: int = 1000):
    lambda_path = 0.95
    gamma = 0.6
    max_beta_scale = 2.0
    epsilon = 1e-9
    d_scaled = d.clamp(0.0, 1.0) ** gamma
    t_norm = t.float() / (num_timesteps - 1)
    t_reshaped = t_norm.view(-1, 1, 1, 1)
    tau_numerator = (
        t_reshaped
        - 2.0 * lambda_path * d_scaled * (t_reshaped ** 2)
        + (4.0 / 3.0) * lambda_path * d_scaled * (t_reshaped ** 3)
    )
    tau_denominator = 1.0 - (2.0 / 3.0) * lambda_path * d_scaled + epsilon
    lq_coeff = (tau_numerator / tau_denominator).clamp(0.0, 1.0)
    hq_coeff = 1.0 - lq_coeff
    peak_magnitude = (d + 1.0) * max_beta_scale
    endpoint_magnitude = 1.0
    hump_curve = 4.0 * t_reshaped * (1.0 - t_reshaped)
    ramp_curve = t_reshaped ** 2
    noise_variance = peak_magnitude * hump_curve + endpoint_magnitude * ramp_curve
    return hq_coeff, lq_coeff, noise_variance


def schedule_xd(t: torch.Tensor, d: torch.Tensor, num_timesteps: int = 1000):
    lambda_path = 0.95
    gamma = 0.6
    max_beta_scale = 5.0
    epsilon = 1e-9
    d_scaled = d.clamp(0.0, 1.0) ** gamma
    t_norm = t.float() / (num_timesteps - 1)
    t_reshaped = t_norm.view(-1, 1, 1, 1)
    tau_numerator = (
        t_reshaped
        - 2.0 * lambda_path * d_scaled * (t_reshaped ** 2)
        + (4.0 / 3.0) * lambda_path * d_scaled * (t_reshaped ** 3)
    )
    tau_denominator = 1.0 - (2.0 / 3.0) * lambda_path * d_scaled + epsilon
    lq_coeff = (tau_numerator / tau_denominator).clamp(0.0, 1.0)
    hq_coeff = 1.0 - lq_coeff
    peak_magnitude = (1.0 + d) * max_beta_scale
    endpoint_magnitude = (1.0 + d) * max_beta_scale * 0.2
    hump_curve = 4.0 * t_reshaped * (1.0 - t_reshaped)
    ramp_curve = t_reshaped ** 2
    noise_variance = peak_magnitude * hump_curve + endpoint_magnitude * ramp_curve
    return hq_coeff, lq_coeff, noise_variance


def q_sample_xs(x_gt, x_lq, t, uncertain, num_timesteps: int = 1000, noise=None):
    noise = torch.randn_like(x_gt) if noise is None else noise
    thq, tlq, tn = schedule_xs(t, uncertain, num_timesteps)
    return thq * x_gt + tlq * x_lq + tn * noise


def q_sample_xd(x_gt, x_lq, t, uncertain, num_timesteps: int = 1000, noise=None):
    noise = torch.randn_like(x_gt) if noise is None else noise
    _, tlq, tn = schedule_xd(t, uncertain, num_timesteps)
    return tlq * (x_lq - x_gt) + tn * noise
