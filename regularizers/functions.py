import torch
import sys

eps_value = 1e-15


def expand_tensor(x, dim_expansion, num_repetitions=1):
    x_unsqueezed = x.unsqueeze(dim_expansion)
    repeat_pattern = [1] * x_unsqueezed.dim()
    repeat_pattern[-2] = num_repetitions
    return x_unsqueezed.repeat(*repeat_pattern)


# Product-approximation of KL divergence of a diagonal Multivariate Gaussian
# with a diagonal Gaussian Mixture distribution
def KL_DG_DGM_prod(mu, var, alpha, center_means, center_vars):
    M_value = center_means.size(-2)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)
    t_values_log = alpha.log() + log_expect_DG_DG(mu_expanded, var_expanded, center_means, center_vars)  # [B, M]

    L_P_P = -0.5 * (2 * torch.pi * torch.e * var).log().sum(-1)   # [B]: -h(P)
    L_P_Q = torch.logsumexp(t_values_log, -1)                      # [B]: bound on E_p[log Q]
    return L_P_P - L_P_Q


# Product-approximation of the lossy KL divergence of a diagonal Multivariate Gaussian
# with a diagonal Gaussian Mixture distribution
def KL_lossy_DG_DGM_prod(mu, var, alpha, center_means, center_vars, lossy_variance_value, device='cuda'):
    M_value = center_means.size(-2)
    all_one_tensor = lossy_variance_value * torch.ones_like(var).to(device)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)
    t_values_log = alpha.log() + log_expect_lossy_DG_DG(
        mu_expanded, var_expanded, center_means, center_vars, lossy_variance_value, device
    )  # [B, M]

    L_P_P_1 = -0.5 * (2 * torch.pi * torch.e * all_one_tensor).log().sum(-1)  # [B]: -h(P_1)
    L_P_P_2 = -0.5 * (2 * torch.pi * torch.e * var).log().sum(-1)             # [B]: -h(P_2)
    L_P_Q   = torch.logsumexp(t_values_log, -1)                               # [B]: bound on E_p[log Q]
    return L_P_P_1 + L_P_P_2 - L_P_Q


# Variational-approximation of KL divergence of a diagonal Multivariate Gaussian
# with a diagonal Gaussian Mixture distribution
def KL_DG_DGM_var(mu, var, alpha, center_means, center_vars):
    M_value = center_means.size(-2)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)

    D_var = -torch.logsumexp(
        alpha.log() - KL_DG_DG(mu_expanded, var_expanded, center_means, center_vars), -1
    )  # [B]
    return D_var


# Variational-approximation of the lossy KL divergence of a diagonal Multivariate Gaussian
# with a diagonal Gaussian Mixture distribution
def KL_lossy_DG_DGM_var(mu, var, alpha, center_means, center_vars, dist_scale_mean, device='cuda'):
    M_value = center_means.size(-2)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)

    D_lossy_var = -torch.logsumexp(
        alpha.log() - KL_lossy_DG_DG(mu_expanded, var_expanded, center_means, center_vars, dist_scale_mean, device),
        -1,
    )  # [B]
    return D_lossy_var


# Compute log(E_P[Q]) where P = N(mu1, diag(var1)) and Q = N(mu2, diag(var2))
def log_expect_DG_DG(mu1, var1, mu2, var2):
    log_expect = (
        -0.5 * (mu2 - mu1).pow(2) / (var2 + var1 + eps_value)
        - 0.5 * (2 * torch.pi * (var2 + var1 + eps_value)).log()
    ).sum(-1)
    return log_expect


# Lossy version of log(E_P[Q])
def log_expect_lossy_DG_DG(mu1, var1, mu2, var2, dist_scale_mean, device='cuda'):
    all_zero = torch.zeros_like(mu1).to(device)
    all_one  = dist_scale_mean * torch.ones_like(var1).to(device)
    return (
        log_expect_DG_DG(mu1, all_one, mu2, all_one)
        + log_expect_DG_DG(all_zero, var1, all_zero, var2)
    )


# Product-approximation of KL divergence of two Diagonal Gaussian Mixture distributions
# (first with B centers, second with M centers)
def KL_DGM_DGM_prod(alpha_1, centers_means_1, centers_vars_1, alpha_2, centers_means_2, centers_vars_2):
    M_value = centers_means_1.size(-2)

    mu_expanded  = expand_tensor(centers_means_1, dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(centers_vars_1,  dim_expansion=-2, num_repetitions=M_value)

    t_values_log_a_alpha = (
        alpha_1.log().unsqueeze(0).repeat(alpha_1.size(0), 1)
        + log_expect_DG_DG(centers_means_1.unsqueeze(0), centers_vars_1.unsqueeze(0),
                           centers_means_1.unsqueeze(1), centers_vars_1.unsqueeze(1))
    )  # [B, B]
    L_P_P = (alpha_1 * torch.logsumexp(t_values_log_a_alpha, -1)).sum()

    p_values_log_a_b = alpha_2.log() + log_expect_DG_DG(
        mu_expanded, var_expanded, centers_means_2, centers_vars_2
    )  # [B, M]
    L_P_Q = (alpha_1 * torch.logsumexp(p_values_log_a_b, -1)).sum()

    return L_P_P - L_P_Q


# Variational-approximation of KL divergence of two Diagonal Gaussian Mixture distributions
def KL_DGM_DGM_var(alpha_1, centers_means_1, centers_vars_1, alpha_2, centers_means_2, centers_vars_2):
    M_value = centers_means_1.size(-2)

    mu_expanded  = expand_tensor(centers_means_1, dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(centers_vars_1,  dim_expansion=-2, num_repetitions=M_value)

    t_values_log_a_alpha = (
        alpha_1.log().unsqueeze(0).repeat(alpha_1.size(0), 1)
        - KL_DG_DG(centers_means_1.unsqueeze(0), centers_vars_1.unsqueeze(0),
                   centers_means_1.unsqueeze(1), centers_vars_1.unsqueeze(1))
    )  # [B, B]
    L_P_P = (alpha_1 * torch.logsumexp(t_values_log_a_alpha, -1)).sum()

    p_values_log_a_b = alpha_2.log() - KL_DG_DG(
        mu_expanded, var_expanded, centers_means_2, centers_vars_2
    )  # [B, M]
    L_P_Q = (alpha_1 * torch.logsumexp(p_values_log_a_b, -1)).sum()

    return L_P_P - L_P_Q


# Product-approximation of the lossy KL divergence of two Diagonal Gaussian Mixture distributions
def KL_lossy_DGM_DGM_prod(alpha_1, centers_means_1, centers_vars_1,
                           alpha_2, centers_means_2, centers_vars_2, dist_scale_mean, device='cuda'):
    M_value = centers_means_1.size(-2)

    mu_expanded  = expand_tensor(centers_means_1, dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(centers_vars_1,  dim_expansion=-2, num_repetitions=M_value)

    t_values_log_a_alpha = (
        alpha_1.log().unsqueeze(0).repeat(alpha_1.size(0), 1)
        + log_expect_lossy_DG_DG(centers_means_1.unsqueeze(0), centers_vars_1.unsqueeze(0),
                                  centers_means_1.unsqueeze(1), centers_vars_1.unsqueeze(1),
                                  dist_scale_mean, device)
    )  # [B, B]
    L_P_P = (alpha_1 * torch.logsumexp(t_values_log_a_alpha, -1)).sum()

    p_values_log_a_b = (
        alpha_2.log()
        + log_expect_lossy_DG_DG(mu_expanded, var_expanded, centers_means_2, centers_vars_2,
                                  dist_scale_mean, device)
    )  # [B, M]
    L_P_Q = (alpha_1 * torch.logsumexp(p_values_log_a_b, -1)).sum()

    return L_P_P - L_P_Q


# Variational-approximation of the lossy KL divergence of two Diagonal Gaussian Mixture distributions
def KL_lossy_DGM_DGM_var(alpha_1, centers_means_1, centers_vars_1,
                          alpha_2, centers_means_2, centers_vars_2, dist_scale_mean, device='cuda'):
    M_value = centers_means_1.size(-2)

    mu_expanded  = expand_tensor(centers_means_1, dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(centers_vars_1,  dim_expansion=-2, num_repetitions=M_value)

    t_values_log_a_alpha = (
        alpha_1.log().unsqueeze(0).repeat(alpha_1.size(0), 1)
        - KL_lossy_DG_DG(centers_means_1.unsqueeze(0), centers_vars_1.unsqueeze(0),
                          centers_means_1.unsqueeze(1), centers_vars_1.unsqueeze(1),
                          dist_scale_mean, device)
    )  # [B, B]
    L_P_P = (alpha_1 * torch.logsumexp(t_values_log_a_alpha, -1)).sum()

    p_values_log_a_b = (
        alpha_2.log()
        - KL_lossy_DG_DG(mu_expanded, var_expanded, centers_means_2, centers_vars_2,
                          dist_scale_mean, device)
    )  # [B, M]
    L_P_Q = (alpha_1 * torch.logsumexp(p_values_log_a_b, -1)).sum()

    return L_P_P - L_P_Q


# KL divergence of two diagonal Multivariate Gaussians
def KL_DG_DG(mean1, var1, mean2, var2):
    D_KL = (
        -0.5 * (1 + var1.log())
        + 0.5 * var2.log()
        + 0.5 * (mean2 - mean1).pow(2) / (var2 + eps_value)
        + 0.5 * var1 / (var2 + eps_value)
    ).sum(-1)
    return D_KL


# KL divergence of a diagonal Gaussian with the standard Gaussian
def KL_DG_SG(mean, var):
    D_KL = (-0.5 * (1 + var.log()) + 0.5 * mean.pow(2) + 0.5 * var).sum(-1)
    return D_KL


# Lossy KL divergence of two diagonal Multivariate Gaussians
def KL_lossy_DG_DG(mean1, var1, mean2, var2, dist_scale_mean, device='cuda'):
    all_zero = torch.zeros_like(mean1).to(device)
    all_one  = dist_scale_mean * torch.ones_like(var1).to(device)
    return (
        KL_DG_DG(mean1, all_one, mean2, all_one)
        + KL_DG_DG(all_zero, var1, all_zero, var2)
    )


def contribution_Gaussian_to_GM(mu, var, alpha, center_means, center_vars, update_centers_rule):
    M_value = center_means.size(-2)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)

    if update_centers_rule == 'expectation':
        gamma_values_log = alpha.log() + log_expect_DG_DG(mu_expanded, var_expanded, center_means, center_vars)
    elif update_centers_rule == 'D_KL':
        gamma_values_log = alpha.log() - KL_DG_DG(mu_expanded, var_expanded, center_means, center_vars)
    else:
        raise ValueError(f"Invalid update_centers_rule: '{update_centers_rule}'. Expected 'expectation' or 'D_KL'.")

    gamma_values = (gamma_values_log - torch.logsumexp(gamma_values_log, -1).unsqueeze(-1)).exp()  # [B, M]
    return gamma_values


def contribution_lossy_Gaussian_to_GM(mu, var, alpha, center_means, center_vars,
                                       update_centers_rule, dist_scale_mean, device='cuda'):
    M_value = center_means.size(-2)

    mu_expanded  = expand_tensor(mu,  dim_expansion=-2, num_repetitions=M_value)
    var_expanded = expand_tensor(var, dim_expansion=-2, num_repetitions=M_value)

    if update_centers_rule == 'expectation':
        gamma_values_log = alpha.log() + log_expect_lossy_DG_DG(
            mu_expanded, var_expanded, center_means, center_vars, dist_scale_mean, device
        )
    elif update_centers_rule == 'D_KL':
        gamma_values_log = alpha.log() - KL_lossy_DG_DG(
            mu_expanded, var_expanded, center_means, center_vars, dist_scale_mean, device
        )
    else:
        raise ValueError(f"Invalid update_centers_rule: '{update_centers_rule}'. Expected 'expectation' or 'D_KL'.")

    gamma_values = (gamma_values_log - torch.logsumexp(gamma_values_log, -1).unsqueeze(-1)).exp()  # [B, M]
    return gamma_values


def add_distortion(var, threshold, device='cuda'):
    sorted_var, _ = torch.sort(var, dim=-1)
    sorted_cumulated = torch.cumsum(sorted_var, dim=-1)
    range_mat = torch.arange(var.size(-1)).to(device) + 1

    Diff = torch.ones(var.size(0), var.size(1) + 1).to(device) * 1e20
    Diff[:, :var.size(1)] = range_mat.unsqueeze(0) * sorted_var - sorted_cumulated - threshold * var.size(-1)

    Diff_masked = Diff * (Diff > 0).int()
    Diff_masked[Diff_masked == 0] += 1e32

    index_last = torch.min(Diff_masked, dim=-1)[1] - 1
    index_flat = index_last + var.size(-1) * torch.arange(var.size(0)).to(device)

    level_distortion = (
        threshold * var.size(-1) + sorted_cumulated.view(-1)[index_flat]
    ) / (index_last + 1)

    return torch.clamp(level_distortion.unsqueeze(-1) - var, min=0).detach()
