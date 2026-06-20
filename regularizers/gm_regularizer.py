import torch
import numpy as np

from regularizers.regularizer import Regularizer
from src.datasets import return_data
from regularizers.functions import KL_lossy_DG_DGM_var, contribution_lossy_Gaussian_to_GM


class GMRegularizer(Regularizer):
    def __init__(self, cfg_reg, dim_lv, device, model, cfg_dataset, train_size, class_size):
        super().__init__(cfg_reg, dim_lv, device)
        self.class_size = class_size
        self.eps = 1e-15
        self.model = model  # reference to the model in the solver, updated in-place
        self.dim_reg = self.dim_lv

        if not self.perturbation_flag:
            self.thr_resetting_label = 0
            self.factor_resetting_center = 0
            self.factor_detecting_unification = 0

        # Loading dataset needed for (re-)initialization
        self.data_loader_init, _, _, _ = return_data(
            cfg_dataset, min(self.class_size * 200, int(train_size / self.num_centers / 2), 1000)
        )
        self.data_loader_no_grad, _, _, _ = return_data(cfg_dataset, 512)

        # Defining means, variances, and mixture weights of centers
        self.means_centers  = torch.zeros(self.class_size * self.num_centers, self.dim_reg).to(self.device)
        self.vars_centers   = torch.ones(self.class_size * self.num_centers, self.dim_reg).to(self.device)
        self.alphas_centers = (torch.ones(self.class_size * self.num_centers).to(self.device) / self.num_centers)

        self.avg_mu_distance_per_label = torch.zeros(self.class_size).to(self.device)

        self.initialize_centers()
        self.no_grad_epoch()

    #########################################################################################
    def compute(self, mu, std, y, reduction='mean'):
        centers_mean_label  = self.means_centers.view(self.class_size, self.num_centers, self.dim_reg)[y, :, :]   # [B, M, K]
        centers_var_label   = self.vars_centers.view(self.class_size, self.num_centers, self.dim_reg)[y, :, :]    # [B, M, K]
        centers_alpha       = self.alphas_centers.view(self.class_size, self.num_centers)[y, :]                   # [B, M]

        var = std.pow(2)
        info_lossy_var = KL_lossy_DG_DGM_var(
            mu, var + self.dist_offset_var,
            centers_alpha, centers_mean_label, centers_var_label + self.dist_offset_var,
            self.dist_scale_mean, self.device,
        ).sum()

        if reduction == 'mean':
            info_lossy_var /= y.size(0)
        return info_lossy_var

    #########################################################################################
    def update_regularizer_parameters(self, mu, std, y, iter_info):
        if self.perturbation_flag and iter_info['first_iter_epoch']:
            self.average_distance(iter_info)
            self.reinitialization_perturbation(iter_info)

        self.update_centers(mu, std, y, iter_info)

    #########################################################################################
    def initialize_centers(self, center_indices_list=torch.tensor([])):
        centers_list_flag = center_indices_list.size(0) > 0

        if centers_list_flag:
            means_centers_copied = self.means_centers.clone().detach()
            means_centers_copied[center_indices_list, :] = 1e15

        counter_chosen_centers = 0
        classes_labels = torch.arange(self.class_size).to(self.device)

        while counter_chosen_centers < self.num_centers:
            for _, (images, labels) in enumerate(self.data_loader_init['training']):

                if centers_list_flag:
                    exit_flag = True
                    for ilabels in classes_labels:
                        if (ilabels * self.num_centers + counter_chosen_centers == center_indices_list).any():
                            exit_flag = False
                            break
                    if exit_flag:
                        counter_chosen_centers += 1
                        break

                x = images.to(self.device)
                y = labels.to(self.device)

                # Skip batches that don't contain all classes
                if y.unique().size(0) != self.class_size:
                    break

                with torch.no_grad():
                    (mu, std), _ = self.model(x)

                running_M = 1 if counter_chosen_centers == 0 else counter_chosen_centers

                centers_mean_label = self.means_centers.view(
                    self.class_size, self.num_centers, self.dim_reg
                )[y, :running_M, :]  # [B, running_M, dim_reg]

                centers_selected_ind = (
                    (centers_mean_label - mu.unsqueeze(1).repeat(1, running_M, 1)).pow(2)
                ).sum(-1).argmin(dim=1) + y * self.num_centers  # [B]

                center_mean_selected = self.means_centers[centers_selected_ind, :]
                min_distances = (center_mean_selected - mu).pow(2).sum(-1)  # [B]

                if centers_list_flag:
                    centers_mean_label = means_centers_copied.view(
                        self.class_size, self.num_centers, self.dim_reg
                    )[y, :, :]
                    centers_selected_ind = (
                        (centers_mean_label - mu.unsqueeze(1).repeat(1, self.num_centers, 1)).pow(2)
                    ).sum(-1).argmin(dim=1) + y * self.num_centers
                    center_mean_selected = means_centers_copied[centers_selected_ind, :]
                    min_distances = torch.min(min_distances, (center_mean_selected - mu).pow(2).sum(-1))

                for ilabels in classes_labels:
                    if not centers_list_flag or (ilabels * self.num_centers + counter_chosen_centers in center_indices_list):
                        index_i = (y == ilabels).nonzero(as_tuple=True)[0]
                        temp_i = index_i[torch.multinomial(min_distances[index_i], 1)]
                        self.means_centers.view(self.class_size, self.num_centers, self.dim_reg)[ilabels, counter_chosen_centers, :] = mu[temp_i].detach()
                        self.vars_centers.view(self.class_size, self.num_centers, self.dim_reg)[ilabels, counter_chosen_centers, :] = std.pow(2)[temp_i].detach()

                counter_chosen_centers += 1
                if counter_chosen_centers > self.num_centers - 1:
                    break

        if centers_list_flag:
            del means_centers_copied

    #########################################################################################
    def no_grad_epoch(self, iter_info=None):
        if iter_info is None:
            iter_info = {
                'global_iter': 0, 'global_epoch': 0,
                'first_iter_epoch': True,
                'track_stats': False, 'track_stats_verbose': False,
            }

        for _, (images, labels) in enumerate(self.data_loader_no_grad['training']):
            x = images.to(self.device)
            y = labels.to(self.device)
            with torch.no_grad():
                (mu, std), _ = self.model(x)
            self.update_regularizer_parameters(mu, std, y, iter_info)
            iter_info['first_iter_epoch'] = False

    #########################################################################################
    def update_centers(self, mu, std, y, iter_info):
        centers_mean_label = self.means_centers.view(self.class_size, self.num_centers, self.dim_reg)[y, :, :]   # [B, M, K]
        centers_var_label  = self.vars_centers.view(self.class_size, self.num_centers, self.dim_reg)[y, :, :]    # [B, M, K]
        centers_alpha      = self.alphas_centers.view(self.class_size, self.num_centers)[y, :]                   # [B, M]

        var = std.pow(2)
        gamma_values_KL_lossy = contribution_lossy_Gaussian_to_GM(
            mu, var + self.dist_offset_var,
            centers_alpha, centers_mean_label, centers_var_label + self.dist_offset_var,
            'D_KL', self.dist_scale_mean, self.device,
        )

        if iter_info['first_iter_epoch'] and iter_info['track_stats_verbose']:
            print(f"Epoch {iter_info['global_epoch']}: avg gamma std = {gamma_values_KL_lossy.std(dim=-1).mean().item():.2f}")

        gamma_indices = (
            torch.arange(self.num_centers).reshape(1, self.num_centers).to(self.device).repeat(y.shape[0], 1)
            + self.num_centers * y[:, None]
        )
        moving_centers_gamma = torch.zeros(y.shape[0], self.class_size * self.num_centers).to(self.device).scatter_(
            1, gamma_indices, gamma_values_KL_lossy
        )
        beta_values = moving_centers_gamma.sum(dim=0)

        # Low-attention masking: redirect neglected centers toward the best center of their class
        mask_low = (beta_values < 1 / self.num_centers / self.mask_low_attention_factor).int().view(-1, 1).repeat(1, self.dim_reg)
        best_indices = (
            beta_values.view(self.class_size, self.num_centers).max(dim=1)[1]
            + self.num_centers * torch.arange(self.class_size).to(self.device)
        ).view(-1, 1).repeat(1, self.num_centers).view(-1)

        # Update means
        center_weighted_mean = torch.matmul(moving_centers_gamma.T, mu) / (beta_values.unsqueeze(-1).repeat(1, self.dim_reg) + self.eps)
        noise = self.noise_level * torch.randn(center_weighted_mean.size()).to(self.device) / np.sqrt(self.dim_reg)
        center_weighted_mean = (1 - mask_low) * center_weighted_mean + mask_low * center_weighted_mean[best_indices, :]

        sufficient_samples = (
            beta_values.view(self.class_size, self.num_centers).sum(-1) > self.thr_update_centers_per_label
        ).int().view(self.class_size, 1, 1).repeat(1, self.num_centers, self.dim_reg).view(self.class_size * self.num_centers, self.dim_reg)

        coeff_mean_old = 1 - self.mov_coeff_mean * sufficient_samples
        self.means_centers *= coeff_mean_old
        self.means_centers += (1 - coeff_mean_old) * center_weighted_mean
        self.means_centers += noise

        # Update variances
        center_weighted_var = torch.matmul(moving_centers_gamma.T, var) / (beta_values.unsqueeze(-1).repeat(1, self.dim_reg) + self.eps)
        center_weighted_var = (1 - mask_low) * center_weighted_var + mask_low * center_weighted_var[best_indices, :]

        coeff_var_old = 1 - self.mov_coeff_var * sufficient_samples
        self.vars_centers *= coeff_var_old
        self.vars_centers += (1 - coeff_var_old) * center_weighted_var

        # Update mixture weights
        coeff_old_alpha = coeff_mean_old[:, 0]
        self.alphas_centers *= coeff_old_alpha
        self.alphas_centers += (1 - coeff_old_alpha) * (
            beta_values.view(self.class_size, self.num_centers)
            / (beta_values.view(self.class_size, self.num_centers).sum(dim=-1, keepdim=True) + self.eps)
        ).view(self.class_size * self.num_centers)
        # Renormalize
        self.alphas_centers = (
            self.alphas_centers.view(self.class_size, self.num_centers)
            / self.alphas_centers.view(self.class_size, self.num_centers).sum(dim=-1, keepdim=True)
        ).view(self.class_size * self.num_centers)

    #########################################################################################
    def sample_lv(self):
        eps_noise = torch.empty_like(self.means_centers).normal_().to(self.device)
        label = (
            torch.arange(self.class_size).unsqueeze(-1).repeat(1, self.num_centers)
            .view(self.class_size * self.num_centers).to(self.device)
        )
        if self.sample_weight_method == 'uniform':
            sampled_weights = 1 / self.num_centers
        elif self.sample_weight_method == 'alpha':
            sampled_weights = self.alphas_centers

        sampled_lv = self.means_centers + eps_noise * self.vars_centers.sqrt()
        return sampled_weights, sampled_lv, label

    #########################################################################################
    def average_distance(self, iter_info):
        N = 4
        counter = 0
        y_counts = torch.zeros(self.class_size).to(self.device)
        total_mu_distance = torch.zeros(self.class_size).to(self.device)

        for _, (images, labels) in enumerate(self.data_loader_no_grad['training']):
            counter += 1
            if counter > N:
                break
            x = images.to(self.device)
            y = labels.to(self.device)
            with torch.no_grad():
                (mu, std), _ = self.model(x)

            temp_mu_scatter = torch.zeros(self.class_size, y.size(0), self.dim_reg).to(self.device)
            temp_mu_scatter.scatter_(
                0,
                y.view(1, y.size(0), 1).repeat(self.class_size, 1, self.dim_reg),
                mu.unsqueeze(0).repeat(self.class_size, 1, 1),
            )
            total_mu_distance += (
                ((temp_mu_scatter.unsqueeze(1) - temp_mu_scatter.unsqueeze(2)).pow(2).sum(-1))
                * (y.unsqueeze(0) == y.unsqueeze(-1)).int().unsqueeze(0).repeat(self.class_size, 1, 1)
            ).sum(-1).sum(-1)

            counts = y.unique(return_counts=True)[1]
            y_counts += counts * (counts - 1)

        self.avg_mu_distance_per_label = total_mu_distance / (y_counts + self.eps)

        if iter_info['track_stats_verbose']:
            print(f"Epoch {iter_info['global_epoch']}: avg mu distance per label = {self.avg_mu_distance_per_label.mean().item():.2f}")

    #########################################################################################
    def reinitialization_perturbation(self, iter_info):
        # Average intra-class distance between centers
        intra_dist = (
            self.means_centers.view(self.class_size, self.num_centers, -1).unsqueeze(1)
            - self.means_centers.view(self.class_size, self.num_centers, -1).unsqueeze(2)
        ).pow(2).sum(-1).sum(-1).sum(-1) / (self.num_centers * (self.num_centers - 1))

        unified_centers = (
            (
                (intra_dist < self.avg_mu_distance_per_label / self.factor_detecting_unification)
                .nonzero().squeeze(-1) * self.num_centers
            ).view(-1, 1) + torch.arange(self.num_centers).to(self.device).view(1, -1)
        ).view(-1)

        single_effective = (
            (
                (self.alphas_centers.view(self.class_size, self.num_centers).max(dim=1)[0] > self.thr_resetting_label)
                .nonzero().squeeze(-1) * self.num_centers
            ).view(-1, 1) + torch.arange(self.num_centers).to(self.device).view(1, -1)
        ).view(-1)

        bad_centers = (self.alphas_centers < 1 / self.num_centers / self.factor_resetting_center).nonzero().squeeze(-1)
        center_indices_list = torch.cat((bad_centers, single_effective, unified_centers)).unique()

        if center_indices_list.size(0) > 0:
            self.alphas_centers[center_indices_list] = 0

            realloc_coeff = (
                (self.alphas_centers.view(self.class_size, self.num_centers) > 0).int().sum(-1, keepdim=True)
                / self.num_centers
            )
            new_values = (
                (1 - realloc_coeff)
                / (self.alphas_centers.view(self.class_size, self.num_centers) == 0).int().sum(-1, keepdim=True)
            ).repeat(1, self.num_centers).view(-1)

            self.alphas_centers = (self.alphas_centers.view(self.class_size, self.num_centers) * realloc_coeff).view(-1)
            self.alphas_centers[center_indices_list] = new_values[center_indices_list]
            self.alphas_centers = (
                self.alphas_centers.view(self.class_size, self.num_centers)
                / self.alphas_centers.view(self.class_size, self.num_centers).sum(-1, keepdim=True)
            ).view(-1)

            self.initialize_centers(center_indices_list)

            if iter_info['track_stats_verbose']:
                print(
                    f"Epoch {iter_info['global_epoch']}: reinitialized {center_indices_list.size(0)} centers "
                    f"({unified_centers.size(0) // self.num_centers} unified labels, "
                    f"{single_effective.size(0) // self.num_centers} single-effective labels, "
                    f"{bad_centers.size(0)} low-weight centers)"
                )
