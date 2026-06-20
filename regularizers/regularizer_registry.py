import regularizers.regularizer
import regularizers.vib_regularizer
import regularizers.gm_regularizer


# Maps reg_type strings to regularizer classes
Regularizer_REGISTRY = {
    'no_reg': regularizers.regularizer.Regularizer,
    'vib':    regularizers.vib_regularizer.VIBRegularizer,
    'gm':     regularizers.gm_regularizer.GMRegularizer,
}

# Lists the config parameters relevant to each regularizer
Regularizer_hyperparameters = {
    'no_reg': ['reg_type'],
    'vib':    ['reg_type', 'beta'],
    'gm':     [
        'reg_type', 'beta', 'num_centers', 'mov_coeff_mean', 'mov_coeff_var',
        'dist_scale_mean', 'dist_offset_var', 'noise_level',
        'sample_weight_method', 'mask_low_attention_factor', 'thr_update_centers_per_label',
        'perturbation_flag', 'thr_resetting_label', 'factor_resetting_center',
        'factor_detecting_unification', 'second_optimization',
    ],
}


def get_regularizer(regularizer_type: str, *args, **kwargs):
    """Factory function: instantiates and returns the correct regularizer."""
    if regularizer_type not in Regularizer_REGISTRY:
        raise ValueError(
            f"Unknown regularizer type: '{regularizer_type}'. "
            f"Available types: {list(Regularizer_REGISTRY.keys())}"
        )
    return Regularizer_REGISTRY[regularizer_type](*args, **kwargs)


def return_related_parameters():
    """Returns a copy of Regularizer_hyperparameters extended with _list variants."""
    extended = {}
    for reg_type, params in Regularizer_hyperparameters.items():
        extended[reg_type] = params + [p + '_list' for p in params]
    return extended
