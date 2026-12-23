"""Layer exports without importing unused optional CUDA extensions."""

from importlib import import_module

_EXPORTS = {
    'Mlp': '.mlp',
    'SwiGLU': '.mlp',
    'MoeMlp': '.mlp',
    'Attention': '.attention',
    'LinearAttention': '.attention_linear',
    'GatedLinearAttention': '.attention_gated_linear',
    'HyenaOperator': '.hyena',
    'MultiHeadHyenaOperator': '.hyena',
    'HyenaExpertsOperator': '.hyena',
    'Mamba': '.mamba',
    'channel_mixer_rwkv5_wrapped': '.rwkv',
    'channel_mixer_rwkv6_wrapped': '.rwkv',
    'time_mixer_rwkv5_wrapped_bf16': '.rwkv',
    'time_mixer_rwkv6_wrapped_bf16': '.rwkv',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
