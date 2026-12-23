"""Model exports, loaded only when requested."""

from importlib import import_module

_EXPORTS = {
    'PLModelWrap': '.pl_model_wrapper',
    'LanguageModel': '.language_model',
    'AutoEncoder': '.auto_encoder',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
