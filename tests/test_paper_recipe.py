import math

import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mad.configs import MADConfig, MADModelConfig, load_yml, make_benchmark_mad_configs
from mad.model import PLModelWrap
from mad.model.layers import SwiGLU
from mad.paths import make_log_path
from mad.registry import model_registry


def test_paper_benchmark_settings():
    configs = make_benchmark_mad_configs()
    assert len(configs) == 396
    assert len({config.dataset_path for config in configs}) == 66
    assert all(config.batch_size == 128 and config.epochs == 200 for config in configs)
    assert all(config.num_test_examples == 1280 for config in configs)
    assert all(config.adamw_betas == (0.9, 0.98) for config in configs)
    assert all(config.accuracy_stopping_threshold == 0.999 for config in configs)
    attention = load_yml('configs/layers/mh-attention.yml')
    assert attention['qkv_proj_bias'] is attention['out_proj_bias'] is False
    swiglu = SwiGLU(**load_yml('configs/layers/swiglu.yml'))
    assert swiglu.w1.out_features == swiglu.w2.out_features == swiglu.w3.in_features == 512
    assert SwiGLU(dim=128).w1.out_features == 352


def test_optimizer_and_stopping_settings_identify_trials():
    baseline = MADConfig()
    different_betas = MADConfig(adamw_betas=(0.9, 0.999))
    no_threshold = MADConfig(accuracy_stopping_threshold=None)
    paths = {make_log_path('logs', config, 'test') for config in
             (baseline, different_betas, no_threshold)}
    assert len(paths) == 3
    assert len({config.dataset_path for config in (baseline, different_betas, no_threshold)}) == 1


def test_custom_layer_constructor_and_settings(monkeypatch):
    monkeypatch.setitem(model_registry, 'language-model', lambda **kwargs: kwargs)
    config = MADModelConfig(layers=['mh-attention', 'swiglu'] * 2)
    built = config.build_model_from_registry(
        layer_factories={'mh-attention': nn.Identity},
        layer_overrides={'mh-attention': {'custom_option': 1}},
    )
    assert built['layers'][0] is built['layers'][2] is nn.Identity
    assert built['layer_cfgs'][0]['custom_option'] == 1
    assert built['layer_cfgs'][1]['dim_inner'] == 512


def test_paper_scheduler_steps_in_lightning():
    model = nn.Sequential(nn.Embedding(4, 8), nn.Linear(8, 4))
    model.vocab_size = 4
    config = MADConfig(lr=1e-3)
    wrapper = PLModelWrap(model, config)
    samples = torch.zeros(4, 8, dtype=torch.long)
    loader = DataLoader(TensorDataset(samples, samples), batch_size=2)
    trainer = pl.Trainer(
        accelerator='cpu', devices=1, max_epochs=2, logger=False,
        enable_checkpointing=False, enable_model_summary=False,
        enable_progress_bar=False, num_sanity_val_steps=0,
    )
    trainer.fit(wrapper, loader, loader)
    optimizer = trainer.optimizers[0]
    scheduler = trainer.lr_scheduler_configs[0].scheduler
    expected_lr = config.min_lr + (config.lr - config.min_lr) * (
        1 + math.cos(math.pi * 2 / config.epochs)
    ) / 2
    assert optimizer.param_groups[0]['betas'] == (0.9, 0.98)
    assert scheduler.last_epoch == 2
    assert math.isclose(scheduler.get_last_lr()[0], expected_lr)
