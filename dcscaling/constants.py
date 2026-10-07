"""Constants shared across the study.

MODEL_PARAMS holds total parameter counts (untied embedding and lm_head plus
the transformer) for each size in dcscaling/train/models.py, taken at
vocab_size = 32,100. The paper's fits and its model tables use these counts;
dcscaling/data/runs.csv carries them per run in ``params_total`` (and the
non-embedding count in ``params_nonembed``). This table also covers the sizes
used only for the prescriptive validation runs.

They follow from each config as 2 V d + L (4 d^2 + 3 d d_ff + 2 d) + d
(tests/test_train.py checks this). The trained models' vocabulary is slightly
larger (``reserve_extra_vocab``); the difference is under 0.01% of the
parameters and moves no reported number.
"""

# Total parameters (embedding + non-embedding)
MODEL_PARAMS = {
    # The scaling sweep
    "15m": 15.87e6,
    "25m": 24.83e6,
    "35m": 35.30e6,
    "50m": 48.25e6,
    "125m": 134.26e6,
    "250m": 245.60e6,
    "500m": 488.55e6,
    "750m": 778.16e6,
    "1b": 1128.98e6,
    # Held-out prescriptive validation only
    "280m": 284.14e6,
    "350m": 374.07e6,
    "390m": 392.51e6,
    "550m": 549.51e6,
    "700m": 696.02e6,
    "830m": 834.79e6,
    "950m": 948.05e6,
    "2.2b": 2186.50e6,
    "2.5b": 2543.46e6,
    "3b": 2881.22e6,
    "5b": 5029.22e6,
}

DATA_BUDGET_TOKENS = {
    "50M": 50e6,
    "100M": 100e6,
    "200M": 200e6,
    "400M": 400e6,
    "800M": 800e6,
    "1500M": 1500e6,
    "3B": 3e9,
    "6B": 6e9,
}

# The weight-decay sweep: one entry per λ, in the order the paper presents them.
# ``label``/``color``/``style`` are the display conventions shared by every
# figure that draws the four arms together.
WD_SWEEP = [
    {"wd": 0.1, "label": "λ=0.1", "color": "#4477AA", "style": "-"},
    {"wd": 0.5, "label": "λ=0.5", "color": "#CCBB44", "style": "--"},
    {"wd": 1.0, "label": "λ=1.0", "color": "#EE6677", "style": "-."},
    {"wd": 3.0, "label": "λ=3.0", "color": "#AA3377", "style": ":"},
]
