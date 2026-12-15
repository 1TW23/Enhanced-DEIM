"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

# for register purpose
# from . import optim    # Training-only, not needed for inference
# from . import data     # Training-only, not needed for inference
from . import deim
from . import extre_module

from .backbone import *

from .backbone import (
    get_activation,
    FrozenBatchNorm2d,
    freeze_batch_norm2d,
)