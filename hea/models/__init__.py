"""Statistical models — ``lm``, ``glm``, ``gam``, ``bam``, ``gmm``, ``rq``,
``loess``.

Each model is a port of its R counterpart:

* :func:`lm`   — :func:`stats::lm`   — ordinary least squares
* :func:`glm`  — :func:`stats::glm`  — generalized linear models (Fisher IRLS)
* :func:`gam`  — :func:`mgcv::gam`   — penalized smooth additive models
* :func:`bam`  — :func:`mgcv::bam`   — gam with discrete-covariate speedup
* :func:`gmm`  — :func:`lme4::lmer` / :func:`lme4::glmer` — mixed-effects models
* :func:`rq`   — :func:`quantreg::rq` — linear quantile regression
* :func:`loess` — :func:`stats::loess` — local polynomial regression, with
  :func:`loess_control` and :func:`loess_smooth` (``loess.smooth``)
"""

from .bam import bam
from .gam import gam
from .glm import glm
from .gmm import gmm
from .lm import lm
from .loess import loess, loess_control, loess_smooth
from .rq import rq

__all__ = [
    "bam",
    "gam",
    "glm",
    "gmm",
    "lm",
    "loess",
    "loess_control",
    "loess_smooth",
    "rq",
]
