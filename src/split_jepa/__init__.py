"""Split-JEPA World Models: Exact SADL + Leak-Free INTACT + Damped Flow Shader."""

from .sadl_sigreg import (
    EppsPulleySIGReg,
    ExactSADLLoss,
    effective_rank,
    pdf_proxy_sadl_loss,
)
from .encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from .intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
    damp_grad,
)
from .flow_shader import FlowShaderDiT
from .jepa_embedder import (
    PlatonicJEPAPredictor,
    QueueSADLSIGReg,
    RecurrentDepthJEPAEmbedder,
    compute_retrieval_metrics,
    jepa_prediction_loss,
    symmetric_infonce_loss,
)

__all__ = [
    "EppsPulleySIGReg",
    "ExactSADLLoss",
    "effective_rank",
    "pdf_proxy_sadl_loss",
    "BatchNormProjector",
    "CompactTextEncoder",
    "VisLatentEncoder",
    "EpisodicRingBuffer",
    "IsomorphicPredictor",
    "SplitWorldModelCore",
    "SurpriseGatedStateUpdater",
    "damp_grad",
    "FlowShaderDiT",
    "PlatonicJEPAPredictor",
    "QueueSADLSIGReg",
    "RecurrentDepthJEPAEmbedder",
    "compute_retrieval_metrics",
    "jepa_prediction_loss",
    "symmetric_infonce_loss",
]
