"""TriURC-Net multi-task network. All evaluation paths use the same modules."""
from typing import NamedTuple
import torch
from torch import nn
from .rpvc import RPVCEncoder
from .dmrr import DMRR
from .residual import DonorResidualGraph
from .rucc import RUCC
from .fusion import EvidenceFusion


class Output(NamedTuple):
    logit: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    graph: torch.Tensor
    encoded: torch.Tensor
    trust: torch.Tensor
    changed: torch.Tensor
    mix: torch.Tensor


class TriURCNet(nn.Module):
    """One model per fold. Preserve the random initialization order of V1-CNDH."""

    def __init__(self, assignment, prior, initial_mse, n_train, n_pairs):
        super().__init__()
        self.rpvc = RPVCEncoder(4, 11)
        self.rpvc.classifier = nn.Identity()
        self.dmrr = DMRR(assignment, prior)
        self.rucc = RUCC(initial_mse)
        self.fusion = EvidenceFusion(n_train)
        self.donor_graph = DonorResidualGraph(n_pairs)
        self.context = nn.Linear(32, 32, bias=False)
        self.pet_adapter = nn.Sequential(nn.Linear(67, 24), nn.GELU(), nn.Linear(24, 2))
        self.graph_aux = nn.Linear(32, 1)
        for layer in (
            self.dmrr.attention,
            self.dmrr.scales,
            self.pet_adapter[-1],
            self.graph_aux,
        ):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        for head in self.fusion.readout:
            nn.init.zeros_(head.linear)
        with torch.no_grad():
            self.fusion.task_mix.copy_(
                torch.tensor(
                    [
                        [0.75, 0.12, 0.12, 0.01],
                        [0.23, 0.75, 0.01, 0.01],
                        [0.23, 0.01, 0.75, 0.01],
                        [0.23, 0.01, 0.01, 0.75],
                    ]
                ).log()
            )

    def forward(
        self,
        x,
        present,
        c,
        mask,
        table,
        compact,
        subregions,
        refs,
        bank,
        local,
        *,
        cached=None,
        adjust=None,
        features=False,
        support=None
    ):
        """cached is a frozen teacher embedding. features=True initializes the support kernels."""
        if cached is None:
            cached = self.rpvc(x, present, c, mask, bank, *refs, 3)[0]
        compact = compact * present[..., None]
        deep, clinical, q, tokens, gain = self.dmrr(
            cached, table, present, compact, subregions, self.context
        )
        mean, risk, change = self.rucc(
            compact,
            table,
            tokens,
            q,
            deep,
            local,
            adjust,
            self.donor_graph,
            self.dmrr,
            self.pet_adapter,
        )
        roi, graph, trust = self.dmrr.pool(compact, present, mean, risk, gain, q)
        views = self.fusion.features(cached, table, roi, graph)
        if features:
            return views
        basis = self.fusion.evidence(views, present, support)
        measured, direct = self.dmrr.measured_stream(roi, present)
        logit, aux, mix = self.fusion(
            basis, graph, q, deep, clinical, measured, direct, self.graph_aux
        )
        return Output(logit, mean, risk, aux, cached, trust, change, mix)

    def load_legacy(self, state, *, flat):
        """Map MURH-Net V1 flat keys or PRISM-HG nested keys without changing tensors."""
        roots = {"rpvc": "backbone", "dmrr": "regions", "rucc": "completion",
                 "donor_graph": "edges"}
        mapped = {}
        used = set()
        for key in self.state_dict():
            prefix, sep, tail = key.partition(".")
            old = roots.get(prefix, prefix) + sep + tail
            if flat and prefix in {"dmrr", "rucc", "fusion", "donor_graph"}:
                old = tail
            if old not in state or old in used:
                raise ValueError(f"Missing or duplicate legacy key {old}")
            mapped[key] = state[old]
            used.add(old)
        if used != set(state):
            raise ValueError("Unexpected legacy checkpoint keys")
        self.load_state_dict(mapped, strict=True)
