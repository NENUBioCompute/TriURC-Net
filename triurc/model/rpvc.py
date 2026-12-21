import math
import torch
from torch import nn
from torch.nn import functional as F
from .cthg import (
    ClinicalEncoder,
    RegionEncoder,
    AttentionPool,
    CTHGLayer,
    masked_softmax,
    weighted_mean,
)


class RPVCEncoder(nn.Module):
    """Observed hypergraph → latent virtual nodes → reliability-weighted augmented graph.
    Stage 1 uses measured nodes, stage 2 adds virtual nodes, stage 3 adds propagation.
    """

    def __init__(self, fields, features, dim=32, dropout=0.15, guided=True):
        super().__init__()
        self.guided = guided
        self.clinical = ClinicalEncoder(fields, dim, dropout)
        self.image = nn.ModuleList(RegionEncoder(features, dim, dropout) for _ in range(2))
        self.pool = nn.ModuleList(AttentionPool(dim) for _ in range(2))
        self.observed = CTHGLayer(dim)
        self.augmented = CTHGLayer(dim)
        self.prompt = nn.Parameter(torch.empty(2, 90, dim).normal_(std=0.1))
        self.pattern = nn.Embedding(4, dim)
        self.prompt_context = nn.Linear(dim * 2, dim)
        self.prompt_attention = nn.MultiheadAttention(dim, 4, dropout=dropout, batch_first=True)
        self.prompt_norm = nn.LayerNorm(dim)
        self.reliability = nn.Sequential(nn.Linear(3 * dim + 1, dim), nn.GELU(), nn.Linear(dim, 1))
        self.fusion_query = nn.Linear(dim, dim)
        self.fusion_key = nn.Linear(dim, dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 5),
        )

    def encode_images(self, features, present):
        return torch.stack(
            [encoder(features[:, m], present[:, m]) for m, encoder in enumerate(self.image)], dim=1
        )

    def summaries(self, z):
        return torch.stack([pool(z[:, m]) for m, pool in enumerate(self.pool)], dim=1)

    def encode_bank(self, features, present, c, mask):
        z = self.encode_images(features, present)
        _, anchor, _ = self.clinical(c, mask)
        return self.summaries(z), z, anchor

    def _reference_messages(self, bank, same_refs, clinical_refs):
        h, z, clinical = bank
        same, cross = [], []
        for m in range(2):
            for destination, refs in ((same, same_refs[m]), (cross, clinical_refs[m])):
                summary, valid = weighted_mean(h[:, m], refs)
                roi, _ = weighted_mean(z[:, m], refs)
                destination.append((summary, roi, valid))
        summary, valid = weighted_mean(clinical, clinical_refs[2])
        if not self.guided:
            valid = torch.zeros_like(valid)
        same.append((summary, None, valid))
        return same, cross

    def forward(self, features, present, c, mask, bank, same_refs, clinical_refs, stage):
        tokens, anchor, token_mask = self.clinical(c, mask)
        coverage = mask.float().mean(dim=1, keepdim=True)
        if not self.guided:
            coverage = torch.zeros_like(coverage)
        guidance = anchor * coverage
        z = self.encode_images(features, present)
        h = torch.cat((self.summaries(z), anchor[:, None]), dim=1)
        active = F.pad(present, (0, 1), value=self.guided)
        same, cross = self._reference_messages(bank, same_refs, clinical_refs)
        h, z = self.observed(h, z, active, active.float(), guidance, same, cross)
        if stage == 1:
            generated, rho = torch.zeros_like(z), present.float()
        else:
            generated, rho = self.generate(
                present, h, z, cross, tokens, token_mask, guidance, coverage
            )
            z = torch.where(present[..., None, None], z, generated)
            h = torch.cat(
                (h[:, :2] + self.summaries(generated) * (~present)[..., None], h[:, 2:]), dim=1
            )
            if stage == 3:
                # A virtual target has no measured image for a similarity lookup.
                # Use clinically selected target-modality references in its IIHE slot.
                augmented_same = []
                for m in range(2):
                    augmented_same.append(
                        tuple(
                            torch.where(
                                present[:, m].view(-1, *([1] * (value.ndim - 1))),
                                value,
                                alternative,
                            )
                            for value, alternative in zip(same[m], cross[m])
                        )
                    )
                augmented_same.append(same[2])
                h, z = self.augmented(
                    h,
                    z,
                    F.pad(torch.ones_like(present), (0, 1), value=self.guided),
                    F.pad(rho, (0, 1), value=float(self.guided)),
                    guidance,
                    augmented_same,
                    cross,
                )
        image = h[:, :2] + self.summaries(z)
        query = self.fusion_query(guidance)
        score = torch.einsum("bd,bmd->bm", query, self.fusion_key(image)) / math.sqrt(
            image.shape[-1]
        )
        weights = masked_softmax(score + rho.clamp_min(1e-6).log(), rho > 0)
        fused = (image * weights[..., None]).sum(dim=1)
        return self.classifier(torch.cat((fused, anchor), dim=1)), generated, rho

    def generate(self, present, h, z, cross, tokens, token_mask, guidance, coverage):
        """Generate 90 latent vectors only for each missing image. No raw image synthesis."""
        generated = torch.zeros_like(z)
        rho = present.float()
        context = (h[:, :2] * present[..., None]).sum(dim=1) / present.sum(dim=1, keepdim=True)
        pattern = self.pattern(present[:, 0].long() + 2 * present[:, 1].long())
        reliabilities = []
        for m in range(2):
            missing = ~present[:, m]
            reliability = rho[:, m].clone()
            if missing.any():
                selected = missing.nonzero(as_tuple=True)[0]
                ref_roi = cross[m][1]
                query = (
                    self.prompt[m]
                    + (self.prompt_context(torch.cat((guidance, context), dim=1)) + pattern)[
                        :, None
                    ]
                )
                own = z[:, 1 - m, :, None]
                ref = ref_roi[:, :, None]
                clinical_tokens = tokens if self.guided else tokens[:, :0]
                clinical_active = token_mask if self.guided else token_mask[:, :0]
                keys = torch.cat(
                    (own, ref, clinical_tokens[:, None].expand(-1, 90, -1, -1)), dim=2
                )[selected]
                allowed = torch.cat(
                    (present[:, 1 - m : 2 - m], cross[m][2][:, None], clinical_active), dim=1
                )[selected]
                keys = keys.flatten(0, 1)
                padding = (~allowed).repeat_interleave(90, dim=0)
                q = query[selected].reshape(-1, 1, query.shape[-1])
                prompt, _ = self.prompt_attention(
                    q, keys, keys, key_padding_mask=padding, need_weights=False
                )
                roi = self.prompt_norm(query[selected] + prompt.reshape_as(query[selected]))
                generated[selected, m] = roi.to(generated.dtype)
                summary = self.pool[m](roi)
                confidence_input = torch.cat(
                    (summary, guidance[selected], context[selected], coverage[selected]), dim=1
                )
                reliability[selected] = (
                    self.reliability(confidence_input).sigmoid().flatten().to(rho.dtype)
                )
            reliabilities.append(reliability)
        rho = torch.stack(reliabilities, dim=1)
        return generated, rho
