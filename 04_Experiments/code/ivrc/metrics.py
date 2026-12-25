"""Metrics for prospective passive activation (manuscript Section 5.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .generator import Probe, Stream


def _last_positions(items, t: int) -> dict[int, int]:
    last: dict[int, int] = {}
    for i in range(t):
        last[int(items[i])] = i
    return last


@dataclass
class Aggregate:
    n_probes: int = 0
    n_fired: int = 0
    rec_sum: float = 0.0
    prec_sum: float = 0.0
    far_rec_sum: float = 0.0
    n_far_probes: int = 0
    far_prec_num: float = 0.0
    far_prec_den: float = 0.0
    far_mass_num: float = 0.0
    far_mass_den: float = 0.0
    decoy_num: float = 0.0
    decoy_den: float = 0.0
    z_sum: float = 0.0
    theta_sum: float = 0.0

    def summary(self) -> dict:
        def safe(num, den):
            return num / den if den else float("nan")
        return {
            "n_probes": self.n_probes,
            "fire_rate": safe(self.n_fired, self.n_probes),
            "rec@k": safe(self.rec_sum, self.n_probes),
            "prec@k": safe(self.prec_sum, self.n_probes),
            "far_rec@k": safe(self.far_rec_sum, self.n_far_probes),
            "far_prec": safe(self.far_prec_num, self.far_prec_den),
            "far_mass+": safe(self.far_mass_num, self.far_mass_den),
            "decoy_prec": safe(self.decoy_num, self.decoy_den),
            "mean_z": safe(self.z_sum, self.n_probes),
            "mean_theta": safe(self.theta_sum, self.n_probes),
        }


def evaluate(
    stream: Stream,
    method_outputs: dict[int, list[tuple[int, float]]],
    *,
    k: int,
    far_frac: float,
    fired: dict[int, bool] | None = None,
    z: dict[int, float] | None = None,
    theta: dict[int, float] | None = None,
) -> Aggregate:
    """Evaluate one method's outputs on the true-relevance probes and decoy probes."""
    agg = Aggregate()
    tau = far_frac * stream.T

    for p in stream.probes:
        agg.n_probes += 1
        if fired is not None and fired.get(p.t):
            agg.n_fired += 1
        if z is not None and p.t in z:
            agg.z_sum += z[p.t]
        if theta is not None and p.t in theta:
            agg.theta_sum += theta[p.t]

        top = [tok for tok, _ in method_outputs.get(p.t, [])][:k]
        last = _last_positions(stream.items, p.t)
        dist = {tok: p.t - last[tok] for tok in last}

        targets = p.targets
        hits = [tok for tok in top if tok in targets]
        if targets:
            agg.rec_sum += len(hits) / len(targets)
        agg.prec_sum += len(hits) / k

        far_targets = [a for a in targets if dist.get(a, 0) > tau]
        if far_targets:
            agg.n_far_probes += 1
            agg.far_rec_sum += sum(1 for tok in top if tok in far_targets) / len(far_targets)
        far_activations = [tok for tok in top if dist.get(tok, 0) > tau]
        agg.far_prec_den += len(far_activations)
        agg.far_prec_num += sum(1 for tok in far_activations if tok in targets)

        far_hits = [tok for tok in hits if dist.get(tok, 0) > tau]
        agg.far_mass_den += len(hits)
        agg.far_mass_num += len(far_hits)

    for p in stream.decoy_probes:
        top = [tok for tok, _ in method_outputs.get(p.t, [])][:k]
        agg.decoy_den += k
        agg.decoy_num += sum(1 for tok in top if tok in p.targets)

    return agg


def base_rate(stream: Stream, t: int, targets: list[int]) -> float:
    seen = len({int(x) for x in stream.items[:t]})
    return len(targets) / seen if seen else 0.0


def aggregate_over_streams(aggs: list[Aggregate]) -> Aggregate:
    out = Aggregate()
    for a in aggs:
        for f in ("n_probes", "n_fired", "rec_sum", "prec_sum", "far_rec_sum",
                  "n_far_probes", "far_prec_num", "far_prec_den", "far_mass_num",
                  "far_mass_den", "decoy_num", "decoy_den", "z_sum", "theta_sum"):
            setattr(out, f, getattr(out, f) + getattr(a, f))
    return out
