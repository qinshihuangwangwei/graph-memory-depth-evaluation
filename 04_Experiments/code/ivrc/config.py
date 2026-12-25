"""ivrc configuration objects.

Every parameter carries a `source` note (see PREREG in ../guides/prereg_draft.md).
Confirmatory runs must use `Config.full()`; smoke runs use `Config.smoke()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class GenConfig:
    # stream
    T: int = 1000
    n_events: int = 80
    window: int = 10
    n_clusters: int = 10
    # relevance graph
    mean_out_degree: float = 1.2
    rho: float = 0.15          # fraction of relevant edges that are local (<= window)
    # co-occurrence channel
    kappa: float = 1.0         # P(bridge inserted) for each non-local true edge
    nu: float = 0.0            # decoy density relative to the number of bridges
    m_paths: int = 1           # reserved for the convergence manipulation (not yet used)
    # placement / evaluation
    far_frac: float = 0.7      # a pair is "far" if distance > far_frac * T
    horizon: int = 40          # forecast horizon (reserved; probes use the future event)
    seed: int = 0

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class MechConfig:
    window: int = 10
    gamma: float = 0.9         # edge-weight decay with distance (dev-set default)
    beta: float = 0.8          # activity-trace decay (dev-set default)
    h: int = 50                # activity-trace length (dev-set default)
    h_ref: int = 20            # refractory period for the output (< Delta = 40)
    k: int = 5                 # top-k activation budget
    L: int = 3                 # diffusion steps; overridden by derive_L() if target_mu set
    target_mu: float = 1.5     # desired mean offspring number (theory)
    epsilon: float = 1e-3      # survival threshold used to derive L
    alpha_fa: float = 0.01     # per-step false-alarm rate (preregistered)
    null_B: int = 20           # number of configuration-model null graphs for theta
    activation: str = "null_calibrated"   # "null_calibrated" | "always" (scheme C dev test)
    scoring: str = "sum"                  # "sum" (paper formula) | "maxpath" (dev variant)
    intermediate_penalty: float = 0.5    # eta for intermediate nodes in maxpath scoring

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class EvalConfig:
    k: int = 5
    far_frac: float = 0.7
    seed: int = 0

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class Config:
    gen: GenConfig = field(default_factory=GenConfig)
    mech: MechConfig = field(default_factory=MechConfig)
    ev: EvalConfig = field(default_factory=EvalConfig)
    condition: str = "NULL"

    # ---------- factories ----------
    @classmethod
    def smoke(cls, condition: str = "NULL", seed: int = 0) -> "Config":
        """Small, fast configuration used by tests and the smoke run."""
        gen = GenConfig(T=300, n_events=30, window=5, n_clusters=6, seed=seed)
        mech = MechConfig(window=5, h=20, h_ref=20, null_B=5, k=5)
        return cls(gen=gen, mech=mech, condition=condition)

    @classmethod
    def full(cls, condition: str, seed: int) -> "Config":
        """Preregistered size (do not run on test seeds before registration).

        Primary design: continuous activation (no gate). The optional gating
        variant is exploratory and is not run in the confirmatory analysis.
        """
        if condition not in PRIMARY_CONDITIONS:
            raise ValueError(f"{condition} is not a preregistered condition")
        return cls(gen=GenConfig(seed=seed),
                   mech=MechConfig(null_B=0, activation="always"),
                   condition=condition)

    def replace_gen(self, **kw) -> "Config":
        return replace(self, gen=replace(self.gen, **kw))

    def replace_mech(self, **kw) -> "Config":
        return replace(self, mech=replace(self.mech, **kw))

    def describe(self) -> dict:
        return {"condition": self.condition, "gen": self.gen.describe(),
                "mech": self.mech.describe(), "eval": self.ev.describe()}


PRIMARY_CONDITIONS: tuple[str, ...] = (
    "NULL", "K025", "K050", "K075", "SIGNAL+", "DECOY",
)


def condition_overrides(name: str) -> dict:
    """Map a condition name to generator overrides (Table 2 of the manuscript)."""
    table = {
        "NULL":      dict(kappa=0.0, nu=0.0),
        "K025":      dict(kappa=0.25, nu=0.0),
        "K050":      dict(kappa=0.50, nu=0.0),
        "K075":      dict(kappa=0.75, nu=0.0),
        "SIGNAL+":   dict(kappa=1.0, nu=0.0),
        "DECOY":     dict(kappa=1.0, nu=0.3),
        # CONF/m_paths was dropped before preregistration; the generator does
        # not implement path multiplicity (see guides/prereg_draft.md v0.94).
    }
    if name not in table:
        raise KeyError(f"unknown condition: {name}")
    return table[name]
