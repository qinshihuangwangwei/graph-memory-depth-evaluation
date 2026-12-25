"""Frozen configuration, provenance hashes, and offline network guard for Experiment 4.

ALL hyperparameters are pre-locked prior to running Experiment 4 on LoCoMo-10.
Zero retrospective parameter tuning is permitted.
"""
from __future__ import annotations

import hashlib
import http.client
import socket
import urllib.request
from pathlib import Path
from typing import Any

# =============================================================================
# 1. Paths (isolated output root; strictly read-only references to raw assets)
# =============================================================================

EXP4_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXP4_ROOT.parent
LOCOMO_RAW_PATH = WORKSPACE_ROOT / "code" / "ivrc_r9" / "data" / "locomo10.json"
MINILM_CACHE_DIR = Path.home() / ".cache" / "ivrc_minilm"

CACHE_DIR = EXP4_ROOT / "cache"
RESULTS_DIR = EXP4_ROOT / "results"
LOGS_DIR = EXP4_ROOT / "logs"

# =============================================================================
# 2. Full 64-char SHA-256 checksums of strictly read-only frozen inputs
# =============================================================================

EXPECTED_LOCOMO_SHA256 = (
    "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
)
EXPECTED_MINILM_SHA256: dict[str, str] = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
}

# =============================================================================
# 3. Frozen Model, Graph, Seed, Matching, Null, and Statistical Parameters
# =============================================================================

SPACY_MODEL_NAME = "en_core_web_sm"
MINILM_MAX_LEN = 256  # sentence-transformers/all-MiniLM-L6-v2 default; 0% truncation on LoCoMo-10

# Diffusion & PPR operators (locked to paper Section 3.3 defaults)
DIFFUSION_L = 3
DIFFUSION_LAMBDA = 0.85
PPR_ALPHA = 0.85
PPR_TOL = 1e-12
PPR_MAX_ITER = 500
RECVNORM_TAU_MULT_PRIMARY = 1.0  # Fixed c=1.0; NEVER tuned on test outcomes
RECVNORM_TAU_MULT_SENSITIVITY = (0.25, 0.5, 1.0, 2.0, 4.0)

# Hybrid fusion & tie-breaking
HYBRID_W_SEM = 0.5
HYBRID_W_GRAPH = 0.5
ZSCORE_VAR_EPS = 1e-12
TIE_TOL = 1e-12

# Primary Seed Strategy S1 (FROZEN prior to experiment execution)
# Selection rationale:
#   - K_link = 5 captures up to 5 synonymous/morphological graph entity aliases per
#     query mention (standard HippoRAG dense entity-linking fan-in without over-smoothing).
#   - theta_link = 0.50 filters unrelated entities on all-MiniLM-L6-v2 cosine scale
#     while preserving semantic paraphrases; deterministic argmax fallback guarantees
#     non-empty support whenever V_ent is non-empty.
# Semantic attribution boundary:
#   - S1 explicitly includes frontend MiniLM entity-linking semantics and MUST NOT be
#     attributed to pure graph structure or pure graph propagation.
SEED_S1_K_LINK = 5
SEED_S1_THETA_LINK = 0.50
SEED_S3_K_UTT = 5
SEED_S3_W_ENT = 0.5
SEED_S3_W_UTT = 0.5

# Module B matching calipers (aligned with Experiment 3)
CALIPER_5OBS_INF = 0.45
WP_WT_CALIPER = 0.25
WP_DIST_CALIPER = 0.35
WP_RANK_CALIPER = 0.50
WP_MATCH_DEPTH = 3
DIS_SEM_CALIPER = 0.25  # |z_sem(a*) - z_sem(b)| <= 0.25 SD
TARGET_MAX_SMD = 0.10

# Bipartite null models & mixing / Monte Carlo SE precision gate
NULL_INIT_DRAWS = 20          # Minimum initial draws R0=20 (NOT assumed sufficient)
NULL_ADAPTIVE_LADDER = (20, 40, 80)  # Adaptive doubling if MC SE > target
NULL_SWAPS_FACTOR = 20        # 20*|E| (unweighted) or 20*M (weighted) swap attempts
NULL_CHECKPOINTS = (1, 2, 5, 10, 20)
NULL_MC_SE_TARGET = 0.005     # 0.5 percentage points precision target
NULL_RHAT_MAX = 1.05          # Gelman-Rubin split-Rhat mixing threshold

# Cluster-consistent statistics (G = 10 conversations)
BOOT_REPS = 10000
WILD_BOOT_REPS = 10000
TOST_PRIMARY_MARGIN = 0.05

# Deterministic RNG seeds (strictly fixed across all modules)
SEED_RANKING = 20261206
SEED_MATCHING = 20261216
SEED_NULL_UNW = 20261226
SEED_NULL_WGT = 20261236
SEED_STATS = 20261246

FROZEN_CONFIG_MANIFEST: dict[str, Any] = {
    "spacy_model": SPACY_MODEL_NAME,
    "minilm_max_len": MINILM_MAX_LEN,
    "diffusion_L": DIFFUSION_L,
    "diffusion_lambda": DIFFUSION_LAMBDA,
    "ppr_alpha": PPR_ALPHA,
    "recvnorm_tau_mult_primary": RECVNORM_TAU_MULT_PRIMARY,
    "hybrid_weights": [HYBRID_W_SEM, HYBRID_W_GRAPH],
    "tie_tol": TIE_TOL,
    "zscore_var_eps": ZSCORE_VAR_EPS,
    "seed_s1": {
        "name": "S1_Entity_Linked_Dense_Soft",
        "k_link": SEED_S1_K_LINK,
        "theta_link": SEED_S1_THETA_LINK,
        "contains_frontend_minilm_semantics": True,
        "rationale": (
            "Pre-locked HippoRAG-inspired dense entity linking (K_link=5 captures aliases "
            "without diluting precision; theta_link=0.50 filters unrelated MiniLM cosines "
            "with argmax fallback). Frozen prior to running LoCoMo-10 Exp. 4."
        ),
    },
    "seed_s2": {
        "name": "S2_Lexical_Match_Entity_Baseline",
        "description": (
            "Lexical-match baseline without dense embedding-based entity linking "
            "(strictly NOT described as a 'completely semantics-free baseline')."
        ),
    },
    "seed_s3": {
        "name": "S3_Dual_Side_Utterance_Entity_Seed",
        "k_utt": SEED_S3_K_UTT,
        "w_ent": SEED_S3_W_ENT,
        "w_utt": SEED_S3_W_UTT,
    },
    "matching_calipers": {
        "5obs_inf": CALIPER_5OBS_INF,
        "wp_wt": WP_WT_CALIPER,
        "wp_dist": WP_DIST_CALIPER,
        "wp_rank": WP_RANK_CALIPER,
        "wp_depth": WP_MATCH_DEPTH,
        "dis_sem": DIS_SEM_CALIPER,
        "target_max_smd": TARGET_MAX_SMD,
    },
    "null_models": {
        "init_draws": NULL_INIT_DRAWS,
        "adaptive_ladder": list(NULL_ADAPTIVE_LADDER),
        "swaps_factor": NULL_SWAPS_FACTOR,
        "checkpoints": list(NULL_CHECKPOINTS),
        "mc_se_target": NULL_MC_SE_TARGET,
        "rhat_max": NULL_RHAT_MAX,
    },
    "stats": {
        "independent_unit": "conversation (G=10)",
        "boot_reps": BOOT_REPS,
        "wild_boot_reps": WILD_BOOT_REPS,
        "tost_margin": TOST_PRIMARY_MARGIN,
    },
}

# =============================================================================
# 4. SHA-256 Verification & Process-Level Python Offline Network Guard
# =============================================================================

_GUARD_INSTALLED = False
_INTERCEPTED_INTERFACES: list[str] = []


def sha256_file(path: Path) -> str:
    """Compute full 64-char lowercase SHA-256 hex digest of a file."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Required frozen file missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_frozen_minilm_weights_strict(
    cache_dir: Path = MINILM_CACHE_DIR,
    expected_hashes: dict[str, str] = EXPECTED_MINILM_SHA256,
) -> dict[str, dict[str, Any]]:
    """Verify all three local all-MiniLM-L6-v2 files strictly against 64-char SHA-256."""
    if not cache_dir.exists() or not cache_dir.is_dir():
        raise FileNotFoundError(f"HARD_FAIL: Frozen MiniLM cache directory missing: {cache_dir}")
    report: dict[str, dict[str, Any]] = {}
    for fname, exp_sha in expected_hashes.items():
        fpath = cache_dir / fname
        if not fpath.exists() or not fpath.is_file():
            raise FileNotFoundError(f"HARD_FAIL: Frozen MiniLM file missing: {fpath}")
        sz = fpath.stat().st_size
        if sz == 0:
            raise RuntimeError(f"HARD_FAIL: Frozen MiniLM file empty: {fpath}")
        act_sha = sha256_file(fpath)
        if act_sha != exp_sha.lower():
            raise RuntimeError(
                f"HARD_FAIL: SHA-256 mismatch for {fpath}: expected={exp_sha.lower()}, actual={act_sha}"
            )
        report[fname] = {"path": str(fpath), "size_bytes": sz, "sha256": act_sha, "match": True}
    return report


def install_offline_network_guard() -> list[str]:
    """Install Python stdlib network blocker (urllib, http.client, socket) in-process."""
    global _GUARD_INSTALLED, _INTERCEPTED_INTERFACES
    if _GUARD_INSTALLED:
        return list(_INTERCEPTED_INTERFACES)

    def _make_blocker(name: str):
        def _blocked(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"OFFLINE_GUARD: network access via {name} is strictly forbidden.")
        return _blocked

    urllib.request.urlopen = _make_blocker("urllib.request.urlopen")  # type: ignore[assignment]
    urllib.request.urlretrieve = _make_blocker("urllib.request.urlretrieve")  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _make_blocker("http.client.HTTPConnection.connect")  # type: ignore[assignment]
    http.client.HTTPSConnection.connect = _make_blocker("http.client.HTTPSConnection.connect")  # type: ignore[assignment]
    socket.create_connection = _make_blocker("socket.create_connection")  # type: ignore[assignment]
    socket.socket.connect = _make_blocker("socket.socket.connect")  # type: ignore[assignment]
    socket.socket.connect_ex = _make_blocker("socket.socket.connect_ex")  # type: ignore[assignment]
    socket.getaddrinfo = _make_blocker("socket.getaddrinfo")  # type: ignore[assignment]

    _INTERCEPTED_INTERFACES = [
        "urllib.request.urlopen",
        "urllib.request.urlretrieve",
        "http.client.HTTPConnection.connect",
        "http.client.HTTPSConnection.connect",
        "socket.create_connection",
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.getaddrinfo",
    ]
    _GUARD_INSTALLED = True
    return list(_INTERCEPTED_INTERFACES)


def verify_offline_guard_triggers() -> dict[str, str]:
    """Actively probe all 8 intercepted interfaces and confirm RuntimeError."""
    if not _GUARD_INSTALLED:
        raise RuntimeError("Offline guard must be installed before verification.")
    results: dict[str, str] = {}
    probes = [
        ("urllib.request.urlopen", lambda: urllib.request.urlopen("https://example.com")),
        ("urllib.request.urlretrieve", lambda: urllib.request.urlretrieve("https://example.com", "nul")),
        ("http.client.HTTPConnection.connect", lambda: http.client.HTTPConnection("example.com", 80).connect()),
        ("http.client.HTTPSConnection.connect", lambda: http.client.HTTPSConnection("example.com", 443).connect()),
        ("socket.create_connection", lambda: socket.create_connection(("127.0.0.1", 80), timeout=1)),
        ("socket.socket.connect", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 80))),
        ("socket.socket.connect_ex", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect_ex(("127.0.0.1", 80))),
        ("socket.getaddrinfo", lambda: socket.getaddrinfo("example.com", 80)),
    ]
    for name, fn in probes:
        try:
            fn()
        except RuntimeError as exc:
            if "OFFLINE_GUARD:" not in str(exc):
                raise AssertionError(f"Unexpected RuntimeError for {name}: {exc}") from exc
            results[name] = "BLOCKED"
        else:
            raise AssertionError(f"OFFLINE_GUARD FAILED to block {name}!")
    return results
