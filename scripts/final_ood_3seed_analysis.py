import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()

S42 = (
    ROOT / "outputs" /
    "ood_librispeech_dns_7snr_chunked256" /
    "_seed42_consolidated"
)

SNEW = ROOT / "outputs" / "ood_multiseed"

OUT = ROOT / "outputs" / "ood_multiseed_final_analysis"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEMS = ["A0", "A2", "A3", "A5"]
SEEDS = [42, 2026, 3407]

SNRS = [-20, -15, -10, -5, 0, 5, 10]

METRICS = [
    "pesq",
    "stoi",
    "estoi",
    "si_sdr",
    "snr_ref",
]

CONTRASTS = [
    ("A2", "A0"),
    ("A3", "A2"),
    ("A5", "A2"),
]

WINDOWS = {
    "ALL": lambda d:
        np.ones(len(d), dtype=bool),

    "SNR_LE_0": lambda d:
        d["target_snr_db"] <= 0,

    "SNR_LE_MINUS10": lambda d:
        d["target_snr_db"] <= -10,
}

N_BOOT = 10000
BOOT_SEED = 20261027


# ============================================================
# LOAD
# ============================================================

frames = {}

print("=" * 100)
print("LOADING ALL 12 VERIFIED OOD RUNS")
print("=" * 100)

for system in SYSTEMS:

    for seed in SEEDS:

        if seed == 42:
            path = S42 / f"{system}_seed42.csv"
        else:
            path = SNEW / f"{system}_seed{seed}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = {
            "case_id",
            "utt_id",
            "target_snr_db",
            *METRICS,
        }

        missing = required - set(df.columns)

        if missing:
            raise RuntimeError(
                f"{system} seed{seed}: "
                f"missing columns {sorted(missing)}"
            )

        df["case_id"] = df["case_id"].astype(str)
        df["utt_id"] = df["utt_id"].astype(str)

        df["target_snr_db"] = pd.to_numeric(
            df["target_snr_db"],
            errors="raise"
        )

        for m in METRICS:
            df[m] = pd.to_numeric(
                df[m],
                errors="coerce"
            )

            if not np.isfinite(df[m]).all():
                raise RuntimeError(
                    f"{system} seed{seed}: "
                    f"non-finite {m}"
                )

        if len(df) != 18340:
            raise RuntimeError(
                f"{system} seed{seed}: "
                f"{len(df)} rows"
            )

        if df["case_id"].nunique() != 18340:
            raise RuntimeError(
                f"{system} seed{seed}: "
                "case IDs are not unique"
            )

        if df["utt_id"].nunique() != 2620:
            raise RuntimeError(
                f"{system} seed{seed}: "
                f"{df['utt_id'].nunique()} utterances"
            )

        snrs = sorted(
            df["target_snr_db"]
            .unique()
            .tolist()
        )

        if snrs != SNRS:
            raise RuntimeError(
                f"{system} seed{seed}: "
                f"unexpected SNRs {snrs}"
            )

        frames[(system, seed)] = df

        print(
            f"{system} seed{seed}: "
            "18340 cases | 2620 utterances | PASS"
        )


# ============================================================
# CROSS-RUN CASE-ID INTEGRITY
# ============================================================

print("\n" + "=" * 100)
print("CROSS-RUN CASE-ID AUDIT")
print("=" * 100)

reference = set(
    frames[("A0", 42)]["case_id"]
)

audit_rows = []

for system in SYSTEMS:
    for seed in SEEDS:

        df = frames[(system, seed)]

        same_cases = (
            set(df["case_id"]) == reference
        )

        status = (
            "PASS"
            if same_cases
            else "CHECK"
        )

        audit_rows.append({
            "system": system,
            "seed": seed,
            "rows": len(df),
            "unique_cases":
                df["case_id"].nunique(),
            "unique_utterances":
                df["utt_id"].nunique(),
            "case_set_match":
                same_cases,
            "status": status,
        })

        print(
            f"{system} seed{seed}: {status}"
        )

audit = pd.DataFrame(audit_rows)

audit.to_csv(
    OUT / "OOD_3Seed_Data_Integrity.csv",
    index=False
)

if not (audit["status"] == "PASS").all():
    raise RuntimeError(
        "Case-set mismatch detected."
    )


# ============================================================
# PER-SEED SUMMARY
# ============================================================

summary_rows = []

for system in SYSTEMS:
    for seed in SEEDS:

        df = frames[(system, seed)]

        for window, selector in WINDOWS.items():

            sub = df.loc[
                selector(df)
            ]

            for metric in METRICS:

                summary_rows.append({
                    "system": system,
                    "seed": seed,
                    "window": window,
                    "metric": metric,
                    "n_cases": len(sub),
                    "mean":
                        float(sub[metric].mean()),
                    "sd_cases":
                        float(sub[metric].std(ddof=1)),
                })

per_seed = pd.DataFrame(summary_rows)

per_seed.to_csv(
    OUT / "OOD_3Seed_PerSeed_Summary.csv",
    index=False
)


# ============================================================
# MEAN ± SD ACROSS THREE SEEDS
# ============================================================

three_seed = (
    per_seed
    .groupby(
        ["system", "window", "metric"],
        as_index=False
    )
    .agg(
        mean_across_seeds=("mean", "mean"),
        sd_across_seeds=("mean", "std"),
        min_seed_mean=("mean", "min"),
        max_seed_mean=("mean", "max"),
    )
)

three_seed.to_csv(
    OUT / "OOD_3Seed_Mean_SD.csv",
    index=False
)


# ============================================================
# PER-SNR SUMMARY
# ============================================================

snr_rows = []

for system in SYSTEMS:
    for seed in SEEDS:

        df = frames[(system, seed)]

        for snr in SNRS:

            sub = df.loc[
                df["target_snr_db"] == snr
            ]

            if len(sub) != 2620:
                raise RuntimeError(
                    f"{system} seed{seed} "
                    f"SNR {snr}: n={len(sub)}"
                )

            for metric in METRICS:

                snr_rows.append({
                    "system": system,
                    "seed": seed,
                    "target_snr_db": snr,
                    "metric": metric,
                    "n": len(sub),
                    "mean":
                        float(sub[metric].mean()),
                    "sd_cases":
                        float(sub[metric].std(ddof=1)),
                })

per_snr_seed = pd.DataFrame(snr_rows)

per_snr_seed.to_csv(
    OUT / "OOD_3Seed_PerSNR_PerSeed.csv",
    index=False
)

per_snr_mean = (
    per_snr_seed
    .groupby(
        [
            "system",
            "target_snr_db",
            "metric"
        ],
        as_index=False
    )
    .agg(
        mean_across_seeds=("mean", "mean"),
        sd_across_seeds=("mean", "std"),
    )
)

per_snr_mean.to_csv(
    OUT / "OOD_3Seed_PerSNR_Mean_SD.csv",
    index=False
)


# ============================================================
# STATISTICAL HELPERS
# ============================================================

def bootstrap_matrix_ci(
    matrix,
    n_boot=N_BOOT,
    seed=BOOT_SEED,
    batch=250
):
    """
    matrix:
        n_clusters x n_metrics

    Resamples utterance clusters and produces
    bootstrap confidence intervals for all
    metrics simultaneously.
    """

    x = np.asarray(
        matrix,
        dtype=float
    )

    n, p = x.shape

    rng = np.random.default_rng(seed)

    means = np.empty(
        (n_boot, p),
        dtype=float
    )

    pos = 0

    while pos < n_boot:

        b = min(
            batch,
            n_boot - pos
        )

        idx = rng.integers(
            0,
            n,
            size=(b, n)
        )

        means[pos:pos+b] = (
            x[idx]
            .mean(axis=1)
        )

        pos += b

    low = np.quantile(
        means,
        0.025,
        axis=0
    )

    high = np.quantile(
        means,
        0.975,
        axis=0
    )

    return low, high


def holm_adjust(pvalues):

    pvalues = np.asarray(
        pvalues,
        dtype=float
    )

    m = len(pvalues)

    order = np.argsort(
        pvalues
    )

    adjusted = np.empty(
        m,
        dtype=float
    )

    running = 0.0

    for rank, idx in enumerate(order):

        value = (
            (m - rank) *
            pvalues[idx]
        )

        running = max(
            running,
            value
        )

        adjusted[idx] = min(
            running,
            1.0
        )

    return adjusted


def build_paired(higher, lower):

    pieces = []

    for seed in SEEDS:

        hi = frames[(higher, seed)][
            [
                "case_id",
                "utt_id",
                "target_snr_db",
                *METRICS
            ]
        ]

        lo = frames[(lower, seed)][
            [
                "case_id",
                "utt_id",
                "target_snr_db",
                *METRICS
            ]
        ]

        merged = hi.merge(
            lo,
            on=[
                "case_id",
                "utt_id",
                "target_snr_db"
            ],
            suffixes=(
                "_higher",
                "_lower"
            ),
            validate="one_to_one"
        )

        merged["seed"] = seed

        for metric in METRICS:

            merged[
                f"diff_{metric}"
            ] = (
                merged[
                    f"{metric}_higher"
                ]
                -
                merged[
                    f"{metric}_lower"
                ]
            )

        pieces.append(merged)

    return pd.concat(
        pieces,
        ignore_index=True
    )


# ============================================================
# AGGREGATE CLUSTERED PAIRED ANALYSIS
#
# For ALL / <=0 / <=-10:
# 1. Compute paired difference per case.
# 2. Average across selected SNRs and the
#    three seeds within each utterance.
# 3. Treat the resulting 2620 utterances
#    as the independent units.
# ============================================================

print("\n" + "=" * 100)
print("UTTERANCE-CLUSTERED THREE-SEED ANALYSIS")
print("=" * 100)

contrast_rows = []

for higher, lower in CONTRASTS:

    paired = build_paired(
        higher,
        lower
    )

    for window, selector in WINDOWS.items():

        sub = paired.loc[
            selector(paired)
        ].copy()

        cluster = (
            sub
            .groupby("utt_id")[
                [
                    f"diff_{m}"
                    for m in METRICS
                ]
            ]
            .mean()
        )

        if len(cluster) != 2620:
            raise RuntimeError(
                f"{higher}-{lower} {window}: "
                f"{len(cluster)} utterances"
            )

        ci_low, ci_high = (
            bootstrap_matrix_ci(
                cluster.to_numpy()
            )
        )

        raw_ps = []

        temporary = []

        for j, metric in enumerate(METRICS):

            x = cluster[
                f"diff_{metric}"
            ].to_numpy(float)

            try:
                p = float(
                    wilcoxon(
                        x,
                        zero_method="wilcox",
                        alternative="two-sided",
                        method="auto"
                    ).pvalue
                )
            except ValueError:
                p = 1.0

            raw_ps.append(p)

            sd = x.std(ddof=1)

            seed_means = (
                sub
                .groupby("seed")[
                    f"diff_{metric}"
                ]
                .mean()
            )

            temporary.append({
                "contrast":
                    f"{higher}-{lower}",
                "higher": higher,
                "lower": lower,
                "window": window,
                "metric": metric,
                "n_utterance_clusters":
                    len(x),
                "mean_difference":
                    float(x.mean()),
                "median_difference":
                    float(np.median(x)),
                "ci95_low":
                    float(ci_low[j]),
                "ci95_high":
                    float(ci_high[j]),
                "paired_dz":
                    float(x.mean() / sd)
                    if sd > 0
                    else np.nan,
                "pct_utterances_positive":
                    float(
                        100 *
                        np.mean(x > 0)
                    ),
                "wilcoxon_p_raw": p,
                "seed42_difference":
                    float(
                        seed_means.loc[42]
                    ),
                "seed2026_difference":
                    float(
                        seed_means.loc[2026]
                    ),
                "seed3407_difference":
                    float(
                        seed_means.loc[3407]
                    ),
                "positive_seed_count":
                    int(
                        np.sum(
                            seed_means > 0
                        )
                    ),
            })

        adjusted = holm_adjust(
            raw_ps
        )

        for row, p_adj in zip(
            temporary,
            adjusted
        ):
            row[
                "wilcoxon_p_holm"
            ] = float(p_adj)

            contrast_rows.append(row)


contrasts = pd.DataFrame(
    contrast_rows
)

contrasts.to_csv(
    OUT /
    "OOD_3Seed_Clustered_Paired_Statistics.csv",
    index=False
)


# ============================================================
# PER-SNR CLUSTERED CONTRASTS
#
# At each SNR:
# average the paired difference across
# the three seeds for each utterance,
# then test across 2620 utterances.
# ============================================================

print("\n" + "=" * 100)
print("PER-SNR THREE-SEED CLUSTERED ANALYSIS")
print("=" * 100)

snr_contrast_rows = []

for higher, lower in CONTRASTS:

    paired = build_paired(
        higher,
        lower
    )

    for snr in SNRS:

        sub = paired.loc[
            paired["target_snr_db"] == snr
        ].copy()

        cluster = (
            sub
            .groupby("utt_id")[
                [
                    f"diff_{m}"
                    for m in METRICS
                ]
            ]
            .mean()
        )

        if len(cluster) != 2620:
            raise RuntimeError(
                f"{higher}-{lower} SNR {snr}: "
                f"{len(cluster)} utterances"
            )

        ci_low, ci_high = (
            bootstrap_matrix_ci(
                cluster.to_numpy(),
                seed=(
                    BOOT_SEED +
                    int(snr) +
                    100
                )
            )
        )

        raw_ps = []
        temporary = []

        for j, metric in enumerate(METRICS):

            x = cluster[
                f"diff_{metric}"
            ].to_numpy(float)

            try:
                p = float(
                    wilcoxon(
                        x,
                        zero_method="wilcox",
                        alternative="two-sided",
                        method="auto"
                    ).pvalue
                )
            except ValueError:
                p = 1.0

            raw_ps.append(p)

            sd = x.std(ddof=1)

            temporary.append({
                "contrast":
                    f"{higher}-{lower}",
                "target_snr_db":
                    snr,
                "metric":
                    metric,
                "n_utterance_clusters":
                    len(x),
                "mean_difference":
                    float(x.mean()),
                "ci95_low":
                    float(ci_low[j]),
                "ci95_high":
                    float(ci_high[j]),
                "paired_dz":
                    float(x.mean() / sd)
                    if sd > 0
                    else np.nan,
                "pct_utterances_positive":
                    float(
                        100 *
                        np.mean(x > 0)
                    ),
                "wilcoxon_p_raw":
                    p,
            })

        adjusted = holm_adjust(
            raw_ps
        )

        for row, p_adj in zip(
            temporary,
            adjusted
        ):

            row[
                "wilcoxon_p_holm"
            ] = float(p_adj)

            snr_contrast_rows.append(
                row
            )


snr_contrasts = pd.DataFrame(
    snr_contrast_rows
)

snr_contrasts.to_csv(
    OUT /
    "OOD_3Seed_PerSNR_Clustered_Contrasts.csv",
    index=False
)


# ============================================================
# MANUSCRIPT-READY OVERALL TABLE
# ============================================================

overall = three_seed.loc[
    three_seed["window"] == "ALL"
]

manuscript_rows = []

for system in SYSTEMS:

    row = {
        "system": system
    }

    for metric in METRICS:

        r = overall.loc[
            (overall["system"] == system)
            &
            (overall["metric"] == metric)
        ].iloc[0]

        row[metric] = (
            f"{r['mean_across_seeds']:.4f} "
            f"± "
            f"{r['sd_across_seeds']:.4f}"
        )

    manuscript_rows.append(row)

manuscript = pd.DataFrame(
    manuscript_rows
)

manuscript.to_csv(
    OUT /
    "OOD_3Seed_Manuscript_Table.csv",
    index=False
)


# ============================================================
# KEY CONTRAST TABLE
# ============================================================

key = contrasts[
    [
        "contrast",
        "window",
        "metric",
        "mean_difference",
        "ci95_low",
        "ci95_high",
        "paired_dz",
        "pct_utterances_positive",
        "seed42_difference",
        "seed2026_difference",
        "seed3407_difference",
        "positive_seed_count",
        "wilcoxon_p_raw",
        "wilcoxon_p_holm",
    ]
].copy()

key.to_csv(
    OUT /
    "OOD_3Seed_Key_Contrasts.csv",
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 100)
print("THREE-SEED OOD MANUSCRIPT TABLE")
print("=" * 100)

print(
    manuscript.to_string(
        index=False
    )
)


print("\n" + "=" * 100)
print("KEY A2-A0 RESULTS")
print("=" * 100)

print(
    key.loc[
        key["contrast"] == "A2-A0",
        [
            "window",
            "metric",
            "mean_difference",
            "ci95_low",
            "ci95_high",
            "positive_seed_count",
            "wilcoxon_p_holm",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# ZIP
# ============================================================

zip_base = (
    ROOT /
    "outputs" /
    "OOD_3Seed_Final_Analysis"
)

zip_path = Path(
    shutil.make_archive(
        str(zip_base),
        "zip",
        root_dir=OUT
    )
)

print("\n" + "=" * 100)
print("FINAL STATUS")
print("=" * 100)

print("All 12 runs verified.")
print("Three-seed mean ± SD complete.")
print("Per-SNR analysis complete.")
print("Utterance-clustered bootstrap complete.")
print("Wilcoxon tests complete.")
print("Holm correction complete.")

print("\nAnalysis directory:")
print(OUT)

print("\nZIP:")
print(zip_path)

print(
    "\nTHREE-SEED OOD ANALYSIS COMPLETE"
)
