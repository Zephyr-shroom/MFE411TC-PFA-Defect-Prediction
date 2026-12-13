from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pfa.audit import (  # noqa: E402
    build_audit,
    feature_effect_sizes,
    write_audit_markdown,
)
from pfa.config import (  # noqa: E402
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    PROCESSED_DIR,
    SUMMARY_DIR,
)
from pfa.data import prepare_dataset  # noqa: E402
from pfa.plots import (  # noqa: E402
    cf2b_decile_risk,
    configure_style,
    correlation_heatmap,
    feature_distribution_grid,
    ordered_risk,
    target_correlations,
    target_distribution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the PFA process dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for directory in (FIGURES_DIR, PROCESSED_DIR, SUMMARY_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    bundle = prepare_dataset(args.data)
    configure_style()

    audit = build_audit(bundle)
    effects = feature_effect_sizes(bundle.clean, bundle.features)
    top_correlations = target_correlations(
        bundle.clean, FIGURES_DIR / "04_top_target_correlations.png"
    )

    audit["feature_effects"] = effects.to_dict(orient="records")
    audit["all_target_correlations"] = {
        str(name): float(value) for name, value in top_correlations.items()
    }

    (SUMMARY_DIR / "data_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    effects.to_csv(SUMMARY_DIR / "feature_effect_sizes.csv", index=False)
    write_audit_markdown(audit, SUMMARY_DIR / "data_audit.md")

    processed = bundle.clean.copy()
    processed.insert(len(processed.columns) - 1, "group_id", bundle.group_ids)
    processed.insert(len(processed.columns) - 1, "ordered_block", bundle.ordered_blocks)
    processed.to_csv(PROCESSED_DIR / "analysis_table.csv", index=False)

    target_distribution(bundle.raw, FIGURES_DIR / "01_target_distribution.png")
    cf2b_decile_risk(bundle.raw, FIGURES_DIR / "02_cf2b_usage_deciles.png")
    correlation_heatmap(bundle.clean, FIGURES_DIR / "03_correlation_heatmap.png")
    feature_distribution_grid(
        bundle.clean,
        effects["feature"].head(8).tolist(),
        FIGURES_DIR / "05_feature_distributions.png",
    )
    ordered_risk(bundle.clean, FIGURES_DIR / "06_ordered_defect_rate.png")

    print("Data audit complete.")
    print(f"Raw records: {len(bundle.raw):,}")
    print(f"Modelling records: {len(bundle.clean):,}")
    print(f"Non-redundant features: {len(bundle.features)}")
    print(f"Target prevalence: {bundle.clean['Y'].mean():.2%}")
    print(f"Summary: {SUMMARY_DIR / 'data_audit.md'}")


if __name__ == "__main__":
    main()

