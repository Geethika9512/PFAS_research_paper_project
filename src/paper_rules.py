"""Paper-defined labels and target compound lists.

Column names are deliberately not hard-coded here: map them from the official
supplementary data dictionary after running inspect_dataset.py.
"""

REGRESSION_PFAS = [
    "PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA",
    "PFBS", "PFHxS", "PFOS", "HFPO-DA",  # also called GenX
]


def total_pfas_risk(total_concentration, phase):
    """Return paper-style risk label: 1 high/detected, 0 low/not detected.

    For influent/effluent, >70 ng/L is high risk. For biosolids, any detectable
    level is high risk. `total_concentration` must already be computed according
    to the paper's total-PFAS definition and units.
    """
    phase = phase.strip().lower()
    if phase in {"influent", "inf", "effluent", "eff"}:
        return int(total_concentration > 70)
    if phase in {"biosolids", "bio"}:
        return int(total_concentration > 0)
    raise ValueError("phase must be influent, effluent, or biosolids")


def detection_label(concentration, phase):
    """Paper thresholds: 2 ng/L for influent/effluent, 0 ng/L for biosolids."""
    phase = phase.strip().lower()
    if phase in {"influent", "inf", "effluent", "eff"}:
        return int(concentration >= 2)
    if phase in {"biosolids", "bio"}:
        return int(concentration > 0)
    raise ValueError("phase must be influent, effluent, or biosolids")
