"""ALAD outcome and IBD inflammation-status associations tested against every
component, shared by the explorer app and the paper's figures
(`cccrise.figures.figure3._common`, `cccrise.figures.figure4._common`)."""

from typing import Any

#: Outcome associations tested against every CP component: `name` labels the
#: row, `group_column` is the condition-level `obs` column, and the optional
#: `levels` / `mapping` / `control_label` / `other_label` regroup it (see
#: `anova.prepare_group_labels`).
ALAD_ASSOCIATIONS: list[dict[str, Any]] = [
    {
        "name": "Control vs. ALAD (All)",
        "group_column": "ALADstatus",
        "control_label": "control",
        "other_label": "alad",
    },
    {
        "name": "ALAD Status (3-Way)",
        "group_column": "ALADstatus",
    },
    {
        "name": "6-Month Outcome (4-Way)",
        "group_column": "6monthcondition",
    },
    # CLAD among survivors; death against every survivor
    {
        "name": "6-Month CLAD vs. Stable/Recovered",
        "group_column": "6monthcondition",
        "mapping": {
            "CLAD": "CLAD",
            "No CLAD/Stable": "Stable/Recovered",
            "No CLAD/Recovered": "Stable/Recovered",
        },
        "control_label": "Stable/Recovered",
    },
    {
        "name": "6-Month Died vs. Alive",
        "group_column": "6monthcondition",
        "mapping": {
            "Died": "Died",
            "CLAD": "Alive",
            "No CLAD/Stable": "Alive",
            "No CLAD/Recovered": "Alive",
        },
        "control_label": "Alive",
    },
    # The one No CLAD/Declined sample fits none of the four groups and is left out
    {
        "name": "1-Year Outcome (4-Way)",
        "group_column": "1yearcondition",
        "mapping": {
            "No CLAD/Stable": "No CLAD/Stable",
            "No CLAD/Recovered": "No CLAD/Recovered",
            "Recovered": "No CLAD/Recovered",
            "CLAD/Declined": "CLAD",
            "CLAD/Stable": "CLAD",
            "Died": "Died",
        },
    },
    {
        "name": "1-Year CLAD vs. No CLAD",
        "group_column": "1yearcondition",
        "mapping": {
            "CLAD/Declined": "CLAD",
            "CLAD/Stable": "CLAD",
            "No CLAD/Stable": "No CLAD",
            "No CLAD/Recovered": "No CLAD",
            "No CLAD/Declined": "No CLAD",
            "Recovered": "No CLAD",
        },
        "control_label": "No CLAD",
    },
    {
        "name": "1-Year Died vs. Alive",
        "group_column": "1yearcondition",
        "mapping": {
            "Died": "Died",
            "CLAD/Declined": "Alive",
            "CLAD/Stable": "Alive",
            "No CLAD/Stable": "Alive",
            "No CLAD/Recovered": "Alive",
            "No CLAD/Declined": "Alive",
            "Recovered": "Alive",
        },
        "control_label": "Alive",
    },
    {
        "name": "Acute Rejection (Yes vs. No)",
        "group_column": "rejection.y",
        "levels": ["no", "yes"],
        "control_label": "no",
    },
]

#: IBD inflammation-status associations, as `ALAD_ASSOCIATIONS`
IBD_ASSOCIATIONS: list[dict[str, Any]] = [
    {"name": "Inflammation status (3-way)", "group_column": "inflammation_status"},
    {
        "name": "Healthy vs. CD",
        "group_column": "inflammation_status",
        "control_label": "Healthy",
        "other_label": "CD",
    },
    {
        "name": "CD uninflamed vs. inflamed",
        "group_column": "inflammation_status",
        "levels": ["CD_uninflamed", "CD_inflamed"],
        "control_label": "CD_uninflamed",
    },
]
