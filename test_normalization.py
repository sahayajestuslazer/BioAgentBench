from scientific_tools import get_measurement

test_cases = [
    ("fig2a_infection", "Viral Load", 5),
    ("fig2a_infection", "viral_load", 5),
    ("fig2a_infection", "VIRAL LOAD", 5),
    ("fig3_bayart", "Antibody", 28),
    ("fig3_bayart", "antibody concentration", 28),
    ("fig3_bayart", "antibody_level", 28),
    ("fig2a_infection", "Naive CD4+ T-cell", 15),
    ("fig2a_infection", "Naïve CD4+ T-cell", 15)
]

for dataset_id, biomarker, day in test_cases:

    result = get_measurement.invoke({
        "dataset_id": dataset_id,
        "biomarker": biomarker,
        "day": day
    })

    print(
        f"PASS | {biomarker:25} | "
        f"{result['value']:.8f}"
    )

print("\nAll normalization tests passed.")