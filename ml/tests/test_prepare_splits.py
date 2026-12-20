import pandas as pd
import pytest

from ml.preprocessing.prepare_splits import LABELS, make_multihot_table, split_by_patient


def test_metadata_becomes_multi_hot_labels():
    metadata = pd.DataFrame({
        "Image Index": ["a.png", "b.png", "c.png"],
        "Finding Labels": ["Atelectasis|Effusion", "No Finding", "Pneumonia"],
        "Patient ID": [1, 2, 3],
    })

    table = make_multihot_table(metadata)

    assert table.loc[0, "Atelectasis"] == 1
    assert table.loc[0, "Effusion"] == 1
    assert table.loc[1, LABELS].sum() == 0
    assert table.loc[2, "Pneumonia"] == 1


def test_unknown_label_is_rejected():
    metadata = pd.DataFrame({
        "Image Index": ["a.png"],
        "Finding Labels": ["MadeUpLabel"],
        "Patient ID": [1],
    })

    with pytest.raises(ValueError, match="Unknown labels"):
        make_multihot_table(metadata)


def test_patient_ids_never_cross_splits():
    rows = []
    for patient_id in range(100):
        rows.append({
            "image": f"{patient_id}_a.png",
            "patient_id": str(patient_id),
            **{label: int(patient_id % 2 == 0) for label in LABELS},
        })
        rows.append({
            "image": f"{patient_id}_b.png",
            "patient_id": str(patient_id),
            **{label: int(patient_id % 2 == 0) for label in LABELS},
        })
    table = pd.DataFrame(rows)

    splits = split_by_patient(table, test_fraction=0.2, validation_fraction=0.1, seed=7)
    patient_sets = {name: set(frame.patient_id) for name, frame in splits.items()}

    assert not (patient_sets["train"] & patient_sets["validation"])
    assert not (patient_sets["train"] & patient_sets["test"])
    assert not (patient_sets["validation"] & patient_sets["test"])
