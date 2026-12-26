"""Evaluate the selected checkpoint's cached embeddings without training."""
import json
import sys
from pathlib import Path
import numpy as np


def evaluate(embeddings, labels, threshold):
    rng = np.random.default_rng(42)
    identities = rng.permutation(np.unique(labels))
    known_ids = identities[:int(0.7 * len(identities))]
    refs, queries, truth = [], [], []
    for person in identities:
        indices = rng.permutation(np.where(labels == person)[0])
        if person in known_ids:
            if len(indices) < 2:
                raise ValueError("Each enrolled person needs two distinct photos.")
            count = min(10, max(1, len(indices) // 2))
            refs.extend(indices[:count])
            indices = indices[count:]
            truth.extend([person] * len(indices))
        else:
            truth.extend([-1] * len(indices))
        queries.extend(indices)
    assert not set(refs).intersection(queries)
    truth = np.array(truth)
    known = truth != -1
    references = embeddings[refs]
    nearest, predictions = [], []
    for query in embeddings[queries]:
        distances = np.sum((references - query)**2, axis=1)
        i = np.argmin(distances)
        person = labels[refs[i]]
        nearest.append(person)
        predictions.append(person if distances[i] <= threshold else -1)
    predictions = np.array(predictions)
    correct_known = np.mean(predictions[known] == truth[known])
    rejected = np.mean(predictions[~known] == -1)
    return {
        "gallery_size": len(known_ids), "queries": len(queries),
        "known_queries": int(known.sum()), "unknown_queries": int((~known).sum()),
        "identification_threshold": threshold,
        "overall_pct": float(100 * np.mean(predictions == truth)),
        "known_correct_pct": float(100 * correct_known),
        "unknown_rejection_pct": float(100 * rejected),
        "balanced_pct": float(50 * (correct_known + rejected)),
        "known_top1_before_threshold_pct": float(100 * np.mean(np.array(nearest)[known] == truth[known]))
    }


if __name__ == "__main__":
    from sklearn.datasets import fetch_lfw_people
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    config = json.loads((folder / "model_config.json").read_text())
    if config.get("identification_method") != "nearest":
        raise ValueError("Expected nearest-neighbour matching.")
    results = np.load(folder / "verification_results.npz")
    if not np.isclose(float(results["threshold"]), config["threshold"]):
        raise ValueError("Verification cache and config differ. Run test_verification.py first.")
    indices = np.load(folder / "dataset_split.npz")["test_indices"]
    data = fetch_lfw_people(data_home=str(folder), min_faces_per_person=0, resize=1.0, color=True)
    labels = data.target[indices]
    vectors = results["test_embeddings"]
    if vectors.shape != (len(labels), 128) or not np.isfinite(vectors).all():
        raise ValueError("Check the saved test embeddings and split.")
    report = evaluate(vectors, labels, float(config["identification_threshold"]))
    output = json.dumps(report, indent=2)
    print(output)
    (folder / "identification_metrics.json").write_text(output)
