
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
import json

from torchvision import transforms
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import accuracy_score, roc_curve, roc_auc_score

from test import model, device, project_path, config

# Load cached LFW dataset
lfw = fetch_lfw_people(
    data_home=project_path,
    min_faces_per_person=0,
    resize=1.0,
    color=True
)

images = lfw.images
labels = lfw.target

# Load saved dataset split
split = np.load(project_path + "/dataset_split.npz")

val_indices = split["val_indices"]
test_indices = split["test_indices"]

transform = transforms.Resize((128, 128))

def generate_embeddings(indices):

    all_embeddings = []

    with torch.no_grad():

        for i in range(0, len(indices), 32):

            batch_indices = indices[i:i + 32]

            batch = torch.tensor(
                images[batch_indices]
            ).float().permute(0, 3, 1, 2)

            batch = transform(batch).to(device)

            embeddings = model(batch)

            all_embeddings.append(
                embeddings.cpu().numpy()
            )

    return np.concatenate(all_embeddings)


val_embeddings = generate_embeddings(val_indices)

print("Validation embeddings:", val_embeddings.shape)

test_embeddings = generate_embeddings(test_indices)

print("Test embeddings:", test_embeddings.shape)

def create_pairs(embeddings, person_labels):

    random.seed(42)

    distances = []
    actual_labels = []
    pairs = []

    for i in range(len(embeddings)):

        # Find another image of the same person
        same = np.where(
            person_labels == person_labels[i]
        )[0]

        same = same[same != i]

        # Find images of different people
        different = np.where(
            person_labels != person_labels[i]
        )[0]

        positive = random.choice(same)
        negative = random.choice(different)

        # Calculate positive distance
        dp = np.sum(
            (embeddings[i] - embeddings[positive]) ** 2
        )

        # Calculate negative distance
        dn = np.sum(
            (embeddings[i] - embeddings[negative]) ** 2
        )

        distances.extend([dp, dn])
        actual_labels.extend([1, 0])
        pairs.extend([(i, positive), (i, negative)])

    return np.array(distances), np.array(actual_labels), np.array(pairs)


val_distances, val_actual, val_pairs = create_pairs(
    val_embeddings, labels[val_indices]
)

test_distances, test_actual, test_pairs = create_pairs(
    test_embeddings, labels[test_indices]
)

# Calculate validation ROC curve
fpr, tpr, thresholds = roc_curve(
    val_actual, -val_distances
)

# Select the best finite threshold
valid = np.isfinite(thresholds)

best_index = np.argmax(
    np.where(valid, tpr - fpr, -np.inf)
)

threshold = float(-thresholds[best_index])

print("Selected threshold:", threshold)

# Update configuration
config["threshold"] = threshold

with open(project_path + "/model_config.json", "w") as file:
    json.dump(config, file, indent=4)

# Predict same or different person
predictions = (test_distances <= threshold).astype(int)

accuracy = accuracy_score(test_actual, predictions)

auc = roc_auc_score(test_actual, -test_distances)

print("\nVerification Results")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Test AUC:", round(auc, 4))
print("Threshold:", round(threshold, 4))

fpr, tpr, _ = roc_curve(
    test_actual, -test_distances
)

plt.figure(figsize=(7, 6))

plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")

plt.plot([0, 1], [0, 1], "--", color="gray")

plt.title("Face Verification ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()

plt.savefig(project_path + "/roc_curve.png", dpi=200)

plt.close()

# Save results for further analysis
np.savez(
    project_path + "/verification_results.npz",
    distances=test_distances,
    actual=test_actual,
    predictions=predictions,
    pairs=test_pairs,
    val_embeddings=val_embeddings,
    test_embeddings=test_embeddings,
    threshold=threshold
)

print("Verification results saved successfully!")
