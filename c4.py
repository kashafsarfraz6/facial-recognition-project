"""Run in Colab with the original verification results folder as argument."""
from pathlib import Path
import sys
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
data = np.load(folder / 'verification_results.npz')
indices = np.load(folder / 'dataset_split.npz')['test_indices']
lfw = fetch_lfw_people(data_home=str(folder), resize=1.0, color=True, min_faces_per_person=0)
labels = lfw.target[indices]
vectors = data['test_embeddings']
assert len(labels) == len(vectors)
people, counts = np.unique(labels, return_counts=True)
chosen = people[np.argsort(counts)[-8:]]
keep = np.isin(labels, chosen)
xy = PCA(n_components=2).fit_transform(vectors[keep])
for person in chosen:
    points = xy[labels[keep]==person]
    plt.scatter(points[:,0], points[:,1], label=lfw.target_names[person], alpha=.65)
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("Eight most represented test identities")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(folder / "pca_embeddings.png", dpi=170)
plt.close()
truth = data['actual']
pred = data['predictions']
distance = data['distances']
for label, name in [(1,'Same'),(0,'Different')]:
    plt.hist(distance[truth==label], bins=np.linspace(0,4,51), label=name, alpha=.6)
plt.axvline(float(data['threshold']), ls='--', color='black', label='Threshold')
plt.xlabel("Squared Euclidean distance")
plt.ylabel("Pairs")
plt.legend()
plt.tight_layout()
plt.savefig(folder / "distance_histogram.png", dpi=170)
plt.close()
fig, axes = plt.subplots(4,2,figsize=(7,11))
for row,(a,b) in enumerate([(1,1),(0,0),(0,1),(1,0)]):
    choices = np.where((truth==a)&(pred==b))[0]
    for ax in axes[row]:
        ax.axis('off')
    if not len(choices):
        axes[row,0].set_title('No example in this category')
        continue
    i = choices[0]
    for ax,j in zip(axes[row],data['pairs'][i]):
        ax.imshow(lfw.images[indices[j]])
    axes[row,0].set_title('Actual: '+('Same' if a else 'Different'))
    axes[row,1].set_title('Predicted: '+('Same' if b else 'Different'))
fig.tight_layout()
fig.savefig(folder / 'prediction_examples.png', dpi=150)
print("Saved three plots. Verification accuracy:", (truth==pred).mean())
