import numpy as np

def match(vector, gallery, threshold):
    if not gallery:
        return "Unknown", None
    scores = {}
    for name, samples in gallery.items():
        distances = np.sum((np.asarray(samples) - vector)**2, axis=1)
        scores[name] = float(distances.min())
    name = min(scores, key=scores.get)
    distance = scores[name]
    if distance > threshold:
        name = "Unknown"
    return name, distance
