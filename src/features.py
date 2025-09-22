import numpy as np
def extract_features(w):
    return np.array([w.sum(), w.max(), np.argmax(w)])
