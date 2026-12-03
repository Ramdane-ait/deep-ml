import numpy as np

def similarity(search, doc):
    # search: what someone typed, doc: a document
    # both count words: [cat, dog, fish]
    # "cat cat fish" -> np.array([2., 0., 1.])
    # Return one number. Higher means more similar.
    return np.sum((doc * search)) / (np.sqrt(np.sum(doc * doc)) * np.sqrt(np.sum(search * search)))
