import time
import h5py
import numpy as np
from usearch.index import Index

#leemos directo del hdf5, ya tiene base, queries y ground truth
f = h5py.File("sift-128-euclidean.hdf5", "r")
base = f["train"][:].astype(np.float32)
queries = f["test"][:1000].astype(np.float32)
gt = f["neighbors"][:1000]

k = 10

#hiperparametros tipicos de hnsw en usearch
index = Index(ndim=128, metric="l2sq", dtype="f32", connectivity=16, expansion_add=128, expansion_search=64)

t0 = time.time()
index.add(np.arange(len(base)), base)
print("build:", round(time.time() - t0, 1), "s")

#barrido de expansion_search: recall@10 y tiempo total de las 1000 queries
for ef in [16, 32, 64, 128, 256, 512]:
    index.expansion_search = ef
    t0 = time.time()
    matches = index.search(queries, k)
    t = time.time() - t0
    keys = np.array(matches.keys)
    recall = np.mean([len(set(keys[i]) & set(gt[i][:k])) / k for i in range(len(queries))])
    print("ef", ef, "recall@10", round(recall, 4), "tiempo", round(t, 3), "s")