# Batch the DINOv3 feature cache

`dino_feature_cache_mib` sets a CPU RAM budget per rank. Each missing group in
a microbatch uses one encoder forward. Cache entries own their CPU tensor
storage and retain the encoder dtype and image transform. Validation can
read entries and only training can add them. Run records include cache
hits, misses, bytes, forwards, and processed charts.

The chart loss checks target capacity on the host and branches on the
confirmed target list for box regression. The CPU profile measured about
3 ms for patch centers during a 1.15 s training loop, 0.17 ms for the
one-time precision check, and 0.04 ms for all tensor-to-list calls during
prediction. These measurements support retaining the existing coordinate,
decode, precision, and finite-loss checks.

In the matched CPU smoke benchmark, the cache reduced forwards from 36 to 6,
encoder visits from 72 to 12, and median training time from 1.148 s to
0.272 s. End-to-end training took 1.289 s uncached and 0.359 s cached, including
the initial feature extraction. It stored 4.5 MiB. The maximum absolute loss
delta was 6.7e-16 and the evaluation metrics matched. The machine had no
CUDA or MPS device for the target-GPU benchmark.

All 23 focused adapter and final-training tests passed. They cover mixed
hits and misses, independent storage, feature and gradient parity, budget
limits, and validation cache behavior.
