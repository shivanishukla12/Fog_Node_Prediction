# Dataset Summary

Fills **Thesis Sec. 8.1** (dataset results), **Sec. 7.2**, **Appendix Q** (sample dataset) and **Paper Sec. V-A**.

## Generation parameters

| Item | Value |
|---|---|
| Generator | `dataset_generator.py` |
| Random seed | 42 |
| Simulated fog nodes | 600 |
| Samples per node | 60 |
| Burn-in discarded | 10 |
| Sampling interval | 5 s |
| **Total records** | **36,000** |
| Feature columns | 7 |
| Generation time | 0.865 s |

## Class distribution

| Class | Count | Proportion |
|---|---|---|
| Normal | 14,510 | 40.31 % |
| Overloaded | 10,537 | 29.27 % |
| Failure Risk | 10,953 | 30.43 % |
| **Total** | **36,000** | 100.00 % |

## Per-feature summary statistics

| Feature | Min | Mean | Max | Std |
|---|---|---|---|---|
| `cpu_pct` | 0.0 | 64.851 | 100.0 | 25.211 |
| `ram_pct` | 1.92 | 58.323 | 100.0 | 17.228 |
| `temp_c` | 27.49 | 71.417 | 110.0 | 16.997 |
| `latency_ms` | 2.71 | 106.279 | 1000.0 | 170.004 |
| `packet_loss_pct` | 0.006 | 9.056 | 100.0 | 12.033 |
| `active_tasks` | 0.0 | 55.898 | 177.0 | 33.247 |
| `bandwidth_mbps` | 0.66 | 220.867 | 1000.0 | 181.259 |

## Per-class feature means

| Feature | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| `cpu_pct` | 45.39 | 87.34 | 68.99 |
| `ram_pct` | 46.70 | 70.90 | 61.61 |
| `temp_c` | 60.31 | 72.02 | 85.55 |
| `latency_ms` | 22.24 | 118.46 | 205.89 |
| `packet_loss_pct` | 1.63 | 5.95 | 21.89 |
| `active_tasks` | 36.03 | 77.22 | 61.71 |
| `bandwidth_mbps` | 336.33 | 93.78 | 190.16 |

## Labelling procedure (Thesis Sec. 4.5, Appendix B)

- Labels derive from: hidden state only (latent_load, latent_thermal, latent_health, fault_active)
- Overload threshold on latent load: 0.68
- Failure-risk threshold on the latent risk score: 0.62
- Boundary softness: 0.028

Labels are not a deterministic function of the seven observed features, so classes overlap in observation space (thesis Sec. 4.10).

## Appendix Q — first rows of the generated file

```
 node_id  t  cpu_pct  ram_pct  temp_c  latency_ms  packet_loss_pct  active_tasks  bandwidth_mbps  label
       0  0    59.53    46.41   63.66        7.69            0.296            49          320.95 Normal
       0  1    60.86    42.48   66.64        7.23            0.216            52          291.27 Normal
       0  2    40.92    42.76   64.09        5.99            0.280            25          582.63 Normal
       0  3    50.64    37.50   61.97        6.50            0.513            40          376.05 Normal
       0  4    46.31    45.74   65.53       10.51            0.254            31          497.10 Normal
       0  5    50.11    41.41   66.62       17.80            3.056            41          339.45 Normal
       0  6    60.14    41.72   65.33       10.02            4.809            50          289.36 Normal
       0  7    53.55    38.87   67.30       14.09            5.678            43          317.47 Normal
```

The file also carries the auxiliary columns (queue_length, request_rate) used by the legacy-schema adapter, and the
latent columns (`latent_load`, `latent_thermal`, `latent_health`,
`fault_active`) recorded for traceability. None of these is a model
input.

