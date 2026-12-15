# Federated Intrusion Detection for Connected Energy Devices

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23537402.svg)](https://doi.org/10.5281/zenodo.23537402)

These are benchmarks for distributed (federated) AI that detects network attacks across many sites without pooling raw data. They are the completed first stage of a project on secure AI monitoring for connected solar and grid-edge systems, by Khandoker Samiul Hoque (ORCID 0009-0008-0756-2395) and Md Boktiar Hossain (Department of Information and Communication Engineering, University of Rajshahi).

## Contents
| Folder | Study | Key result |
|---|---|---|
| `02_Federated_IoT_IDS/` | FedAvg on NSL-KDD with 10 simulated IID clients (stratified, so each client has the same attack fraction), against centralized comparators | On the official test set FedAvg reaches accuracy **0.751**, against 0.755 for centralized logistic regression, 0.754 for centralized SGD logistic and 0.762 for a centralized random forest, while raw data stays local |
| `poisoning_study/` | Five-seed model-poisoning study on 5 non-IID clients (Dirichlet split over attack families, alpha 0.35), where one attacker sends reversed updates scaled by 5 | Under attack, accuracy is **0.251** for FedAvg and **0.401** for clipped FedAvg, while **coordinate median holds 0.757**, matching the no-attack baseline of **0.755** |

## Reproduce
The pinned packages need Python 3.12 or newer (numpy 2.5.2 and scipy 1.18.0 require it).

1. Download NSL-KDD. The official source is the University of New Brunswick (https://www.unb.ca/cic/datasets/nsl.html). The code reads a GitHub mirror archive named `NSL-KDD-Dataset-master.zip` that holds `KDDTrain+.txt` and `KDDTest+.txt`. The SHA-256 of the archive used here is in `02_Federated_IoT_IDS/results/analysis_summary.json` (`archive_sha256`), so a download can be checked against it.
2. Place `NSL-KDD-Dataset-master.zip` in `data/`.
3. Run:
```bash
pip install -r requirements.txt
python 02_Federated_IoT_IDS/code/analysis.py
cd poisoning_study && python run_fedids_extension_experiment.py
```
Run `analysis.py` first. It extracts the archive that the poisoning study reads.

**Reruns on 2026-10-15:** both studies matched the saved results. The baseline tables differed by at most 2e-8. The poisoning summary was identical.

## Limits
- **Historical data.** NSL-KDD is a historical benchmark, not current energy-network traffic.
- **Simulated clients.** The clients are simulated.
- **Privacy.** No formal differential-privacy guarantee or secure aggregation is claimed. Keeping data local is not the same as formal privacy.
- **Scope of the poisoning result.** Coordinate median resisted the one attack tested. This does not establish general robustness.
- **Attacker size.** In the poisoning study the attacker is the largest of the five clients. Across the five seeds it holds 31.8% to 69.7% of the 125,973 training records (`poisoning_study/results/published/fedids_extension_partitions.csv`), and FedAvg weights each update by client size.

## Next stages
- Modern IoT and energy-network datasets.
- Implemented and tested privacy mechanisms.
- Multiple adaptive attacks.

License: MIT (code). NSL-KDD is not redistributed here.

## Archived release
Each version is archived on Zenodo. Version 1.0.1 (2026-11-13), [doi:10.5281/zenodo.24201775](https://doi.org/10.5281/zenodo.24201775), adds co-author Md Boktiar Hossain to the metadata, and its code and results are the same as 1.0.0. Version 1.0.0 is [doi:10.5281/zenodo.23537403](https://doi.org/10.5281/zenodo.23537403), and its record lists one author. To cite the latest version, use the concept DOI [10.5281/zenodo.23537402](https://doi.org/10.5281/zenodo.23537402).
