# TrafficData sources

Checked 6 Dec 2026. Only the Zurich data was downloaded. Nothing raw is in git.

| Source | Licence (as stated by the host) | Size | In git | Role |
|---|---|---|---|---|
| **Zurich, ETH.** Genser, Makridis, Yang, Ambühl, Menendez, Kouvelas (2022): *A traffic signal and loop detector dataset of an urban intersection regulated by a fully actuated signal control system*. ETH Research Collection, doi [10.3929/ethz-b-000556642](https://doi.org/10.3929/ethz-b-000556642) | **In Copyright - Non-Commercial Use Permitted** ([rightsstatements.org InC-NC 1.0](http://rightsstatements.org/page/InC-NC/1.0/)), from the item's `dc.rights.license` field. The deposit licence lets users "download and save it for personal use and non-commercial purposes". It grants no right to redistribute. | 19,445,900 B zip (md5 `20fc99bd…`); 537,648,626 B of CSV | **No.** `trafficdata/fetch.py` downloads it into git-ignored `data/raw/zurich/`. Only derived facts are committed: the stage table, intergreens, detector statistics (`site_zurich.json`) and file hashes (`splits.json`). | Primary site: dev = January 2019, exam = February 2019 |
| Article: Genser et al. 2023, *Data in Brief* 48, 109117, doi [10.1016/j.dib.2023.109117](https://doi.org/10.1016/j.dib.2023.109117), [PMC10139941](https://pmc.ncbi.nlm.nih.gov/articles/PMC10139941/) | CC BY 4.0 | - | Facts only (Tables 1-2, Fig. 3 layout), cited | Signal group and detector descriptions |
| Parser: [github.com/TrafficControlDataset/data-preparation-suite](https://github.com/TrafficControlDataset/data-preparation-suite) | No licence file | - | No | Read only. Its notebook maps detectors to groups as sg2/sg3: d4, sg4/sg5: d5, sg6: d6, sg11: d7, sg12: d2 |
| **Hamburg, LSBG**, archived by TU Dresden OPARA, doi [10.25532/OPARA-466](https://doi.org/10.25532/OPARA-466) | Item: CC BY 4.0. Abstract: collected under Data licence Germany - Attribution 2.0 (dl-de/by-2-0) | One zip, 31.49 GB (164.5 GB of CSV per its archive listing) | No (not downloaded) | Not used. See GATE.md, item 5 |
| **Brockton MA**, US DOT NTL ROSA P, doi [10.21949/q4x5-8w68](https://doi.org/10.21949/q4x5-8w68) | City material CC BY 4.0; third-party material under its own terms | Not stated | No (not downloaded) | Not used. See GATE.md, item 5 |

## What the licence means here

- The Zurich CSVs, and any excerpt of them, stay out of the repository, the site and model `examples/`.
- The planned "Run the lights" instrument cannot replay a raw Zurich morning (the detector pulses) on the public
  site under these terms. Options: ask the authors for permission, or replay a simulated morning drawn from
  January-calibrated demand profiles (aggregates, not the raw pulse train). This is the owner's call; it is
  recorded in `models/signalpilot` `help_wanted` once the model is scaffolded.
- No host blocked automated access. The ETH landing page (`/handle/...`) returns HTTP 500 to scripts. The item's
  documented DSpace 7 REST API (`/server/api/core/items/...`) answered, and that is what `fetch.py` uses.

Credit: please cite Genser et al. (2022 dataset, 2023 article) whenever TrafficSim's Zurich site is used.
