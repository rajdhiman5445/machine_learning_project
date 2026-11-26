# Data

No dataset files are stored in this repository. Both datasets are public and
hosted online. `scripts/download_data.py` downloads them into this folder:

```bash
python scripts/download_data.py
```

| Dataset | Source | What is used | Size | License |
|---------|--------|--------------|------|---------|
| **ESC-50** (Piczak, 2015) | GitHub: [karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50), pinned to commit `33c8ce9e` | All 2,000 clips (5 s, 44.1 kHz, 50 classes, 5 folds) and `meta/esc50.csv` | ~600 MB | CC BY-NC 3.0 |
| **DEMAND** (Thiemann et al., 2013) | Zenodo: [record 1227121](https://zenodo.org/records/1227121) | 16 kHz versions of 8 environments: DKITCHEN, DLIVING, OOFFICE, OMEETING (familiar), STRAFFIC, TCAR, TBUS, NPARK (unseen); 16 channels × 300 s each | ~150 MB per environment (zip), same again extracted | CC BY-SA 3.0 |

Expected layout after downloading:

```
data/
├── ESC-50/
│   ├── audio/            # 2000 .wav files
│   └── meta/esc50.csv
└── DEMAND/
    ├── DKITCHEN_16k.zip  ... (8 zips)
    └── extracted/
        ├── DKITCHEN/ch01.wav ... ch16.wav
        └── ... (8 environment folders)
```

**Colab / Google Drive:** the original notebook stored the data under
`/content/drive/MyDrive/Environmental_Sound_Project/data/`. To reuse that copy, run
the scripts with `--data-dir /content/drive/MyDrive/Environmental_Sound_Project/data`.

### Citations

- K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* Proc. ACM Multimedia, 2015.
- J. Thiemann, N. Ito, E. Vincent. *The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND).* Proc. Meetings on Acoustics, 2013. doi:10.5281/zenodo.1227121
