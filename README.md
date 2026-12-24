# LumbarLens

Lumbar spine MRI: disc-level findings from one DICOM study. Research only, not for clinical use.

```bash
pip install -r requirements.txt
python predict.py --study study_folder/ --weights weights/ --out result.json
```

RSNA studies have no series descriptions: add `--series-roles roles.json`, e.g. `{"702807833": "sag_t2"}`.

## Training

Put RSNA LumbarDISC in `data/raw/rsna` and SPIDER in `data/raw/spider`, then:

```bash
python prepare_data.py      # volumes, labels, frozen splits
python train.py lens_sslice # also lens_sag, lens_ax, lens_cls, in any order
```

- Five folds each, written to `runs/<name>/`. Run the same command again to resume.
- An experiment is a new name plus overrides: `python train.py lens_cls --name dropout30 model.dropout=0.3`.
- `--fold 0` trains one fold, `--only t2` one of the two sagittal models.
