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
python train.py llens_sslice # also llens_sag, llens_ax, llens_cls, in any order
```

- Five folds each, written to `runs/<name>/`. Run the same command again to resume.
- An experiment is a new name plus overrides: `python train.py llens_cls --name dropout30 model.dropout=0.3`.
- `--fold 0` trains one fold, `--only t2` one of the two sagittal models.

## Evaluation

```bash
python evaluate.py localizer                    # out-of-fold points, needed end to end and for export
python evaluate.py llens_cls                     # crops at the annotated points
python evaluate.py llens_cls --points localizer  # end to end
python export_weights.py --out weights_new/     # runs/ -> one weights folder
```

- Results are in `runs/eval/<name>/`: `report.md`, `metrics.json` and the predictions.
- To evaluate exported weights instead of `runs/`, add `--models weights/`.
- To evaluate or export an experiment, swap one model: `--use llens_ax=runs/exp`. Give its evaluation a `--name`.
- To compare two evaluations, paired by study: `python evaluate.py compare runs/eval/llens_cls runs/eval/exp`.
- `python evaluate.py test --weights weights/ --allow-test` reads the held-out test set. Run it once, after every choice
  is frozen; each run is logged in `runs/test_access.log`.
