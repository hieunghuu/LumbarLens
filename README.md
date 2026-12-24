# LumbarLens

Lumbar spine MRI: disc-level findings from one DICOM study. Research only, not for clinical use.

```bash
pip install -r requirements.txt
python predict.py --study study_folder/ --weights weights/ --out result.json
```

RSNA studies have no series descriptions: add `--series-roles roles.json`, e.g. `{"702807833": "sag_t2"}`.
