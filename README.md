# LumbarLens: Lumbar Spine MRI Grading with Deep Learning

LumbarLens is an open-source PyTorch pipeline that reads a lumbar spine MRI study (DICOM) and grades 11 degenerative
findings at each disc level, from L1/L2 to L5/S1, including spinal canal stenosis, foraminal stenosis, disc herniation,
Pfirrmann grade and Modic changes.
It also shows which slice and which point each result was based on.

**Research only. Not for clinical use.**

## How it works

```mermaid
flowchart LR
    A[DICOM study<br/>sagittal T1, sagittal T2, axial T2] --> B[Find the slices and<br/>the points per disc level]
    B --> C[Crop around<br/>each point]
    C --> D[LLens-Cls<br/>11 findings per level]
    D --> E[result.json]
```

| Model | Backbone | What it does |
|---|---|---|
| LLens-SSlice | ConvNeXt-Tiny + BiGRU | picks the sagittal slice for the canal and for each foramen |
| LLens-Sag | ConvNeXt-Tiny | finds the point of each disc level on that slice |
| LLens-Ax | ConvNeXt-Tiny | finds the left and right subarticular points on the axial slice |
| LLens-Cls | ConvNeXt-Small + BiLSTM + attention | grades the findings from all crops of one level |

The axial slice needs no model: the sagittal points are projected onto the axial series using the DICOM geometry.

LLens-Cls turns each crop into one token, and each finding has its own attention over those tokens. A missing series just
means fewer tokens, so the model still runs. If a finding has no crop at all, its `positive` is `null`.

Every model is trained on five folds. The five outputs are averaged, with calibrated probabilities.

| Labels from | Findings |
|---|---|
| RSNA LumbarDISC | spinal canal stenosis, foraminal stenosis (left/right), subarticular stenosis (left/right) |
| SPIDER | Pfirrmann grade, Modic type, upper and lower endplate changes, herniation, bulging, disc narrowing, listhesis |

## Predict

The weights are not in this repository. Put them in `weights/`, then:

```bash
pip install -r requirements.txt
python predict.py --study study_folder/ --weights weights/ --out result.json
```

The study folder holds one subfolder of `.dcm` files per series. The series type is read from the DICOM series
description. If there is none, as in RSNA, give the types yourself in a `roles.json`. Each key is the series folder name if
it is a number, otherwise the DICOM `SeriesNumber`:

```json
{"1001": "sag_t1", "1002": "sag_t2", "1003": "ax_t2"}
```

```bash
python predict.py --study study_folder/ --series-roles roles.json
```

In Python:

```python
from lumbarlens import LumbarLens

result = LumbarLens("weights").predict("study_folder")
result["levels"]["l4_l5"]["findings"]["canal"]
# {"p": [normal/mild, moderate, severe], "p_positive": ..., "positive": ..., "evidence_missing": ...}
```

[examples/demo.ipynb](examples/demo.ipynb) shows the findings as a table and the evidence on the images.

## Results

Held-out test set, from DICOM/MHA images to findings with no manual points: 297 RSNA and 39 SPIDER studies.

| Finding | Positive means | AUROC [95% CI] |
|---|---|---|
| Canal stenosis | moderate or severe | 0.983 [0.976, 0.990] |
| Foraminal stenosis | moderate or severe | 0.922 [0.909, 0.935] |
| Subarticular stenosis | moderate or severe | 0.937 [0.926, 0.947] |
| Pfirrmann | grade 4 or 5 | 0.904 [0.841, 0.954] |
| Modic | any type | 0.846 [0.766, 0.916] |
| Upper endplate | present | 0.859 [0.782, 0.925] |
| Lower endplate | present | 0.872 [0.807, 0.926] |
| Herniation | present | 0.867 [0.754, 0.959] * |
| Bulging | present | 0.888 [0.823, 0.940] |
| Narrowing | present | 0.925 [0.873, 0.963] |
| Listhesis | present | 0.881 [0.767, 0.970] * |

\* Only 9 positive levels, so read these with care. The SPIDER test set is small, so its intervals are wide.

## Train and evaluate

Put RSNA LumbarDISC in `data/raw/rsna` and SPIDER in `data/raw/spider`.

```bash
python prepare_data.py                           # volumes, labels, splits by patient
python train.py llens_sslice                     # then llens_sag, llens_ax, llens_cls, in any order
python evaluate.py localizer                     # out-of-fold points
python evaluate.py llens_cls --points localizer  # out-of-fold findings, end to end
python export_weights.py --out weights_new/      # one folder for predict.py
```

- Runs are saved in `runs/<name>/`. The same command resumes a stopped run.
- To try an idea, give it a name and override the config: `python train.py llens_cls --name dropout30 model.dropout=0.3`.
- Evaluate it with `python evaluate.py llens_cls --use llens_cls=runs/dropout30 --name dropout30`, then compare:
  `python evaluate.py compare runs/eval/llens_cls runs/eval/dropout30`.
- `python evaluate.py test --weights weights/ --allow-test` reads the test set. Run it once, after every choice is final.

## Data and license

The code is under the [MIT license](LICENSE). The datasets have their own terms, and no data is included here.

- **RSNA LumbarDISC**: Richards et al., *Radiology: Artificial Intelligence* 8(2), 2026.
  [doi:10.1148/ryai.250480](https://doi.org/10.1148/ryai.250480)
- **SPIDER** (CC BY 4.0): van der Graaf et al., *Scientific Data* 11, 264, 2024.
  [doi:10.1038/s41597-024-03090-w](https://doi.org/10.1038/s41597-024-03090-w)
