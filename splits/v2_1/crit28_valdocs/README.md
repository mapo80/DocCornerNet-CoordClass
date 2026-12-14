# Lists `crit28_valdocs`: the lists of `crit28` with the documents of validation also in training

The training list of `../crit28/` plus the documents of its validation list. Over the same folders as split v2.1
(`<extra>` is `DocCornerDataset_v2_1_extra`, as for the other lists). `../../check_crit28_valdocs.py` is their check.

| file | names | what |
|---|---:|---|
| `train.txt` | 41,536 | `../crit28/train.txt` (39,137) + 2,399 documents of `../crit28/val.txt`, in the order of that file |
| `val.txt` | 2,759 | `../crit28/val.txt`, unchanged: 2,407 documents and the 352 empty scenes |

Use: `TRAIN_LIST=splits/v2_1/crit28_valdocs/train.txt VAL_LIST=splits/v2_1/crit28_valdocs/val.txt VAL_IN_TRAIN=1 bash train_recipe.sh ...`.
`VAL_IN_TRAIN=1` (`--val_in_train`) is needed: `train_fast.py` refuses a name that is in both lists, and these lists overlap on purpose.

## Why

The official weights of a run are those of the last epoch (70) with a fixed learning-rate schedule (`LR_DROPS`): validation chooses nothing
during training, neither the epoch nor the learning rate nor the stop. What it still serves, after training, is the presence threshold of every
exported model, calibrated on the 352 empty scenes of `val.txt` (the evaluation bench reads this list for that). Its 2,407 documents are
the groups with no look-alike in the training list (the split puts them in validation first for that reason), so the newest photos of the
dataset: 582 of the 2,399 added have a corner within 1% of the frame border and 41 are under 10% of the frame.

## The 2,399 documents

Every document (a row that is not an empty scene) of `val.txt` whose group of related images (`../../relations/groups.tsv`) has no member in
`../test_clean.txt`, in `../control.txt` or among the empty scenes of `val.txt`; the groups of a synthetic image are those of the photos it was made
from (`provenance.jsonl` of `<extra>/val_synth`, fields `*_photo`).

| | documents |
|---|---:|
| documents of `val.txt` | 2,407 (2,399 real photos, 8 synthetic) |
| whose group has a member in `test_clean` | 0 |
| whose group has a member in `control` | 0 |
| left out: their group is the source of one of the 2 synthetic empty scenes of `val.txt` (`idcard_final_polygon_000934`, `midv500_004566`, `_004572` to `_004576`, `_004581`) | 8 |
| **added to training** | **2,399** (2,391 real photos, 8 synthetic) |

As the split was built no group of validation touches the test or the control (0 and 0, checked), so the rule leaves out only the 8 above. The 2,399
added: 582 with a corner within 1% of the frame border (581 real, 1 synthetic), 41 under 10% of the frame (all real).

## Cost

- **The documents of validation are no longer independent of training.** `val.txt` is unchanged, so its documents are also in `train.txt`: every
  number the training prints on validation (loss, IoU, corner error, per epoch) is no longer a check of the model, only that it runs. Nothing in the
  recipe reads them to decide (LR schedule `drops`, `--patience 70` with 70 epochs, official weights: the last epoch), but a run that used the plateau
  schedule or early stopping with these lists would be tuning on its own training set. Any bench that reads `val` for documents
  (not for the empty scenes) says nothing about generalization for these lists.
- **The threshold is still honest.** The 352 empty scenes of `val.txt` are in no training list, nor is any member of their groups (checked), nor, by the
  rule above, any document of the groups they were made from: the presence threshold calibrated on them is a threshold on scenes the model has not seen.
- **`test_clean` and `control` are as independent as before**: no group of an added document has a member in either.
- What the experiment gives up: the first-order check on the 2,407 documents. The honest measures are `test_clean` and `control`.

## Check

```
python splits/check_crit28_valdocs.py <dataset_dir> <extra_dir>              # the composition, the groups, every name a row
python splits/check_crit28_valdocs.py <dataset_dir> <extra_dir> --write      # writes train.txt and val.txt from their definition, then checks them
python splits/test_check_crit28_valdocs.py <dataset_dir> <extra_dir> --scratch <dir>      # the check refuses damaged copies
```

`check_crit28_valdocs.py` needs the dataset and `<extra>` as `check_crit28.py` does, TensorFlow (it resolves the names as `train_fast.py` does, with
`--val_in_train`) and about 20 s.
