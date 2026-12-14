# Lists of the candidate model `mask_order_crit70`

The training and validation lists of the candidate model (seeds 0 and 2: `REPRODUCE.md` at the top of the repository),
over the same folders as split v2.1. They are not a variant of `variants/` (an experiment, checked by
`../../test_check_v2_1.py` as a plain training list): they move 28 images out of `../val.txt` and `../control.txt`
into training, which that check refuses by design. `../../check_crit28.py` is their check.

| file | names | what |
|---|---:|---|
| `train.txt` | 39,137 | `../variants/train_subst_oldsynth_smallsynth.txt` (38,308) + `moved.txt` (28) + the 801 images `trainhandsubstdoc_*` of `<extra>/train_handsubst` that the review by eye kept |
| `val.txt` | 2,759 | `../val.txt` (2,767) without the names of `moved.txt` that were in it (8): the choice of the best epoch, of early stopping |
| `moved.txt` | 28 | real photos moved into training: 8 from `../val.txt`, 20 from `../control.txt` |

Use: `TRAIN_LIST=splits/v2_1/crit28/train.txt VAL_LIST=splits/v2_1/crit28/val.txt bash train_recipe.sh ...`
(`<extra>` is `DocCornerDataset_v2_1_extra`, as for the other lists).

## The 28 images (`moved.txt`)

The base list has almost no small real cards of the three sources `card_corner`, `card_4_class` and
`idcard_final_polygon`: 17 real documents under 10% of the frame, all `idcard_final_polygon` (none of `card_corner` and
`card_4_class`), against 61 in the training set of the production model `v2_recipe_224_r2`; the other small cards of
these sources are in v2.1's `val` and `control`. A model trained on the base list missed them on `test_clean` (IoU of
the 336 small documents of the three sources, at the presence threshold from `val`: 0.42 and 0.37 for seeds 0 and 2,
0.58 for r2).

`moved.txt` is the small real documents (under 10% of the frame; the largest is 8.2%) of those three sources that were in
`val` and `control`: 20 and 20 images, minus 2 that were not in the training set of r2 and minus 8 groups (10 images) in
the halo of the test, which by eye are the same card in the same scene as test images. 15 `idcard_final_polygon`,
7 `card_corner`, 6 `card_4_class`; 8 from `val`, 20 from `control`; 23 groups, each of them made of images of this list
only (no other member in `val`, `control`, `test_clean` or the base `train.txt`).

## The 801 substituted photos (`<extra>/train_handsubst`)

804 images `trainhandsubstdoc_*` made by `synth/substitute_documents.py make --variants card=10`: a real train photo of a
small card of the same three sources, its card replaced by another physical card of the same format (the generator
refuses a photo with a finger or an object on the card, or a halo over 3 px). 217 scene photos were candidates (196 of
the base `train.txt`, 21 of `moved.txt`), 81 accepted (78 + 3 moved), with 298 document photos (`scene_photo` and
`document_photo` of `provenance.jsonl`). All of those are in `train.txt`; the group of none has a member in `test_clean`,
`control` or `val.txt` (those of the moved ones, that are in the list, apart).

The review by eye kept 801, by area 10 under 5%, 90 at 5-10%, 701 at 10-20%. Discarded, in no list: `trainhandsubstdoc_000317.jpg`,
`trainhandsubstdoc_000490.jpg`, `trainhandsubstdoc_000777.jpg` (a faded, blurred ghost of a document).

## Cost

`val` and `control` are no longer independent checks for the 8 + 20 moved images and their groups: the bench's `val` (the
2,767 of `../val.txt`) and `control` (2,300) hold 8 and 20 images the model trained on, and a result on a source or a
group of them says less. What does not change: `test_clean` (no group of a moved image, nor of a source photo of the
substituted images, has a member in it; `test_seen` is by definition made of relatives of the training list), and the
presence threshold, which is read on the 352 empty scenes of `../val.txt` (no moved image is an empty scene). The one arm of the
experiment holds both additions: the 28 photos and the 801 substitutions cannot be told apart.

## Check

```
python splits/check_crit28.py <dataset_dir> <extra_dir>        # the composition, the groups, every name a row
python splits/test_check_crit28.py <dataset_dir> <extra_dir> --scratch <dir>      # the check refuses damaged copies
```

`check_crit28.py` needs the dataset and `<extra>` as `check_v2_1.py` does (the folders `train`, `val`, `val_synth` and the
subfolders of `<extra>`), TensorFlow (it resolves the names as `train_fast.py` does) and about 12 s.
