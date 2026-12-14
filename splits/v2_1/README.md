# Split v2.1 of DocCornerDataset_v2_compact

Lists of file names over the parquet folders of the dataset as they are: the dataset is not rewritten.
`train_fast.py --train_list train.txt --val_list val.txt --extra_data <extra>` trains and validates on exactly
these rows, taken from the union of the folders `train`, `val` (`validation`) and `val_synth` of the dataset
and of the subfolders of `<extra>`, `DocCornerDataset_v2_1_extra`: the synthetic images made for this split
(below), kept apart from the dataset. `train_recipe.sh` uses these lists unless `SPLITS=original` (the folders
`train` and `val`, as the production run `v2_recipe_224_r2` was trained), and passes `EXTRA_DATA` (default:
`DocCornerDataset_v2_1_extra` next to the dataset folder). The test folder is not touched: `test_clean.txt`
and `test_seen.txt` only split it for reporting.

| file | names | what |
|---|---:|---|
| `train.txt` | 27,162 | training: 22,684 real documents, 4,248 real empty scenes and the 230 synthetic images of `<extra>/train_synth` (192 documents, 38 empty scenes) |
| `val.txt` | 2,767 | validation: the choice of the best epoch, of the learning-rate steps, of early stopping (2,757 real images, 10 synthetic of `<extra>/val_synth`: 8 documents, 2 empty scenes) |
| `control.txt` | 2,300 | the control set approved on 2026-12-11: never used for any choice, nor its relatives |
| `control_synth.txt` | 7 | the synthetic images of `<extra>/control_synth` (3 documents, 4 empty scenes), made only from `control.txt`: the synthetic part of the control, in no training list |
| `test_clean.txt` | 4,686 | test images with no relative (group) in `train.txt` |
| `test_seen.txt` | 1,966 | test images with a relative in `train.txt` (already in the old train: not fixable without rewriting the test) |
| `excluded.tsv` | | real images left out of every list, each with its reason (read by `make_v2_1.py`) |
| `summary.json` | | options, MD5 of every list, what was left out and why, fingerprint of the dataset |
| `composition.md` | | the composition tables below, as written by `make_v2_1.py` |
| `label_conflicts.tsv` | | the byte-identical copies whose labels disagree (all left out) |

## Dataset the lists refer to

`DocCornerDataset_v2_compact`, rows `train` 40,968, `val` 8,645, `val_synth` 1,000, `test` 6,652.
Fingerprint (SHA-256 of folder, name, SHA-1 of the image bytes, negative flag and label to 6 decimals of every
row, in name order): `71babc15d0089dcf7666648c7ecf398e23aceaf94e050afb62bd0502d8d69fc8`
(`summary.json`, `dataset_fingerprint_sha256`).

`DocCornerDataset_v2_1_extra` (`<extra>`), rows `train_synth` 230, `val_synth` 10, `control_synth` 7, each folder
with its `provenance.jsonl` (sources of every image: the fields `*_photo`, i.e. `scene_photo` and
`document_photo`) and `names.txt`. Fingerprint, computed in the same way:
`60833aed0f4c02dc8066b9f1ab48df399657db874066f3469bbb15f30621431f` (`extra_fingerprint_sha256`).

`train_fast.py` refuses a name that is not a row of the dataset or of `<extra>`, but does not compare labels or
bytes: on a new copy of the dataset (a GPU machine, a new version) run `check_v2_1.py` first. It fails if a
fingerprint differs. About 10 to 20 s and 1.4 GB.

## Method

`make_v2_1.py` works by whole groups of related images, from `../relations/`:

- **Groups** (`relations/groups.tsv`, made by `relations.py` from the perceptual hashes of `hash_images.py`):
  connected components, across splits and sources, of three relations: the same bytes (SHA-1); a near-duplicate
  frame (pHash of the frame at most 4 bits apart and correlation of the 16x16 thumbnails at least 0.90); the
  same physical document in another photo (pHash of the document rectified by its label at most 4 bits apart
  and thumbnail correlation at least 0.95).
- **Halo** (`relations/halo.tsv.gz`, 215,896 pairs): images of different groups that only look alike (frame
  pHash at most 12 and correlation at least 0.80, or document pHash at most 6 and correlation at least 0.80).
  By eye about a third of these pairs are the same document or session.
- **Control**: the approved list. The other members of its groups and its halo (one hop) are in no list; nor are
  the synthetic images made from them.
- **Copies**: of the images with the same bytes one is listed (the first name in sort order). If the labels of
  the copies differ by more than 1 px at 224 (1/224 of the side, any coordinate) every copy is left out:
  632 SHA-1, 2,324 images (`label_conflicts.tsv`; mostly the forks `doc_scanner`, `document_segmentation_tzzh7`,
  `filtered_document_segmentation`).
- **Validation**: whole groups. A group with a member in the test never goes to validation (the epoch would be
  chosen on relatives of the test). Groups with no member in the old train come first ("free"); groups of the
  old train are taken only if they have at most 10 images (30 for small documents) and no suspect label. Per
  source, at most the share that source has of the available documents (and empty scenes). In passes, seed
  20261211:
  1. small documents: per area band (< 5%, 5-10%) up to half of those available;
  2. documents with a corner within 1% of the border: up to half of those available (580);
  3. the sources of the dataset's `val_synth` images, whole, when no synthetic image of the train was made
     from them. Those images are no longer listed (below), but this pass chose part of the real validation,
     from which the synthetic images of `<extra>/val_synth` were made: it stays, or the two would not match;
  4. the rest, up to 2,500 documents: the pass ran out of groups that fit the quotas at 2,407;
  5. 350 empty scenes.

  In every pass groups with no look-alike among the available images come before the others, then a random
  order weighted by 1 / (1 + look-alikes + synthetic images of the train made from the group).
- **Train**: everything else of `train` and `val`, the old validation included: 5,757 real images of the old
  `val` are now in train, 4,689 of them in groups that already had images in the old train, 1,068 in groups
  of the old `val` alone that were not taken for validation and do not touch the test. Not: control, validation, the halo of the
  control, groups of the old `val` that touch the test and were not taken for validation (117 images: in train
  they would make test images seen), images with the same bytes as a test image (431), and the images of
  `excluded.tsv`: `idcard_g2wbl_005713.jpg`, the only real train label whose corners are not in the order of
  the convention (taken out after the choice of validation, which it does not change).
- **Synthetic images of the dataset** (old generator): in no list, neither those of `train` (8,000; 6,650 of
  them were in the first version of this train) nor those of `val_synth` (1,000). The old generator got the
  corner order wrong in about a fifth of its documents (1,019 of the 5,540 of the first train, 177 of
  `val_synth`: they do not start at the corner with the smallest x + y and go clockwise). They still weigh in
  the choice of validation (cost of a group, pass 3) exactly as before, so the real lists do not change.
- **Synthetic images of `<extra>`**, made with the corrected generator, which pastes the document at its physical
  size on the plane of the reference document of the scene photo, on a free area. For this reason there are few of
  them (230 in train, 10 in validation, 7 in the control) and almost all of them cover 10 to 20% of the frame
  (none below 5%; table below). They are made only from real images of these lists:
  `train_synth` only from `train.txt`, all in `train.txt`; `val_synth` only from `val.txt`, all in `val.txt`;
  `control_synth` only from `control.txt`, all in `control_synth.txt` (it may be short or empty: `make_v2_1.py`
  says so). None of them is in any other list, and every document of `train.txt` and every synthetic document
  of a list has its corners clockwise from argmin(x + y) (`check_v2_1.py`).

Choices and their measured cost:

- **No halo around validation** (`--val_halo`, not used): it would take 4,599 real images (17% of the 26,932
  real images of train) out of train, with the synthetic images made from them. Instead groups without look-alikes are taken
  first; 905 of the 2,757 real validation images still have a look-alike in train (old validation: 4,284 of
  8,645 had one in the old train, and 6,255 had a relative of their own group there).
- **Half of the documents at the border** to validation: validation 24.1% at the border, like the test
  (22.6%); the train goes from 4.4% to 2.5%. With a third: validation 15.6%, train 3.4%.
- **`val_synth` sources only at no cost** of training synthetics: measured on the first version of the synthetic
  train (old generator), taking them without that bound gave +104 `val_synth` images for -404 training
  synthetics.

## Composition

### Final table: old and new

The old lists are those the production recipe used (`--train_split train --val_split validation`: the folder
`val`, not `val_synth`). The control set was part of the old train.

| | train (old) | train v2.1 | val (old) | val v2.1 | control | control_synth |
|---|---:|---:|---:|---:|---:|---:|
| rows | 40,968 | 27,162 | 8,645 | 2,767 | 2,300 | 7 |
| real documents | 29,089 | 22,684 | 7,625 | 2,407 | 2,000 | 0 |
| real empty scenes | 3,879 | 4,248 | 1,020 | 350 | 300 | 0 |
| synthetic documents | 6,777 | 192 | 0 | 8 | 0 | 3 |
| synthetic empty scenes | 1,223 | 38 | 0 | 2 | 0 | 4 |
| real documents < 5% of the frame | 29 | 5 | 2 | 6 | 14 | |
| 5-10% | 340 | 347 | 84 | 44 | 20 | |
| 10-20% | 2,766 | 2,550 | 686 | 150 | 169 | |
| 20-40% | 13,310 | 11,289 | 3,509 | 1,242 | 774 | |
| 40-60% | 8,465 | 5,466 | 2,279 | 513 | 592 | |
| > 60% | 4,179 | 3,027 | 1,065 | 452 | 431 | |
| real documents with a corner within 1% of the border | 1,290 (4.4%) | 567 (2.5%) | 346 (4.5%) | 581 (24.1%) | 243 (12.2%) | |
| synthetic documents < 10% | 4,739 | 6 | 0 | 0 | 0 | 0 |
| cache at 224 px (images) | 6.17 GB | 4.09 GB | 1.30 GB | 0.42 GB | (0.35 GB) | (0.00 GB) |

**Memory of the 224 px cache**: 224 x 224 x 3 bytes = 150,528 bytes per image (corners and presence add
36 bytes). Train + validation, the two arrays a training holds: 7.47 GB today (40,968 + 8,645 images),
4.51 GB with v2.1 (27,162 + 2,767): -2.96 GB, -40%. The train alone: -2.08 GB (-34%).

Where every row of the old `train`, `val` and `val_synth` went (each image counted once, in this order of
the checks; `work/gradino0/split/contabilita.py`):

| from | to | images |
|---|---|---:|
| train, real | train | 21,175 |
| | val | 1,438 |
| | control | 2,300 |
| | out: halo of the control | 1,914 |
| | out: copies with different labels | 2,068 |
| | out: same bytes as a test image | 42 |
| | out: copy (another copy is listed) | 4,030 |
| | out: `excluded.tsv` | 1 |
| train, synthetic | out: made by the old generator | 8,000 |
| val, real | train | 5,757 |
| | val | 1,319 |
| | out: halo of the control | 525 |
| | out: copies with different labels | 188 |
| | out: group touching the test, not taken for val | 50 |
| | out: same bytes as a test image | 389 |
| | out: copy (another copy is listed) | 417 |
| val_synth | out: made by the old generator | 1,000 |
| `<extra>`/train_synth | train | 230 |
| `<extra>`/val_synth | val | 10 |
| `<extra>`/control_synth | control_synth | 7 |

### Validation against the test

The best epoch is chosen on `val.txt`. Its real documents by area band and at the border, against the test:

| | < 5% | 5-10% | 10-20% | 20-40% | 40-60% | > 60% | corner within 1% of the border |
|---|---:|---:|---:|---:|---:|---:|---:|
| val v2.1 (2,407) | 0.2% (6) | 1.8% (44) | 6.2% (150) | 51.6% (1,242) | 21.3% (513) | 18.8% (452) | 24.1% (581) |
| val (old) (7,625) | 0.0% (2) | 1.1% (84) | 9.0% (686) | 46.0% (3,509) | 29.9% (2,279) | 14.0% (1,065) | 4.5% (346) |
| test (5,866) | 3.0% (178) | 5.4% (315) | 16.3% (956) | 37.4% (2,192) | 22.4% (1,316) | 15.5% (909) | 22.6% (1,326) |
| test_clean (3,900) | 4.4% (170) | 7.2% (282) | 18.4% (718) | 33.3% (1,300) | 18.9% (739) | 17.7% (691) | 31.3% (1,220) |

Documents at the border are now as frequent as in the test. Small documents are not: below 10% of the frame
2.1% of the real validation documents (50) against 8.4% of the
test and 11.6% of `test_clean`. The dataset has few of them outside the test (about 417 real ones in train and
val, 300 of them in groups of more than 30 images): the real validation error is an average over mostly medium
and large documents, and the test should be read per area band. The synthetic images of validation (10: 8 documents, all
at 10-20% of the frame, and 2 empty scenes) and of the control (7) are too few to weigh statistically: they are
not a measure of small documents.

### Synthetic documents by area

| list | <5% | 5-10% | 10-20% | 20-40% | 40-60% | >60% |
|---|---:|---:|---:|---:|---:|---:|
| train (old) | 2714 | 2025 | 2013 | 25 | 0 | 0 |
| val_synth (old) | 390 | 256 | 225 | 4 | 0 | 0 |
| train | 0 | 6 | 186 | 0 | 0 | 0 |
| val | 0 | 0 | 8 | 0 | 0 | 0 |
| control_synth | 0 | 0 | 3 | 0 | 0 | 0 |

### Real images per source

Real images (documents and empty scenes) and share of the list:

| source | train (old) | train | val (old) | val | control | test_clean | test_seen |
|---|---:|---:|---:|---:|---:|---:|---:|
| _2kpgu | 637 (1.9%) | 525 (1.9%) | 177 (2.0%) | 60 (2.2%) | 33 (1.4%) | 22 (0.5%) | 41 (2.1%) |
| bienban | 338 (1.0%) | 309 (1.1%) | 74 (0.9%) | 34 (1.2%) | 65 (2.8%) | 40 (0.9%) | 0 (0.0%) |
| bill_segmentation | 560 (1.7%) | 537 (2.0%) | 153 (1.8%) | 60 (2.2%) | 54 (2.3%) | 30 (0.6%) | 40 (2.0%) |
| bill_segmentation_image_project | 571 (1.7%) | 209 (0.8%) | 137 (1.6%) | 18 (0.7%) | 54 (2.3%) | 29 (0.6%) | 42 (2.1%) |
| book_book_cmjt2 | 123 (0.4%) | 119 (0.4%) | 31 (0.4%) | 12 (0.4%) | 9 (0.4%) | 27 (0.6%) | 6 (0.3%) |
| book_book_reader | 245 (0.7%) | 172 (0.6%) | 66 (0.8%) | 18 (0.7%) | 19 (0.8%) | 51 (1.1%) | 18 (0.9%) |
| book_page_segmentation_tecgp | 506 (1.5%) | 406 (1.5%) | 131 (1.5%) | 45 (1.6%) | 58 (2.5%) | 125 (2.7%) | 24 (1.2%) |
| business_cards_n3hbf | 655 (2.0%) | 635 (2.4%) | 167 (1.9%) | 70 (2.5%) | 90 (3.9%) | 63 (1.3%) | 39 (2.0%) |
| card_4_class | 921 (2.8%) | 870 (3.2%) | 243 (2.8%) | 96 (3.5%) | 127 (5.5%) | 205 (4.4%) | 48 (2.4%) |
| card_corner | 919 (2.8%) | 364 (1.4%) | 254 (2.9%) | 35 (1.3%) | 129 (5.6%) | 201 (4.3%) | 55 (2.8%) |
| cs_invoice | 266 (0.8%) | 250 (0.9%) | 94 (1.1%) | 28 (1.0%) | 29 (1.3%) | 92 (2.0%) | 12 (0.6%) |
| dccc_vn_instseg | 776 (2.4%) | 841 (3.1%) | 206 (2.4%) | 92 (3.3%) | 0 (0.0%) | 94 (2.0%) | 25 (1.3%) |
| doc_oszd8 | 2 (0.0%) | 2 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 7 (0.1%) | 1 (0.1%) |
| doc_rida | 3 (0.0%) | 2 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 6 (0.1%) | 1 (0.1%) |
| doc_scanner | 712 (2.2%) | 413 (1.5%) | 173 (2.0%) | 46 (1.7%) | 33 (1.4%) | 36 (0.8%) | 100 (5.1%) |
| document_segmentation_j6olp | 28 (0.1%) | 20 (0.1%) | 9 (0.1%) | 2 (0.1%) | 1 (0.0%) | 0 (0.0%) | 3 (0.2%) |
| document_segmentation_tzzh7 | 2155 (6.5%) | 1658 (6.2%) | 606 (7.0%) | 185 (6.7%) | 130 (5.7%) | 87 (1.9%) | 140 (7.1%) |
| document_segmentation_v2 | 946 (2.9%) | 838 (3.1%) | 255 (2.9%) | 59 (2.1%) | 40 (1.7%) | 16 (0.3%) | 69 (3.5%) |
| document_segmentation_v2_gt86h | 949 (2.9%) | 295 (1.1%) | 252 (2.9%) | 25 (0.9%) | 39 (1.7%) | 23 (0.5%) | 65 (3.3%) |
| documento | 4 (0.0%) | 4 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 10 (0.2%) | 0 (0.0%) |
| documento_nlsft | 3 (0.0%) | 1 (0.0%) | 1 (0.0%) | 0 (0.0%) | 1 (0.0%) | 11 (0.2%) | 1 (0.1%) |
| documents_segmentation | 190 (0.6%) | 157 (0.6%) | 47 (0.5%) | 17 (0.6%) | 51 (2.2%) | 77 (1.6%) | 3 (0.2%) |
| filtered_document_segmentation | 1816 (5.5%) | 897 (3.3%) | 464 (5.4%) | 101 (3.7%) | 201 (8.7%) | 196 (4.2%) | 89 (4.5%) |
| id_card_skew | 51 (0.2%) | 61 (0.2%) | 21 (0.2%) | 7 (0.3%) | 1 (0.0%) | 57 (1.2%) | 8 (0.4%) |
| id_detections | 4129 (12.5%) | 3440 (12.8%) | 1069 (12.4%) | 375 (13.6%) | 269 (11.7%) | 222 (4.7%) | 290 (14.8%) |
| idcard_final_polygon | 91 (0.3%) | 57 (0.2%) | 15 (0.2%) | 14 (0.5%) | 11 (0.5%) | 293 (6.3%) | 16 (0.8%) |
| idcard_g2wbl | 136 (0.4%) | 168 (0.6%) | 48 (0.6%) | 11 (0.4%) | 0 (0.0%) | 253 (5.4%) | 6 (0.3%) |
| idcard_hghx0 | 30 (0.1%) | 33 (0.1%) | 6 (0.1%) | 1 (0.0%) | 0 (0.0%) | 75 (1.6%) | 0 (0.0%) |
| idcard_jj | 156 (0.5%) | 68 (0.3%) | 33 (0.4%) | 8 (0.3%) | 15 (0.7%) | 304 (6.5%) | 4 (0.2%) |
| is_unochapeco_paper | 204 (0.6%) | 41 (0.2%) | 51 (0.6%) | 2 (0.1%) | 3 (0.1%) | 14 (0.3%) | 23 (1.2%) |
| is_unochapeco_paper_s9top | 197 (0.6%) | 21 (0.1%) | 60 (0.7%) | 2 (0.1%) | 3 (0.1%) | 9 (0.2%) | 29 (1.5%) |
| ktp_sim_passport_segmentation | 407 (1.2%) | 417 (1.5%) | 123 (1.4%) | 46 (1.7%) | 0 (0.0%) | 200 (4.3%) | 3 (0.2%) |
| midv2019 | 64 (0.2%) | 65 (0.2%) | 19 (0.2%) | 7 (0.3%) | 7 (0.3%) | 50 (1.1%) | 10 (0.5%) |
| midv500 | 5662 (17.2%) | 5796 (21.5%) | 1464 (16.9%) | 632 (22.9%) | 99 (4.3%) | 65 (1.4%) | 399 (20.3%) |
| more2 | 576 (1.7%) | 521 (1.9%) | 141 (1.6%) | 57 (2.1%) | 102 (4.4%) | 114 (2.4%) | 28 (1.4%) |
| negative_coco | 1132 (3.4%) | 1232 (4.6%) | 284 (3.3%) | 102 (3.7%) | 82 (3.6%) | 197 (4.2%) | 0 (0.0%) |
| negative_coco_train | 2747 (8.3%) | 3016 (11.2%) | 736 (8.5%) | 248 (9.0%) | 218 (9.5%) | 589 (12.6%) | 0 (0.0%) |
| paper_s9top | 355 (1.1%) | 45 (0.2%) | 91 (1.1%) | 3 (0.1%) | 0 (0.0%) | 2 (0.0%) | 25 (1.3%) |
| paper_unochapeco | 363 (1.1%) | 29 (0.1%) | 79 (0.9%) | 1 (0.0%) | 0 (0.0%) | 10 (0.2%) | 25 (1.3%) |
| receipt_detection | 320 (1.0%) | 311 (1.2%) | 89 (1.0%) | 35 (1.3%) | 33 (1.4%) | 72 (1.5%) | 28 (1.4%) |
| receipt_detection_9exb2 | 310 (0.9%) | 111 (0.4%) | 82 (0.9%) | 12 (0.4%) | 32 (1.4%) | 62 (1.3%) | 53 (2.7%) |
| receipt_occam | 66 (0.2%) | 67 (0.2%) | 21 (0.2%) | 7 (0.3%) | 9 (0.4%) | 48 (1.0%) | 6 (0.3%) |
| receipt_segmentation_z4vqo | 78 (0.2%) | 23 (0.1%) | 6 (0.1%) | 2 (0.1%) | 9 (0.4%) | 66 (1.4%) | 9 (0.5%) |
| receipts_coolstuff | 70 (0.2%) | 67 (0.2%) | 16 (0.2%) | 7 (0.3%) | 10 (0.4%) | 68 (1.5%) | 5 (0.3%) |
| receipts_segmentation | 63 (0.2%) | 25 (0.1%) | 18 (0.2%) | 3 (0.1%) | 10 (0.4%) | 61 (1.3%) | 7 (0.4%) |
| receipts_train | 189 (0.6%) | 172 (0.6%) | 41 (0.5%) | 19 (0.7%) | 21 (0.9%) | 16 (0.3%) | 6 (0.3%) |
| sdf_n0tlb | 667 (2.0%) | 473 (1.8%) | 157 (1.8%) | 50 (1.8%) | 90 (3.9%) | 64 (1.4%) | 42 (2.1%) |
| seg_paper | 161 (0.5%) | 138 (0.5%) | 44 (0.5%) | 15 (0.5%) | 45 (2.0%) | 95 (2.0%) | 2 (0.1%) |
| segment_passport | 6 (0.0%) | 7 (0.0%) | 4 (0.0%) | 1 (0.0%) | 2 (0.1%) | 5 (0.1%) | 0 (0.0%) |
| segment_passport_mefxx | 7 (0.0%) | 4 (0.0%) | 3 (0.0%) | 0 (0.0%) | 2 (0.1%) | 6 (0.1%) | 1 (0.1%) |
| segmentation_hnf8e | 55 (0.2%) | 46 (0.2%) | 16 (0.2%) | 5 (0.2%) | 12 (0.5%) | 35 (0.7%) | 3 (0.2%) |
| segrec | 75 (0.2%) | 76 (0.3%) | 23 (0.3%) | 8 (0.3%) | 13 (0.6%) | 155 (3.3%) | 0 (0.0%) |
| smartdoc | 637 (1.9%) | 728 (2.7%) | 179 (2.1%) | 56 (2.0%) | 6 (0.3%) | 11 (0.2%) | 64 (3.3%) |
| test1_2kpgu | 639 (1.9%) | 150 (0.6%) | 166 (1.9%) | 18 (0.7%) | 33 (1.4%) | 20 (0.4%) | 52 (2.6%) |
| **total** | **32968** | **26932** | **8645** | **2757** | **2300** | **4686** | **1966** |

Sources that are forks of others lose most of their rows in train: their images have the same bytes as
images of another source, whose copy is the one listed, or the copies' labels disagree and none is listed.
Of the old train, for example: `card_corner` 512 copies listed as `card_4_class`; `document_segmentation_v2_gt86h`
524 as `document_segmentation_v2`, 105 in conflict; `test1_2kpgu` 338 as `_2kpgu`, 144 in conflict;
`bill_segmentation_image_project` 337 as `bill_segmentation`; `paper_s9top` and `paper_unochapeco` 206 each as
`document_segmentation_v2`, 62 and 57 in conflict (`work/gradino0/split/fonti_fork.out`).

## Known limits

- The thresholds of the groups and of the halo were checked by eye on 32 pairs per band
  (`work/gradino0/controllo/soglie.jpg`, `residui.jpg`), not measured on a labelled sample. Relatives below
  the thresholds stay apart: 905 validation images have a look-alike in train, and some of them are the same
  document or session.
- No halo around validation (see the choices above): the validation error may be slightly optimistic.
- Validation is small in real small documents (above); it has 2,407 real documents, not the 2,500 aimed at.
  Its 10 synthetic images are too few to make up for it.
- `test_seen.txt` (1,966 images) has relatives in train: the old train already had them. Its error is not a
  measure on unseen documents; `test_clean.txt` is.
- Copies with disagreeing labels are all left out: which label is right was not looked at.
- The lists hold only for the dataset and the `<extra>` folder of the fingerprints above (`check_v2_1.py`).

## Regenerate and check

From the repository folder, with the dataset at `$DS` and the synthetic images of the split at `$EXTRA`
(`DocCornerDataset_v2_1_extra`: `train_synth`, `val_synth`, `control_synth`, made by the corrected generator from
`train.txt`, `val.txt` and `control.txt`):

```bash
python splits/hash_images.py "$DS" hashes.npz     # perceptual hashes of the real images, ~8 min, 1.4 GB (not versioned)
python splits/relations.py "$DS" hashes.npz       # splits/relations/groups.tsv and halo.tsv.gz
python splits/make_v2_1.py "$DS" "$EXTRA"         # splits/v2_1/: lists, summary.json, composition.md (control.txt, excluded.tsv are read)
python splits/check_v2_1.py "$DS" "$EXTRA"        # every check; exit 1 and the offending names if one fails
python splits/check_v2_1.py "$DS" "$EXTRA" --twice <scratch_folder>   # also: two runs of make_v2_1.py write the same bytes
python splits/test_check_v2_1.py "$DS" "$EXTRA" --scratch <scratch_folder>   # check_v2_1.py names every defect it must catch (~30 s)
```

`check_v2_1.py` checks, apart from `make_v2_1.py`: every name is a row of the right folders; every list has the
names and MD5 of `summary.json`; no name twice or in two lists; `control.txt` is the approved list (MD5
`7c9622339bea0ad1c423cb662b74a27e`); no group in two of train, validation, control; no bytes twice; no copy with
disagreeing labels; nothing of the control's groups or halo in train or validation; no synthetic image of the
old generator in any list; no image of `excluded.tsv` in any list; every image of `$EXTRA/train_synth` in
`train.txt` alone and with all its sources (`*_photo` fields of `provenance.jsonl`) among the real images of
`train.txt`, the same for `$EXTRA/val_synth` and `val.txt`, and for `$EXTRA/control_synth` in
`control_synth.txt` with its sources in `control.txt`; the corner order of every document of `train.txt` and of
every synthetic document of a list; the fingerprints of the dataset and of `$EXTRA`.

Training:

```bash
CACHE_DIR=<cache> bash train_recipe.sh "$DS" <runs> <name> 224                    # lists of splits/v2_1
EXTRA_DATA="$EXTRA" CACHE_DIR=<cache> bash train_recipe.sh "$DS" <runs> <name> 224   # $EXTRA elsewhere than next to $DS
SPLITS=original CACHE_DIR=<cache> bash train_recipe.sh "$DS" <runs> <name> 224    # folders train/val, as r2
```

## Lists of the candidate model, calibration set

- `crit28/`: the training and validation lists of the candidate model `mask_order_crit70` (the base list of
  `variants/train_subst_oldsynth_smallsynth.txt`, 28 small real cards moved in from `val` and `control`, 801 substituted
  photos of `<extra>/train_handsubst`); `crit28/README.md` says what they are and what they cost, `../check_crit28.py` checks them.
- `calibration/`: the 500 real photos of the clean int8 calibration set (no relative in `val`, `control` or `test_clean`):
  `names.txt`, `manifest.json` (with `rows_sha256`); `../make_calibration.py <dataset_dir> <out_dir>` rebuilds the folder
  that `export_recipe.sh` takes as its dataset.

The steps from a clean machine to the delivered files are in `REPRODUCE.md` at the top of the repository.
