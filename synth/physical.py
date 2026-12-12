"""Physical size of the labelled document of a photo, from its source and its proportions.

A document of known physical size gives the scale of its photo: (pixel area of the label) / (area in mm^2).
make_synthetic.py pastes a document at the size its own format has at that scale. Only formats that are
unambiguous are named; a photo of any other source gives no scale and its document is not pasted.

  card          ID-1 cards (identity cards, driving licences, bank cards: 85.6 x 54 mm) and business cards
                (85 x 55, 91 x 55, 90 x 50 mm): 4450..5050 mm^2, long/short side 1.55..1.80 (1.65 used).
  passport_page passport data page (ID-3, 125 x 88 mm): 10500..11500 mm^2, 1.42.
  passport_open an open passport, two pages (125 x 176 mm): 21000..23000 mm^2, 1.41.
  a4            A4 or US Letter sheet (210 x 297, 216 x 279 mm): 60000..62500 mm^2, 1.29..1.41 (1.38 used).
  receipt       thermal receipt, 70..80 mm wide, as long as its photo shows: area from the width and the
                proportions of the label, so only from photos that keep their proportions.

Most 640 x 640 (and 320 x 320) sources of the dataset are photos stretched to a square: an A4 sheet there has
proportions 1.09 instead of 1.41. A stretch is an affine map, so the label still rectifies such a document
exactly onto a rectangle of its true proportions, and the AREA of the label still gives the scale; but the
proportions of the label say nothing, and the photo itself (as a scene) is stretched. So:
  - a fixed format rectifies to its own proportions (corrects the stretch), long side = the longer side of the label;
    on a stretched photo the label must not be close to square (1.15), or the long side is not known;
  - a receipt needs proportions: only from photos that keep them;
  - a photo is a scene only if it keeps its proportions (native) - see is_native.
"""
import numpy as np

FORMATS = {   # name: (area_lo mm^2, area_hi mm^2, long/short used to rectify)
    "card": (4450.0, 5050.0, 1.65),
    "passport_page": (10500.0, 11500.0, 1.42),
    "passport_open": (21000.0, 23000.0, 1.41),
    "a4": (60000.0, 62500.0, 1.38),
}
RECEIPT_WIDTH = (70.0, 80.0)
CARD_SOURCES = {"card_4_class", "card_corner", "dccc_vn_instseg", "id_card_skew", "idcard_final_polygon", "idcard_g2wbl",
                "idcard_jj", "idcard_hghx0", "doc_oszd8", "doc_rida", "business_cards_n3hbf", "sdf_n0tlb", "segmentation_hnf8e"}
MIDV_SOURCES = {"midv500", "midv2019", "id_detections"}        # ID cards and passport data pages (by proportions)
A4_SOURCES = {"bienban", "_2kpgu", "test1_2kpgu", "doc_scanner", "document_segmentation_tzzh7", "document_segmentation_v2",
              "document_segmentation_v2_gt86h", "document_segmentation_j6olp", "filtered_document_segmentation",
              "paper_s9top", "paper_unochapeco", "is_unochapeco_paper", "is_unochapeco_paper_s9top"}
PASSPORT_OPEN_SOURCES = {"segment_passport", "segment_passport_mefxx"}
RECEIPT_SOURCES = {"receipt_detection", "receipt_detection_9exb2", "receipts_train", "segrec", "smartdoc",
                   "bill_segmentation", "bill_segmentation_image_project", "cs_invoice", "receipt_occam",
                   "receipt_segmentation_z4vqo", "receipts_coolstuff", "receipts_segmentation"}
NATIVE_SQUARE = {"idcard_final_polygon"}   # square photos that are not stretched: their cards measure 1.53 (true 1.59)
# Not named (no scale, not pasted): books (one page or two, any size), more2 / documents_segmentation /
# ktp_sim_passport_segmentation (cards and sheets mixed in stretched photos), seg_paper (A5 and A4 forms),
# documento*, the COCO photos with no document.


def is_native(source, w, h):
    """The photo keeps its proportions (not stretched to a square by the source dataset)."""
    return w != h or source in NATIVE_SQUARE


def label_aspect(q):
    """long/short side of the label (pixel coordinates, 4x2), mean of the opposite sides."""
    q = np.asarray(q, float).reshape(4, 2)
    a = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
    b = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
    return max(a, b) / max(min(a, b), 1e-6)


def document_format(source, q, w, h):
    """Format of the labelled document of a photo (q: label in pixels, 4x2): dict(name, area=(lo, hi) mm^2,
    aspect = long/short side of the physical document), or None when it is not known."""
    native = is_native(source, w, h)
    asp = label_aspect(q)
    if not native and asp < 1.15:
        return None                                           # stretched and nearly square: which side is long?
    name = None
    if source in CARD_SOURCES:
        name = "card"
    elif source in MIDV_SOURCES:
        name = "card" if asp >= 1.50 else "passport_page"
    elif source in PASSPORT_OPEN_SOURCES:
        name = "passport_open"
    elif source in A4_SOURCES:
        if native and not 1.25 <= asp <= 1.55 or not native and asp > 1.40:
            return None                                       # not proportioned like a sheet: a receipt, a flyer...
        name = "a4"
    elif source in RECEIPT_SOURCES:
        if not native or asp < 1.6:
            return None                                       # stretched photo, or only part of the receipt
        lo, hi = RECEIPT_WIDTH
        return dict(name="receipt", area=(lo * lo * asp, hi * hi * asp), aspect=float(asp))
    if name is None:
        return None
    lo, hi, a = FORMATS[name]
    return dict(name=name, area=(lo, hi), aspect=a)


def reference(source, q, w, h):
    """Format of the labelled document (as document_format) when it can give the scale of its photo, else None:
    only a native photo has one scale along x and y."""
    f = document_format(source, q, w, h)
    if f is None or not is_native(source, w, h):
        return None
    return f
