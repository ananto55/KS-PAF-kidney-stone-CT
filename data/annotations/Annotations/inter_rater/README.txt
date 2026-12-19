INTER-RATER RELIABILITY — complete record
==========================================

Completed : 2026-07-30
Rater 1   : thesis author
Rater 2   : independent non-expert, blinded to rater 1's boxes and to filenames
Protocol  : ../ANNOTATION_PROTOCOL.md


UPLOAD THIS WHOLE FOLDER TO
----------------------------
  My Drive / thesis_work*** / Outputs / Annotations / inter_rater /

  Rater 1's own boxes live one level up, at
  Outputs / Annotations / annotations_boxes.csv
  They are deliberately not duplicated here, so that only one authoritative
  copy exists.


FILES
-----
  inter_rater_key.csv   the mapping, one row per image
                        R001.jpg -> real filename, patient, site, true label,
                        rater 1 boxes, rater 2 call, rater 2 boxes, correct

  rater2_boxes.csv      the 26 boxes drawn by rater 2 on this 30-image subset
  rater2_boxes_voc.zip  same, VOC XML, kept for provenance
  answer_sheet.csv      rater 2's per-image call

  R001.jpg .. R030.jpg  the 30 anonymised images
  INSTRUCTIONS_FOR_SECOND_RATER.txt   what rater 2 was given


SET COMPOSITION
---------------
  20 stone-positive slices, drawn from the images rater 1 had already annotated
  10 non-stone decoys, never shown to rater 1

  The decoys exist so that specificity can be measured. Without them every
  image would contain a stone and a rater could score perfectly by always
  answering "stone".


HEADLINE RESULT
---------------
  Rater 2 vs dataset labels : 30/30 correct
      sensitivity 20/20 = 1.000
      specificity 10/10 = 1.000
      false positives on decoys: 0/10

  Detection agreement on the 20 images both raters saw : 20/20

  Cohen's kappa is NOT reported. The 10 decoys were never shown to rater 1,
  so his negative responses would be assumed rather than observed, and a
  kappa computed over all 30 images would be artificially inflated.

  Localisation, 26 matched box pairs:
      median centre displacement 1.5 px  (0.15 % of image width)
      maximum 4.6 px
      median IoU 0.68

  The low IoU alongside a 1.5 px centre displacement illustrates how severe
  the IoU criterion is for objects of roughly 18 px. Centre displacement is
  the appropriate measure here, since the pointing game evaluates whether an
  activation peak falls inside a box.


LIMITATION TO STATE IN THE THESIS
----------------------------------
  The 20 stone images were sampled from slices rater 1 had already annotated
  with confidence, so the subset is enriched for readily visible stones. This
  establishes that the two raters agree when a stone is visible; it does not
  establish that a stone is visible in every slice labelled Stone.

  The unbiased check is the blinded control set in ../blind_test/, which was
  sampled independently of the annotation pool. It is not yet completed.
