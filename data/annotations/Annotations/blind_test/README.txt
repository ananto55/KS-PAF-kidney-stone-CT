BLIND CONTROL TEST — complete record
=====================================

Completed : 2026-07-30
Rater     : thesis author, class membership concealed
Purpose   : measure the annotator's detection sensitivity and specificity


UPLOAD THIS WHOLE FOLDER TO
----------------------------
  My Drive / thesis_work*** / Outputs / Annotations / blind_test /


FILES
-----
  blind_key.csv          BLIND_001.jpg -> real filename, patient, site, true label
  answer_sheet.csv       the rater's per-image call
  blind_test_scored.csv  key and answers merged, with correctness
  README_FIRST.txt       the instructions the rater was given
  BLIND_001.jpg .. BLIND_060.jpg   the 60 images


SET COMPOSITION
---------------
  30 stone-positive and 30 stone-negative slices, one slice per patient,
  matched by acquisition site (FA 9+9, ME 8+8, RA 13+13), and sampled
  independently of the 93-image annotation pool.

  Independence matters: the inter-rater subset was drawn from images the
  first rater had already annotated with confidence, so it is enriched for
  easy positives. This set is not.


RESULT
------
                     NO_STONE   STONE   UNCERTAIN
  Non-Stone (n=30)         29       1           0
  Stone     (n=30)          0      28           2

  Sensitivity   28/30 = 0.933   95% CI 0.787-0.982
  Specificity   29/30 = 0.967   95% CI 0.833-0.994
  Accuracy      57/60 = 0.950
  Cohen kappa   0.900

  Kappa is valid here: both classes are present and the rater judged every
  image. This was not the case for the inter-rater test, where the negative
  decoys were never shown to the first rater.


THE THREE ERRORS
----------------
  Both false negatives were declared UNCERTAIN, not NO_STONE. The rater did
  not miss them; uncertainty was declared. Excluding uncertain calls,
  sensitivity among confident decisions is 28/28 = 1.000. Report both.

  The single false positive is P074_ME_F_NS_I08.jpg. Patient P074 is labelled
  Non-Stone but belongs to duplicate cluster C068 together with P090, P091,
  P092 and P094, all labelled Stone, and P074_ME_F_NS_I25.jpg is
  pixel-identical to P094_ME_F_S_I04.jpg, one of the five label-conflicting
  pairs found in the audit.

  Note carefully: the misclassified slice itself, I08, is not duplicated. The
  reference label cannot be declared wrong. Report the coincidence, not a
  conclusion.


WHAT THIS ESTABLISHES
---------------------
  The concern that the annotator over-called stones is not supported. With
  class membership concealed, 29 of 30 negative slices were correctly
  rejected.

  Annotations remain a weak localisation reference for evaluating explanation
  faithfulness, not clinical ground truth.
