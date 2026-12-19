#!/usr/bin/env python3
"""Build ESM_1.tex (Online Resource 1) for the JIIM submission."""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1])  # KS-PAF_v2.3.10/Results
FT = Path(sys.argv[2])
OUT = Path(sys.argv[3])


def t(name):
    return pd.read_csv(R / f"Table_{name}_kspaf_v23.csv")


def esc(s):
    s = str(s)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("ç", r"\c{c}"), (">=", r"$\geq$"), ("<=", r"$\leq$")]:
        s = s.replace(a, b)
    return s


def f(x, d=3):
    if pd.isna(x):
        return "--"
    return f"{float(x):.{d}f}"


def n(x):
    return f"{int(round(float(x))):,}"


def p(x):
    if pd.isna(x):
        return "--"
    x = float(x)
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


L = []
add = L.append

# preamble
add(r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.95]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[margin=2.2cm]{geometry}
\usepackage{graphicx,booktabs,longtable,array,xcolor,makecell}
\usepackage[labelsep=space,labelfont=bf,font=small,justification=raggedright,singlelinecheck=false]{caption}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\figurename}{Fig.}
\newcommand{\tofill}[1]{\textcolor{red}{[TO FILL: #1]}}
\newcommand{\tocheck}[1]{\textcolor{red}{[CHECK: #1]}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\renewcommand{\arraystretch}{1.1}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\begin{document}

{\Large\bfseries Online Resource 1\par}
\vspace{4pt}
{\large Patient-Level Kidney Stone Detection on Axial CT Using a Compact Convolutional Network: Duplicate-Aware Development and External Testing\par}
\vspace{4pt}
Journal of Imaging Informatics in Medicine. Authors and affiliations are given on the title page.

\vspace{6pt}
This file supports the main article. All values are read from the result files of the analysis (version 2.3.10). Unless stated otherwise, ``seed'' refers to the random seed of the five-fold cluster-disjoint cross-validation, and patient-level results use the pre-specified mean fusion rule. Section, table and figure numbers without the prefix S refer to the main article.

\tableofcontents
\clearpage
""")

# S1 CLAIM
claim = [
    ("Title or abstract", [
        (1, "Identification as an AI study; AI technique named", "Title; Abstract"),
        (2, "Structured summary of design, data, partitions, results and conclusions", "Abstract"),
    ]),
    ("Introduction", [
        (3, "Scientific and clinical background; intended role of the AI approach", "Sect. 1, 1.1, 1.2"),
        (4, "Study aims, objectives and hypotheses", "Sect. 1.2, 1.3; primary endpoint fixed in advance (Sect. 2.1)"),
    ]),
    ("Methods: study design", [
        (5, "Prospective or retrospective study", "Sect. 2.1 (retrospective, public data)"),
        (6, "Study goal and intended use of the model", "Sect. 1.3, 2.1, 4.7"),
    ]),
    ("Methods: data", [
        (7, "Data sources, including public datasets", "Sect. 2.2; Table 2"),
        (8, "Inclusion and exclusion criteria", "Sect. 2.2, 2.4 (exclusion of label-conflicting images); Figs. 2a, 4"),
        (9, "Preprocessing steps, software and versions", "Sect. 2.5, 2.9; Fig. S3"),
        (10, "Selection of data subsets", "Sect. 2.2 (axial stone and normal images of the external set), 2.3 (annotation pool), 2.4 (deduplicated cohort); Tables S5, S6"),
        (11, "De-identification and regulatory compliance", "Sect. 2.1; Ethics Approval statement (public, de-identified data)"),
        (12, "Handling of missing data", "Sect. 2.2 (no HU values, acquisition parameters, contrast phase or age in the release; nothing imputed); Sect. 4.8"),
        (13, "Image acquisition protocol", "Not available in the public release (Sect. 2.2); stated as a limitation (Sect. 4.8)"),
    ]),
    ("Methods: reference standard", [
        (14, "Definition of the reference standard", "Sect. 2.3 (patient labels as released by the data providers)"),
        (15, "Rationale for the reference standard; its errors and limits", "Sect. 2.3, 4.8"),
        (16, "Source of annotations; number and qualification of annotators", "Sect. 2.3 (two raters, both non-radiologists; written protocol)"),
        (17, "Annotation of the test set, tools", "Sect. 2.3 (makesense.ai); boxes used only for explanation checks"),
        (18, "Inter- and intrarater variability", "Sect. 2.3; Fig. S4"),
    ]),
    ("Methods: data partitions", [
        (19, "Assignment to training, tuning and test partitions; proportions", "Sect. 2.4; Fig. 2b; Table S2"),
        (20, "Level at which partitions are disjoint", "Sect. 2.4 (duplicate clusters, which contain whole patients)"),
    ]),
    ("Methods: testing data", [
        (21, "Intended test-set size and how it was determined", "Sect. 2.4: every patient is tested once per seed; the size was fixed by the public release and no sample-size calculation was made"),
    ]),
    ("Methods: model", [
        (22, "Model description sufficient for reconstruction", "Sect. 2.6, 2.7; Fig. 3; Table S7"),
        (23, "Software libraries, frameworks and versions", "Sect. 2.9"),
        (24, "Initialisation of model parameters", "Sect. 2.6, 2.8 (KS-PAF-Net from random initialisation; comparators from ImageNet weights); Table S7"),
    ]),
    ("Methods: training", [
        (25, "Training approach, hyperparameters, augmentation, stopping", "Sect. 2.5, 2.9; Tables S7, S8; Fig. S5"),
        (26, "Selection of the final model", "Sect. 2.9 (epoch of best validation AUC); Sect. 2.7 (fusion rule fixed in advance)"),
        (27, "Ensembling", "Sect. 2.12 (mean of the 15 fold models on the external set); none internally"),
    ]),
    ("Methods: evaluation", [
        (28, "Performance metrics and comparison with other models", "Sect. 2.8, 2.10"),
        (29, "Uncertainty and significance testing", "Sect. 2.10"),
        (30, "Robustness or sensitivity analysis", "Sect. 3.3--3.5; Tables S5, S6, S13, S14"),
        (31, "Explainability methods and their validation", "Sect. 2.11, 3.6; Table 6; Figs. 8, 9"),
        (32, "Internal evaluation; consistency with training performance", "Sect. 3.2; Fig. S5; Table S10"),
        (33, "External testing", "Sect. 2.12, 3.7; Table 7; Fig. 10; Tables S16--S18"),
        (34, "Clinical trial registration", "Not applicable (retrospective study of public data)"),
    ]),
    ("Results: data", [
        (35, "Numbers of included and excluded cases; flowchart", "Sect. 3.1; Fig. 2a"),
        (36, "Demographic and clinical characteristics per partition", "Table 2 (site, sex, class); Table S2 (test folds); age not available"),
    ]),
    ("Results: model performance", [
        (37, "Performance on all partitions and subgroups", "Tables 3, 4; Fig. 7 (per hospital); Tables S9, S10, S15"),
        (38, "Accuracy estimates with confidence intervals; class balance", "Table 3 (Clopper--Pearson and bootstrap intervals); classes near balanced (103/97)"),
        (39, "Failure analysis", "Sect. 3.2 (confusion counts and misclassified patients)"),
    ]),
    ("Discussion", [
        (40, "Study limitations", "Sect. 4.8"),
        (41, "Implications for practice", "Sect. 4.7"),
    ]),
    ("Other information", [
        (42, "Access to the full protocol and technical details", "This Online Resource; code repository (Code Availability)"),
        (43, "Access to software, models and data", "Data Availability and Code Availability statements \\tofill{repository URL}"),
        (44, "Funding and role of funders", "Funding statement \\tofill{funding}"),
    ]),
]
add(r"\section{CLAIM 2024 checklist}")
add(r"The checklist follows the 2024 update of the Checklist for Artificial Intelligence in Medical Imaging (Tejani et al., Radiol Artif Intell 2024). Item wording is shortened. \tocheck{copy these entries into the official CLAIM 2024 form before submission and confirm the item numbers}")
add(r"\begin{longtable}{@{}r L{6.2cm} L{8.4cm}@{}}")
add(r"\caption{CLAIM 2024 checklist}\label{tab:claim}\\")
add(r"\toprule No. & Item & Where reported \\ \midrule \endfirsthead")
add(r"\toprule No. & Item & Where reported \\ \midrule \endhead")
add(r"\bottomrule \endfoot")
for sec, items in claim:
    add(rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{sec}}}}} \\")
    for no, item, where in items:
        add(rf"{no} & {item} & {where} \\")
add(r"\end{longtable}")
add(r"\clearpage")

# S2 cohort and partitions
add(r"\section{Cohort, preprocessing and partitions}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS1.pdf}
\caption{Analysis cohort (200 patients, 3,267 slices). (a) Patients per hospital and class. (b) Slices per patient by class. (c) Slices per patient by hospital; boxes show median and interquartile range, points are patients. The median number of slices per patient is 5 at Faruq Medical City, 27 at Mercy Medical City and 15 at Rania Hospital}\label{fig:s-cohort}\end{figure}

\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS2.pdf}
\caption{Example slices from the three hospitals. Top row, stone; bottom row, non-stone; one slice per patient, shown at the released grey scale and cropped to the body outline for display. Images: Abdalla et al.\ (2025), CC BY 4.0}\label{fig:s-samples}\end{figure}

\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS3.pdf}
\caption{Body crop. Top: one released image per hospital on a common square canvas (dashed line: image border) with the automatically found body box (green). Canvas size, margins and table position differ between hospitals. Bottom: the cropped region that is resized to the network input. Removing this step (ablation A1) increased the number of misclassified patients in every seed (Table S10)}\label{fig:s-crop}\end{figure}
\clearpage""")

# Table S2: test-fold composition
oof = pd.read_csv(R / "oof_patients_kspaf.csv")
g = oof.groupby(["seed", "fold"])
add(r"\begin{table}[h]\centering")
add(r"\caption{Composition of the test folds. Folds are formed from whole duplicate clusters, stratified by class; each patient is tested once per seed}\label{tab:folds}")
add(r"\begin{tabular}{@{}rrrrrrrrr@{}}\toprule")
add(r"Seed & Fold & Clusters & Patients & Stone & Non-stone & Slices & \multicolumn{2}{c}{Patients FA / ME / RA} \\ \midrule")
for (s, fo), d in g:
    st = int(d.y.sum())
    fa, me, ra = [(d.Hospital == h).sum() for h in ("FA", "ME", "RA")]
    add(rf"{s} & {fo} & {d.Cluster_ID.nunique()} & {len(d)} & {st} & {len(d) - st} & {n(d.n_slices.sum())} & \multicolumn{{2}}{{c}}{{{fa} / {me} / {ra}}} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize FA, Faruq Medical City; ME, Mercy Medical City; RA, Rania Hospital. Within each training pool, 15\% of the clusters were drawn as the validation set.}")
add(r"\end{table}")

# Table S3: duplicate sweep
t3a = t("3a")
add(r"\begin{table}[h]\centering")
add(r"\caption{Duplicate-candidate sweep over all image pairs of the release. Candidate pairs at each perceptual-hash (pHash) Hamming distance, and how many of them are byte-identical (MD5) or reach each SSIM level. The operating point (Hamming distance $\leq$6, SSIM $\geq$0.95) gives 345 cross-patient pairs: 154 byte-identical and 191 near-duplicates}\label{tab:sweep}")
add(r"\begin{tabular}{@{}rlrrrrr@{}}\toprule")
add(r"Hamming $\leq$ & Pairs & Candidate pairs & MD5-identical & SSIM $\geq$0.90 & SSIM $\geq$0.95 & SSIM $\geq$0.98 \\ \midrule")
for _, r in t3a.iterrows():
    add(rf"{int(r['Hamming <='])} & {r.Scope} & {n(r.Pairs)} & {n(r['MD5-identical'])} & {n(r['SSIM >= 0.90'])} & {n(r['SSIM >= 0.95'])} & {n(r['SSIM >= 0.98'])} \\")
add(r"\bottomrule\end{tabular}\end{table}")

# Table S4: patient pairs
t3b = t("3b")
pts = set(t3b.Patient_A) | set(t3b.Patient_B)
add(r"\begin{table}[h]\centering")
add(rf"\caption{{Patient pairs that share at least one duplicated slice ({len(t3b)} pairs, {len(pts)} patients, {t3b.Cluster.nunique()} clusters), sorted by the share of the smaller patient's slices. Pairs with different labels are label conflicts}}\label{{tab:pairs}}")
add(r"\begin{tabular}{@{}lllcrrlrr@{}}\toprule")
add(r"Patient A & Patient B & Cluster & Site & Slices A & Slices B & Labels (A, B) & Shared & \% of smaller \\ \midrule")
for _, r in t3b.iterrows():
    lab = r.Labels.replace("Non-Stone", "non-stone").replace("Stone", "stone")
    add(rf"{r.Patient_A} & {r.Patient_B} & {r.Cluster} & {r.Site} & {r.Slices_A} & {r.Slices_B} & {lab} & {r.Shared_images} & {r.Pct_of_smaller:.1f} \\")
add(r"\bottomrule\end{tabular}\end{table}")
add(r"\clearpage")

# Table S5 leakage experiment, Table S6 deduplicated cohort
t15 = t("15")
add(r"\section{Leakage experiment and deduplicated cohort}")
add(r"""The controlled leakage experiment (seed 0) fixed a test set of 30 patients: one patient from each multi-patient duplicate cluster plus unrelated patients drawn by class. Two training sets of equal patient count were built. The contaminated set contained the duplicate partners of the test patients; in the clean set they were replaced by the same number of unrelated patients. Validation patients, model and training settings were identical.""")
add(r"\begin{table}[h]\centering")
add(r"\caption{Controlled leakage experiment (seed 0, 30 test patients). Slice log-loss is shown because patient-level metrics saturate on 30 patients; with one seed the difference is indicative only}\label{tab:leak}")
add(r"\small\setlength{\tabcolsep}{4pt}")
add(r"\begin{tabular}{@{}lrrrrrrrl@{}}\toprule")
add(r"Training set & Patients & Images & \makecell{Images also\\in test} & \makecell{Slice\\AUC} & \makecell{Slice\\macro-F1} & \makecell{Slice\\log-loss} & \makecell{Patient\\AUC} & \makecell{Patient macro-F1\\{[95\% CI]}} \\ \midrule")
for _, r in t15.iterrows():
    add(rf"{r.Training_set.replace(' training set', '')} & {r.Train_patients} & {n(r.Train_images)} & {r.Duplicated_in_test} & {f(r.Slice_AUC, 4)} & {f(r.Slice_Macro_F1, 4)} & {f(r.Slice_logloss, 4)} & {f(r.Patient_AUC)} & {f(r.Patient_Macro_F1)} {r.Patient_Macro_F1_CI} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize ``Images also in test'': distinct byte-identical images shared between the training set and the test set.}")
add(r"\end{table}")

t10 = t("10")
add(r"\begin{table}[h]\centering")
add(r"\caption{Deduplicated sensitivity analysis. Same-label patient pairs sharing at least 80\% of the smaller patient's slices were treated as one scan and the smaller patient was removed, leaving 189 patients; out-of-fold predictions of the main analysis, mean rule}\label{tab:dedup}")
add(r"\begin{tabular}{@{}rrrrr@{}}\toprule Seed & Patients & AUC & Macro-F1 & Misclassified \\ \midrule")
for _, r in t10.iterrows():
    add(rf"{int(r.seed)} & {int(r.Patients)} & {f(r.AUC, 4)} & {f(r.Macro_F1, 4)} & {int(r.Errors)} \\")
add(r"\bottomrule\end{tabular}\end{table}")

add(r"""\section{Annotation reliability}
\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS4.pdf}
\caption{Reliability of the stone boxes. (a) Distance between the box centres of the two raters over 26 matched boxes (median 1.5 pixels). (b) Intersection over union against centre distance (median 0.68). For stones of about 18 pixels, IoU falls steeply even when the centres agree within 2 pixels, so centre distance is the more informative measure. (c) Rater~1 on the blinded control set of 30 stone and 30 non-stone slices: sensitivity 28/30 and specificity 29/30, with Wilson 95\% intervals. Both raters are non-radiologists}\label{fig:s-annot}\end{figure}
\clearpage""")

# training
add(r"\section{Training settings and per-fold results}")
add(r"\begin{table}[h]\centering")
add(r"\caption{Training settings. Comparators share the folds, augmentation, loss, optimiser and early-stopping rule of KS-PAF-Net}\label{tab:hyper}")
add(r"\begin{tabular}{@{}L{3.3cm}L{5.7cm}L{6.4cm}@{}}\toprule")
add(r"Setting & KS-PAF-Net & Pretrained comparators \\ \midrule")
rows = [
    ("Initialisation", "Random (PyTorch defaults)", "ImageNet weights from timm"),
    ("Input", r"1 channel, 384$\times$384 px, mean 0.5, SD 0.5", r"3 channels, 384$\times$384 px (Swin-T 224$\times$224 px), timm normalisation"),
    ("Optimiser", r"AdamW, learning rate $10^{-3}$, weight decay $5\times10^{-4}$, cosine schedule", r"AdamW, weight decay $5\times10^{-4}$, cosine schedule; learning rate from a probe (Table S8)"),
    ("Epochs, early stopping", "At most 60; patience 12 on validation slice AUC", "At most 40; patience 10 on validation slice AUC"),
    ("Batch size", "32", "16"),
    ("Loss", "Class-weighted cross-entropy, label smoothing 0.05", "Same"),
    ("Regularisation", "Dropout 0.4 before the classifier; gradient clipping 1.0", "Dropout 0.4 in the timm head; gradient clipping 1.0"),
    ("Precision", "Automatic mixed precision", "Same"),
    ("Augmentation", r"Flip 0.5; rotation $\pm$8$^\circ$, translation 5\%, scale 0.92--1.08; brightness and contrast 0.15; random erasing 0.25 (2--8\% of area)", "Same"),
    ("MIL aggregators", r"Hidden size 128, dropout 0.25, AdamW learning rate $5\times10^{-4}$, weight decay $10^{-3}$, at most 150 epochs, patience 30", "--"),
]
for a, b, c in rows:
    add(rf"{a} & {b} & {c} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize timm models: efficientnet\_b0, resnet50, densenet121, convnext\_tiny, vit\_small\_patch16\_384.augreg\_in21k\_ft\_in1k, swin\_tiny\_patch4\_window7\_224.}")
add(r"\end{table}")

# Table S8: LR probe
names = {"efficientnetb0": "EfficientNet-B0", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "convnextt": "ConvNeXt-T", "vits16": "ViT-S/16", "swint": "Swin-T"}
grid = ["0.001", "0.0003", "0.0001", "3e-05"]
gl = {"0.001": r"$10^{-3}$", "0.0003": r"$3\times10^{-4}$", "0.0001": r"$10^{-4}$", "3e-05": r"$3\times10^{-5}$"}
add(r"\begin{table}[h]\centering")
add(r"\caption{Learning-rate probe for the pretrained comparators: validation slice AUC after 5 epochs on the validation set of fold 0 (seed 0). The rate with the highest AUC was used (bold). ConvNeXt-T and Swin-T diverged in some folds at the selected rate and were rerun at the next lower rate of the grid ($3\times10^{-5}$ and $10^{-4}$); both runs are reported (Table S9)}\label{tab:lr}")
add(r"\begin{tabular}{@{}lrrrr@{}}\toprule Encoder & " + " & ".join(gl[k] for k in grid) + r" \\ \midrule")
for slug, nm in names.items():
    d = json.load(open(R / f"lrprobe_base_{slug}.json"))
    best = d["best_lr"]
    cells = []
    for k in grid:
        v = f"{d['scores'][k][0]:.4f}"
        cells.append(rf"\textbf{{{v}}}" if abs(float(k) - best) < 1e-12 else v)
    add(rf"{nm} & " + " & ".join(cells) + r" \\")
add(r"\bottomrule\end{tabular}\end{table}")
add(r"\clearpage")

# Table S9: all arms seed 0 (Table 17)
t17 = t("17")
add(r"\begin{table}[h]\centering\footnotesize")
add(r"\caption{All arms in seed 0, including the first runs of ConvNeXt-T and Swin-T at the probe-selected learning rate. Differences are arm minus KS-PAF-Net on identical folds; $p$ values are Holm-adjusted within each family (ablations, encoders)}\label{tab:arms}")
add(r"\setlength{\tabcolsep}{3.5pt}")
add(r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule")
add(r"Arm & \makecell{Params\\(M)} & \makecell{Slice\\AUC} & \makecell{Patient\\AUC} & \makecell{Patient\\macro-F1} & Errors & \makecell{$\Delta$ macro-F1\\{[95\% CI]}} & \makecell{McNemar\\$p_\mathrm{Holm}$} & \makecell{DeLong (slice)\\$p_\mathrm{Holm}$} \\ \midrule")
fam_prev = None
for _, r in t17.iterrows():
    if r.Family != fam_prev and fam_prev is not None:
        add(r"\addlinespace")
    fam_prev = r.Family
    dci = "--" if pd.isna(r.dMacro_F1) else f"{r.dMacro_F1:+.3f} {r.dMacro_F1_CI}"
    add(rf"{esc(r.Arm)} & {r.Params / 1e6:.2f} & {f(r.Slice_AUC, 4)} & {f(r.Patient_AUC, 4)} & {f(r.Patient_Macro_F1)} & {r.Errors} & {dci} & {p(r.McNemar_p_Holm)} & {p(r.Slice_DeLong_p_Holm)} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize Errors: misclassified patients out of 200. A first ConvNeXt-T run and a first Swin-T run collapsed in 1 and 3 of 5 folds (Table S10).}")
add(r"\end{table}")

# Table S10: per-fold, per seed
t17b = t("17b")
add(r"{\small\setlength{\tabcolsep}{4pt}")
add(r"\begin{longtable}{@{}lrlll@{}}")
add(r"\caption{Per-fold test results of every arm and seed: test slice AUC of folds 0--4, misclassified test patients per fold and runs that collapsed (validation AUC near chance, training loss stuck near $\ln 2$)}\label{tab:perfold}\\")
add(r"\toprule Arm & Seed & Test slice AUC, folds 0--4 & Errors per fold & Collapsed folds \\ \midrule \endfirsthead")
add(r"\toprule Arm & Seed & Test slice AUC, folds 0--4 & Errors per fold & Collapsed folds \\ \midrule \endhead")
add(r"\bottomrule \endfoot")
order = list(dict.fromkeys(t17b.Arm))
for arm in order:
    for s in sorted(t17b[t17b.Arm == arm].seed.unique()):
        d = t17b[(t17b.Arm == arm) & (t17b.seed == s)].sort_values("fold")
        aucs = " / ".join(f"{v:.3f}" for v in d.Test_slice_AUC)
        errs = "/".join(str(int(v)) for v in d.Test_patient_errors)
        col = ", ".join(str(int(v)) for v in d[d.Collapsed].fold) or "--"
        add(rf"{esc(arm)} & {s} & {aucs} & {errs} ({int(d.Test_patient_errors.sum())}) & {col} \\")
add(r"\end{longtable}}")
add(r"Seeds 1 and 2 were run for KS-PAF-Net, the three ablations with the largest effect in seed 0 and all encoders at their stable learning rates.")

add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS5.pdf}
\caption{Training dynamics. (a) Training and validation loss of KS-PAF-Net for all 15 runs (5 folds $\times$ 3 seeds); each run stops early on validation AUC. (b) Validation slice AUC of each run (best value 0.993--1.000). (c) Validation slice AUC of ablations A6 (no augmentation) and A8 (one block per stage). Three of these runs collapsed (Table S10), so part of the drop of the two arms reflects unstable optimisation rather than capacity alone}\label{fig:s-curves}\end{figure}
\clearpage""")

# calibration
t11 = t("11")
add(r"\section{Calibration, decision curve and patient ROC}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=0.75\textwidth]{FigS6.pdf}
\caption{Calibration and clinical utility, pooled out-of-fold patients (seed 0, $n=200$). (a) Reliability diagram of the mean-rule patient score, 10 equal-width bins; marker area is proportional to the number of patients in the bin. (b) Decision curve: net benefit of KS-PAF-Net against treating all and treating none. Temperature scaling was not identifiable at patient level because the validation scores were perfectly separated in every fold, so raw and scaled scores coincide}\label{fig:s-cal}\end{figure}""")
add(r"\begin{table}[h]\centering")
add(r"\caption{Calibration before and after temperature scaling fitted on validation predictions of each fold. ECE, expected calibration error (10 bins)}\label{tab:cal}")
add(r"\begin{tabular}{@{}rlrrrrrl@{}}\toprule Seed & Level & $n$ & ECE before & ECE after & Brier before & Brier after & \makecell{Folds with temperature\\not identifiable} \\ \midrule")
for _, r in t11.iterrows():
    add(rf"{r.seed} & {r.Level} & {n(r.N)} & {f(r.ECE_before, 4)} & {f(r.ECE_after, 4)} & {f(r.Brier_before, 4)} & {f(r.Brier_after, 4)} & {r.Folds_T_not_identifiable} \\")
add(r"\bottomrule\end{tabular}\end{table}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=0.48\textwidth]{FigS7.pdf}
\caption{Patient-level ROC curves of three fusion rules, pooled out-of-fold over 200 patients; seed 0 solid, seeds 1 and 2 faint. The AUC in the legend is the mean over seeds. Inset: enlarged upper-left region}\label{fig:s-roc}\end{figure}
\clearpage""")

# MIL attention
t14b = t("14b")
add(r"\section{Attention of the MIL aggregators}")
add(r"\begin{table}[h]\centering")
r0 = t14b.iloc[0]
add(rf"\caption{{Do attention weights fall on slices with an annotated stone? Out-of-fold stone patients with at least one boxed slice (seed 0: {r0.Patients} patients, {n(r0.Slices)} slices, {r0.Boxed} boxed). Rank-AUC: probability that a boxed slice receives a higher weight than an unboxed slice of the same patient (chance 0.5). Hit@1: share of patients whose top-weighted slice is boxed (chance {f(r0.Hit1_chance)}). Mass ratio: weight on boxed slices relative to a uniform weight (chance 1). One-sided $p$ values test for weights above chance}}\label{{tab:att}}")
add(r"\small")
add(r"\begin{tabular}{@{}lcrcrcr@{}}\toprule")
add(r"Weights & \makecell{Rank-AUC\\{[95\% CI]}} & $p$ & \makecell{Hit@1\\{[95\% CI]}} & $p$ & \makecell{Mass ratio\\{[95\% CI]}} & $p$ \\ \midrule")
for _, r in t14b.iterrows():
    add(rf"{esc(r.Method)} & \makecell{{{f(r.Rank_AUC)}\\{{{r.Rank_AUC_CI}}}}} & {p(r.Rank_p)} & \makecell{{{f(r.Hit1)}\\{{{r.Hit1_CI}}}}} & {p(r.Hit1_p)} & \makecell{{{f(r.Mass_ratio)}\\{{{r.Mass_ratio_CI}}}}} & {p(r.Mass_p)} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize Unboxed slices may also contain a stone, so agreement with the boxes is a lower bound.}")
add(r"\end{table}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS8.pdf}
\caption{Gated-ABMIL attention over the slices of six out-of-fold stone patients (seed 0). Bars: attention weight (red: slice with an annotated stone box); line: encoder slice probability normalised over the bag; dashed line: uniform weight}\label{fig:s-att}\end{figure}
\clearpage""")

# witness / slice budget
tw = pd.read_csv(FT / "TableS_witness_rate.csv")
tw = tw[~tw.Bag.str.startswith("curated")]
add(r"\section{Pseudo-volume simulation and slice budget}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS9.pdf}
\caption{Why fusion rules look equal on this benchmark, and when they would not. (a) Out-of-fold probabilities of test slices over three seeds: 1.8--3.8\% of non-stone slices score at least 0.5 (per seed). (b) Pseudo-volumes from the same test folds: 3 slices of a stone patient diluted with non-stone slices of other test patients of the same fold up to $B$ slices, and non-stone bags of $B$ non-stone slices; thresholds come from validation bags built the same way. The negative slices come from other patients, so this is a sensitivity analysis and not a clinical estimate}\label{fig:s-witness}\end{figure}""")
rn = {"mean": "Mean", "logit_mean": "Logit-mean", "top3": "Top-3", "max": "Max", "noisy_or": "Noisy-OR"}
add(r"\begin{table}[h]\centering")
add(r"\caption{Pseudo-volume simulation: patient AUC and macro-F1 (mean $\pm$ SD over three seeds) when 3 stone slices are diluted in bags of $B$ slices}\label{tab:witness}")
add(r"\begin{tabular}{@{}rrlrr@{}}\toprule $B$ & Stone slices (\%) & Rule & AUC & Macro-F1 \\ \midrule")
prev = None
for _, r in tw.iterrows():
    if prev is not None and r.B != prev:
        add(r"\addlinespace")
    prev = r.B
    add(rf"{int(r.B)} & {r.witness_pct:.2f} & {rn[r.Rule]} & {f(r.AUC)} $\pm$ {f(r.AUC_SD)} & {f(r.Macro_F1)} $\pm$ {f(r.Macro_F1_SD)} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize Results on the curated bags of the release are given in Table 5.}")
add(r"\end{table}")

tb = pd.read_csv(FT / "TableS_slice_budget.csv")
add(r"\begin{table}[h]\centering")
add(r"\caption{Slice budget: patient-level performance when only $k$ randomly drawn test slices per patient are averaged (200 draws per seed, three seeds). Interval: 2.5--97.5 percentile of draws}\label{tab:budget}")
add(r"\begin{tabular}{@{}lrlrr@{}}\toprule Slices per patient & AUC & Interval & Macro-F1 & Misclassified (mean) \\ \midrule")
for _, r in tb.iterrows():
    add(rf"{r.Slices_per_patient} & {f(r.AUC, 4)} & [{f(r.AUC_p2_5)}, {f(r.AUC_p97_5)}] & {f(r.Macro_F1, 4)} & {f(r.Errors_mean, 1)} \\")
add(r"\bottomrule\end{tabular}\end{table}")
add(r"\clearpage")

# LOHO
t16 = t("16")
add(r"\section{Leave-one-hospital-out}")
add(r"\begin{table}[h]\centering")
add(r"\caption{Leave-one-hospital-out (seed 0). The held-out hospital was used only for testing; the threshold came from validation patients of the other two hospitals}\label{tab:loho}")
add(r"\small\setlength{\tabcolsep}{3.5pt}")
add(r"\begin{tabular}{@{}lrrrllrrr@{}}\toprule")
add(r"Held-out hospital & Patients & Slices & \makecell{Slice\\AUC} & \makecell{Patient AUC\\{[95\% CI]}} & \makecell{Patient macro-F1\\{[95\% CI]}} & Errors & Brier & ECE \\ \midrule")
for _, r in t16.iterrows():
    add(rf"{r.Held_out} & {r.Patients} & {n(r.Images)} & {f(r.Slice_AUC, 4)} & {f(r.Patient_AUC)} {r.AUC_CI} & {f(r.Patient_Macro_F1)} {r.Macro_F1_CI} & {r.Errors} & {f(r.Brier_raw, 4)} & {f(r.ECE_cal, 4)} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize Temperature scaling was not identifiable for any held-out hospital, so raw and scaled scores coincide.}")
add(r"\end{table}")

# external
add(r"\section{External test set}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS10.pdf}
\caption{External test protocol. (a) The 15 fold models (3 seeds $\times$ 5 folds) trained on the development cohort are frozen, and thresholds come from the internal validation folds. (b) The axial stone and normal images of Islam et al.\ (4,130 slices) are grouped into 63 scan-run acquisitions with a difference-hash rule checked against the grouping released by U\c{c}ar; an all-pairs audit then merges acquisitions linked by 107 duplicates into 58 clusters, the resampling unit for confidence intervals}\label{fig:s-ext}\end{figure}""")
t19b = t("19b")
add(r"\begin{table}[h]\centering")
add(r"\caption{Agreement between our acquisition grouping of the external axial subset and the grouping released by U\c{c}ar. ARI, adjusted Rand index; AMI, adjusted mutual information}\label{tab:grouping}")
add(r"\setlength{\tabcolsep}{4pt}")
add(r"\begin{tabular}{@{}L{6.4cm}rrrrrr@{}}\toprule Comparison & Images & Groups & Reference groups & ARI & AMI & Purity \\ \midrule")
for _, r in t19b.iterrows():
    add(rf"{esc(r.Comparison)} & {n(r.Images)} & {r.Groups_ours} & {r.Groups_reference} & {f(r.ARI, 4)} & {f(r.AMI, 4)} & {f(r.Purity, 4)} \\")
add(r"\bottomrule\end{tabular}\end{table}")

t19c = t("19c")
add(r"\begin{table}[h]\centering")
add(r"\caption{All-pairs duplicate audit of the external axial subset (same thresholds as for the development set)}\label{tab:extdup}")
add(r"\begin{tabular}{@{}L{11cm}r@{}}\toprule Quantity & Value \\ \midrule")
for _, r in t19c.iterrows():
    q = str(r.Quantity)
    ind = q.startswith("  ")
    q = esc(q.strip())
    pre = "\\quad " if ind else ""
    add(pre + rf"{q} & {n(r.Value)} \\")
add(r"\bottomrule\end{tabular}\end{table}")

t20b = t("20b")
add(r"\begin{table}[h]\centering")
add(r"\caption{Effect of the resampling unit on the width of the external confidence intervals (slice level, three-seed ensemble)}\label{tab:unit}")
add(r"\begin{tabular}{@{}lrrlrl@{}}\toprule Resampling unit & Units & AUC & 95\% CI & Macro-F1 & 95\% CI \\ \midrule")
for _, r in t20b.iterrows():
    add(rf"{r.Resampling_unit} & {n(r.Units)} & {f(r.AUC)} & {r.AUC_CI} & {f(r.Macro_F1)} & {r.Macro_F1_CI} \\")
add(r"\bottomrule\end{tabular}\end{table}")
add(r"""\begin{figure}[h]\centering\includegraphics[width=\textwidth]{FigS11.pdf}
\caption{External set: examples of the same image content stored in two different scan-run acquisitions ($d$, pHash Hamming distance; SSIM). The all-pairs audit finds these links; the adjacent-file grouping rule cannot. No duplicate pair crossed the stone and normal classes}\label{fig:s-extdup}\end{figure}
\clearpage""")

# reproducibility
t22 = t("22")
add(r"\section{Reproducibility}")
add(r"\begin{table}[h]\centering")
add(r"\caption{Reproducibility of the KS-PAF-Net runs. Seed 0 test predictions were recomputed from the kept checkpoints; seeds 1 and 2 were retrained from scratch with the same seed, folds and code and compared with the cached predictions}\label{tab:repro}")
add(r"\begin{tabular}{@{}rrlrrrrr@{}}\toprule Seed & Fold & Source & Best epoch & Val AUC & Test AUC & \makecell{Max abs.\\difference} & Minutes \\ \midrule")
for _, r in t22.iterrows():
    src = "kept checkpoint" if "kept" in r.Source else "retrained"
    add(rf"{r.seed} & {r.fold} & {src} & {r.Best_epoch} & {f(r.Val_AUC, 4)} & {f(r.Test_AUC_now, 4)} & {r.Max_abs_diff:g} & {r.Minutes:.1f} \\")
add(r"\bottomrule\end{tabular}")
add(r"\par\smallskip{\footnotesize Test AUC is slice level. Minutes: wall-clock time of prediction (kept checkpoints) or of training and prediction (retrained).}")
add(r"\end{table}")

add(r"\end{document}")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", OUT, "| pairs", len(t3b), "patients", len(pts), "clusters", t3b.Cluster.nunique())
