# Advice phases follow the source movement

Implemented 9 December 2026. This changes feedback phase selection, not technique scoring.

DTW can match a source preparation sample to a reference position labelled around contact.
Previously `score_stroke` assigned the finding's phase from that destination reference index.
It now retains the DTW path and the original fractional frame positions represented by the
resampled sequence. A finding's phase is assigned from its source position in the uploaded
stroke. When multiple source samples are averaged into a reference step, their mean original
frame is the representative source position.

The existing normalized phase boundaries (30–50 for the action neighborhood) are mapped onto
the source clip's unwarped timeline. No new seconds threshold is introduced. The contact anchor
remains a motion-based estimate; this change does not establish physical ball/racket collision.

The DTW cost/path, aligned numerical values, reference files, feature selection, softness 1.75,
contact weighting, weakest-two aggregation, quality gates, missing-data treatment, confidence,
finding ranking, direction, magnitude and advice eligibility are unchanged. The phase wording
and the corresponding phase-specific suggestion/drill may change. Charts continue to show the
existing aligned values; their reference timeline is distinct from source-video provenance.

This does not implement the separate proposals for evidence-aware feature scoring, sustained
deviation selection, merging duplicate knee advice, or revised group cards.

Regression checks include real DTW shifts from preparation/follow-through into a contact-labelled
reference region, an unchanged contact case, and preservation of pre-fix score values. The same
cached professional and team clips are also checked to confirm identical scores and corrected
advice phases.
