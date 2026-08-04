# Wiki-50 exploratory benchmark

Audit status: passed.

## Operational result

- Right Reset Pk: 0.3379 (95% bootstrap interval 0.2754–0.3987)
- BGE boundary Pk: 0.3395
- No-cut diagnostic Pk: 0.3043
- Published supervised Wiki-727K model Pk: 0.1824

RR and BGE have nearly identical point estimates under independently calibrated thresholds, and their paired interval includes zero. Both undersegment, and neither is competitive with the published supervised model on ordinary Wikipedia sectioning.

## Score-ranking diagnostic

When supplied the gold section count (not an operational setting), Pk is:

- right_reset: 0.3329
- residual_jump: 0.4083
- local_hidden_distance: 0.3627
- bge_boundary: 0.3851
- lexical_cohesion: 0.3892

This benchmark is scope evidence rather than support for an RR-superiority claim.
