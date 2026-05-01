"""
phase1_6
========
Re-tuned asymmetric 1x0.5 ratio call spread on real NBBO. Same engine
infrastructure as phase1_5 but with:

    1. Debit-relative profit target  (mark >= debit * (1 + target_pct))
       sweep of target_pct in {0.50, 0.75, 1.00, 1.25, 1.50}.

    2. Optional directional filter on entry, on top of v1.6 filters:
         - VIX 5-day momentum >= 0  (block if VIX is currently falling)
         - UX2/UX1 not rolling up   (today's ratio <= 5-day MA of ratio)

Diagnostic / validation only — does not modify production code.
"""
