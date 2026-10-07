"""Scaling laws for data-constrained training (COLM 2026).

    laws      the Chinchilla base law and the repetition forms, each defined once
    fit       fitting them to training runs, and the bootstrap
    allocate  compute-optimal model size and epochs under a unique-data limit
    runs      the released run table and the committed fits

Quick start::

    from dcscaling import allocate
    from dcscaling.runs import load_law

    law = load_law("standard", "additive_4p")
    law.predict(N=7e8, U_D=2.5e8, epochs=5)
    allocate.optimal_epochs(law, C=5e18, U_D=2.5e8)   # -> (loss, N, epochs)
"""

from dcscaling.laws import FORM_ORDER, FORMS, Chinchilla, RepetitionLaw

__all__ = ["FORM_ORDER", "FORMS", "Chinchilla", "RepetitionLaw"]
