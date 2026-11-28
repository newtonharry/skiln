"""Parity verification of compiled models against their source pipelines.

``parity`` runs the checks, ``fuzz`` generates adversarial rows, ``shrink`` reduces a
failure to one row, its trigger columns and the first diverging pipeline step.
"""
