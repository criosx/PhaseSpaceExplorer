# Archived legacy ROADMAP integration

`roadmap.py` was moved from `pse/roadmap/roadmap.py` on 2026-12-18 at the
user's request. It contains the legacy liquid-handler/QCMD integration and
requires `lh_manager` and configured hardware services.

This code is retained for reference and is outside the installed `pse`
packages. It is not maintained against current core lifecycle changes.
Its dedicated acquisition tests are retained here alongside it and are
outside the active `tests/` suite. They can be run explicitly from the project
root with `python -m unittest discover -s archive -p 'test_*.py'`.

The active passive broker integration remains in `pse/roadmap/`.
