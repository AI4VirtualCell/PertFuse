# Revision implementation notes

The current PertFuse implementation is in `gears/scgears.py`, `gears/scmodel.py`, and `gears/scutils.py`. The original `models/` directory is retained for historical use.

The November checkpoint direction coefficient is 0.1. The old launcher recorded 0.001 without passing it to model initialization. The direction term uses `sign` and has zero prediction gradient almost everywhere.

The existing OneCycleLR scheduler is stepped once per epoch; this behavior is preserved. The split identifiers 1, 2, and 3 are data split seeds rather than independently varied model RNG seeds.
