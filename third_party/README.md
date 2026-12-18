# Required third-party code

- `deslib/`: unchanged DESlib 0.3.7 source and installed-package metadata, including `DESlib-0.3.7.dist-info/LICENSE.txt` (BSD 3 clause). Provides base classes/utilities needed by the original FH-DES routine.
- `fhdes/des/des_fh.py` and `fhdes/util/fuzzy_hyperbox.py`: selected FH-DES author files from https://github.com/redavtalab/FH-DES commit `cfe3c9e575544c8dc53473acbd82eaf5f9df72cb`. Existing notices retained. Used to check accelerated construction against the original routine.

The reference runner loads these files when checking accelerated FH-DES construction against the author routines. Preserve the included copyright and license notices when redistributing the source.
