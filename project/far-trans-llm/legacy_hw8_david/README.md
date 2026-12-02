# Archived David HW8 implementation

This package preserves David's ranker, runtime, fast runner, and tests separately
from the active root implementation. It intentionally shares the unchanged root
`data_adapter` module. Package-relative imports keep archived modules and test
fixtures distinct; do not add this directory to `sys.path`.

From `project/far-trans-llm`, invoke archived CLIs as modules:

```sh
python -m legacy_hw8_david.ranker --help
python -m legacy_hw8_david.fast_ranker --help
```

Do not invoke the archived Python files directly. The root encoder explicitly
uses the archived runtime to preserve its previous behavior.

From the repository root, discover both active and archived CPU-only tests:

```sh
python -m unittest discover -s project/far-trans-llm -p 'test_*.py'
```
