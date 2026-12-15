name: Bug Report
description: Report a solver bug, numerical issue, or UI error in batchfit.
labels: ["bug"]
body:
  - type: textarea
    id: description
    attributes:
      label: What happened?
      description: Clear description of the bug or unexpected fit behavior.
    validations:
      required: true
  - type: textarea
    id: repro
    attributes:
      label: Minimal Reproducible Example
      placeholder: |
        import numpy as np
        import batchfit
        ...
    validations:
      required: true
  - type: input
    id: env
    attributes:
      label: Environment
      placeholder: "Python 3.12, NumPy 2.x, batchfit 0.3.0, OS"
