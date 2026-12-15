name: Feature / New Model Request
description: Request a new built-in scientific model, solver feature, or UI enhancement.
labels: ["enhancement"]
body:
  - type: textarea
    id: problem
    attributes:
      label: Scientific / Engineering Use Case
      description: What problem does this model or feature solve?
    validations:
      required: true
  - type: textarea
    id: formula
    attributes:
      label: Mathematical Formula or API Proposal
      placeholder: "e.g. y = A * (1 - exp(-k * x)) + c"
