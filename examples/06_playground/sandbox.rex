-- sandbox.rex: Editable scratchpad for quick experiments.
-- Copy this file or edit it directly, then run:
--   rex run examples/06_playground/sandbox.rex
--   rex vm examples/06_playground/sandbox.rex

import "../02_modules/math_ops.rex"
import "../02_modules/stats.rex"

let xs: array<f64> = [-1.5, 0.0, 0.75, 2.25]
var activated: array<f64> = []
for x in xs {
    push(activated, x |> relu |> clamp(0.0, 1.5))
}

print("input    :", xs)
print("activated:", activated)
print("mean     :", arr_mean(activated))
