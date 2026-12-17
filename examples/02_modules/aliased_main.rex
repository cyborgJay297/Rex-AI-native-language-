-- aliased_main.rex: Namespaced imports (`import "..." as alias`).
-- Keeps module functions isolated behind a namespace prefix.
-- Note: aliased imports run on `rex run` (interpreter); use direct `import "..."` for `rex vm`.

import "math_ops.rex" as math
import "stats.rex" as st

let scores: array<f64> = [0.2, 0.85, 1.4, -0.3]
var bounded: array<f64> = []
for v in scores {
    push(bounded, math.clamp(v, 0.0, 1.0))
}

print("bounded:", bounded)
print("sum:", st.arr_sum(bounded), "mean:", st.arr_mean(bounded))
print("best index:", unwrap_or(st.arr_argmax(bounded), -1))
print("10 / 4 =", unwrap_or(math.safe_div(10.0, 4.0), -1.0))
