-- main.rex: Multi-file direct-import example using math_ops, stats, and assert_utils.
-- Runs on BOTH `rex run`, `rex vm`, and `rex build`.

import "math_ops.rex"
import "stats.rex"
import "assert_utils.rex"

let raw: array<f64> = [-2.0, -0.5, 0.25, 1.5, 3.0]
var cleaned: array<f64> = []
for s in raw {
    let out = s |> relu |> clamp(0.0, 1.0)
    push(cleaned, out)
}

print("cleaned:", cleaned)
print("mean:", arr_mean(cleaned), "std:", arr_std(cleaned))
print("min:", unwrap_or(arr_min(cleaned), -1.0), "max:", unwrap_or(arr_max(cleaned), -1.0))
print("argmax:", unwrap_or(arr_argmax(raw), -1))

let scaled = arr_scale([1.0, 2.0, 3.0], 2.5)
let s = new_suite("02_modules self-check")
assert_eq(s, cleaned, [0.0, 0.0, 0.25, 1.0, 1.0], "relu |> clamp pipeline")
assert_near(s, arr_mean(cleaned), 0.45, 0.000001, "arr_mean")
assert_near(s, sigmoid_scalar(0.0), 0.5, 0.000001, "sigmoid_scalar(0) == 0.5")
assert_near(s, lerp(10.0, 20.0, 0.25), 12.5, 0.000001, "lerp")
assert_eq(s, scaled, [2.5, 5.0, 7.5], "arr_scale")
assert_true(s, is_err(safe_div(1.0, 0.0)), "safe_div zero returns err")
assert_near(s, unwrap(normalize_01(5.0, 0.0, 10.0)), 0.5, 0.000001, "normalize_01")
assert_true(s, is_none(arr_min([])), "arr_min empty returns none")
suite_summary(s)
