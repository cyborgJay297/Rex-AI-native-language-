-- mini_test_suite.rex: Template for writing self-checking REX tests.
-- Runs cleanly on `rex run`, `rex vm`, and `rex build`.

import "../02_modules/math_ops.rex"
import "../02_modules/stats.rex"
import "../02_modules/assert_utils.rex"

let s = new_suite("playground smoke suite")

-- 1. Pipelines & math helpers
assert_eq(s, -5.0 |> relu, 0.0, "relu(-5) == 0")
assert_eq(s, 3.5 |> relu |> clamp(0.0, 2.0), 2.0, "relu |> clamp")
assert_near(s, leaky_relu_scalar(-10.0, 0.1), -1.0, 0.000001, "leaky_relu_scalar")
assert_near(s, sigmoid_scalar(0.0), 0.5, 0.000001, "sigmoid_scalar(0)")

-- 2. Stats helpers & Option/Result
let vals: array<f64> = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
assert_near(s, arr_mean(vals), 5.0, 0.000001, "arr_mean")
assert_near(s, arr_std(vals), 2.0, 0.000001, "arr_std")
assert_eq(s, arr_argmax(vals), some(7), "arr_argmax returns Option")
assert_true(s, is_none(arr_argmax([])), "arr_argmax empty returns none")
assert_true(s, is_err(normalize_01(5.0, 2.0, 2.0)), "normalize_01 rejects zero span")

-- 3. Structural equality across aggregates & tensors
assert_eq(s, {"a": [1, 2], "b": 3}, {"b": 3, "a": [1, 2]}, "nested map/array equality")
let m = tensor_from([[1.0, 2.0], [3.0, 4.0]])
assert_eq(s, transpose(m), tensor_from([[1.0, 3.0], [2.0, 4.0]]), "transposed tensor equality")
assert_ne(s, to_dtype(m, "f32"), m, "different tensor dtypes are not equal")

-- 4. Tensors, scalar ops & broadcasting
let v = tensor_from([1.0, 2.0, 3.0])
assert_eq(s, v * 2.0 + 1.0, tensor_from([3.0, 5.0, 7.0]), "tensor-scalar ops")
assert_eq(s, -v, tensor_from([-1.0, -2.0, -3.0]), "unary tensor negation")
let mask = tensor_from([true, false, true])
assert_eq(s, masked_fill(tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), mask, 0.0),
          tensor_from([[0.0, 2.0, 0.0], [0.0, 5.0, 0.0]]), "masked_fill broadcast")

-- 5. Closures
fn make_adder(k: i64) {
    fn add(x: i64) -> i64 { return x + k }
    return add
}
let add10 = make_adder(10)
assert_eq(s, add10(32), 42, "closure captures parameter")

-- 6. JSON formatting & surrogate pairs
assert_eq(s, json_stringify({"x": 1.0}), "{\"x\":1.0}", "json preserves float .0")
assert_eq(s, json_stringify(none()), "null", "json none() -> null")
assert_eq(s, json_stringify(ok(5)), "{\"ok\":5}", "json ok(5)")
assert_eq(s, len(json_parse("\"\\ud83d\\ude00\"")), 4, "json surrogate pair -> 4-byte UTF-8")

suite_summary(s)
