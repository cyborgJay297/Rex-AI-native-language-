-- option_result.rex: Typed Option<T> and Result<T, E> with function-style helpers.
-- Note: use `unwrap(r)` / `unwrap_or(r, fallback)`, not `r.unwrap()`.
-- Runs identically on both `rex run` and `rex vm`.

fn safe_div(a: f64, b: f64) -> Result<f64, str> {
    if b == 0.0 {
        return err("division by zero")
    }
    return ok(a / b)
}

fn find_index(items: array<str>, target: str) -> Option<i64> {
    var i = 0
    while i < len(items) {
        if items[i] == target {
            return some(i)
        }
        i = i + 1
    }
    return none()
}

let r_ok: Result<f64, str> = safe_div(15.0, 4.0)
let r_err: Result<f64, str> = safe_div(15.0, 0.0)
print("r_ok:", is_ok(r_ok), unwrap(r_ok))
print("r_err:", is_err(r_err), "fallback:", unwrap_or(r_err, -1.0))

let langs: array<str> = ["c++", "rust", "rex", "python"]
let hit: Option<i64> = find_index(langs, "rex")
let miss: Option<i64> = find_index(langs, "cobol")
print("hit:", is_some(hit), unwrap_or(hit, -1))
print("miss:", is_none(miss), unwrap_or(miss, -1))

-- Structural equality and clean JSON encoding
print("none() == none():", none() == none())
print("ok(1) == err(1):", ok(1) == err(1))
print("json:", json_stringify(none()), json_stringify(some(7)), json_stringify(ok(5)), json_stringify(err("bad")))
