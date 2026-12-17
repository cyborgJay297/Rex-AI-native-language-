-- closures_and_recursion.rex: Lexical closures, per-iteration capture, and recursion.
-- Runs identically on both `rex run` and `rex vm` (and builds with `rex build`).

-- 1. Nested helper capturing a parameter
fn make_multiplier(factor: i64) {
    fn apply(x: i64) -> i64 {
        return x * factor
    }
    return apply
}

let triple = make_multiplier(3)
let tenx = make_multiplier(10)
print("triple(7):", triple(7), "tenx(4):", tenx(4))

-- 2. Escaping closure with independent mutable state
fn make_counter(start: i64) {
    var count = start
    fn next() -> i64 {
        count = count + 1
        return count
    }
    return next
}

let c1 = make_counter(0)
let c2 = make_counter(100)
print("counters:", c1(), c1(), c2(), c1())

-- 3. Per-iteration capture inside a `for` loop
var funcs = []
for i in range(0, 4) {
    fn get_i() -> i64 { return i }
    push(funcs, get_i)
}
print("loop capture:", funcs[0](), funcs[1](), funcs[2](), funcs[3]())

-- 4. Mutual recursion (default call depth is 64; raise with --max-depth up to 256)
fn is_even(n: i64) -> bool {
    if n == 0 { return true }
    return is_odd(n - 1)
}

fn is_odd(n: i64) -> bool {
    if n == 0 { return false }
    return is_even(n - 1)
}

print("is_even(12):", is_even(12), "is_odd(12):", is_odd(12), "is_odd(9):", is_odd(9))
