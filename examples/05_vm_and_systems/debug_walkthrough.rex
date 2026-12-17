-- debug_walkthrough.rex: Interactive debugger practice file.
-- Try:
--   rex debug examples/05_vm_and_systems/debug_walkthrough.rex
-- Then enter:
--   b 14        -- breakpoint inside `transform` (hits on every call)
--   c           -- run to first hit
--   bt          -- inspect call stack (#0 transform, #1 process_all, #2 <main>)
--   p x         -- inspect local argument `x`
--   s           -- step to next line
--   c           -- continue to next call
--   q           -- quit

fn transform(x: i64, bonus: i64) -> i64 {
    let doubled = x * 2
    return doubled + bonus
}

fn process_all(values: array<i64>, bonus: i64) -> i64 {
    var total = 0
    for v in values {
        let out = transform(v, bonus)
        print("item:", v, "->", out)
        total = total + out
    }
    return total
}

let result = process_all([2, 5, 8], 1)
print("total:", result)
