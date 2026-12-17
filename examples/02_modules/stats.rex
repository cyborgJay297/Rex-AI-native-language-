-- stats.rex: Reusable descriptive statistics helpers for f64 arrays.
-- Prefixed with `arr_` to avoid shadowing tensor builtins (sum, mean, argmax, etc.).
-- Safe to import in both `rex run` and `rex vm` / `rex build`.

fn arr_sum(xs: array<f64>) -> f64 {
    var total = 0.0
    for x in xs {
        total = total + x
    }
    return total
}

fn arr_mean(xs: array<f64>) -> f64 {
    if len(xs) == 0 { return 0.0 }
    return arr_sum(xs) / to_float(len(xs))
}

fn arr_var(xs: array<f64>) -> f64 {
    if len(xs) == 0 { return 0.0 }
    let m = arr_mean(xs)
    var acc = 0.0
    for x in xs {
        let d = x - m
        acc = acc + d * d
    }
    return acc / to_float(len(xs))
}

fn arr_std(xs: array<f64>) -> f64 {
    return sqrt(arr_var(xs))
}

fn arr_min(xs: array<f64>) -> Option<f64> {
    if len(xs) == 0 { return none() }
    var best = xs[0]
    var i = 1
    while i < len(xs) {
        if xs[i] < best { best = xs[i] }
        i = i + 1
    }
    return some(best)
}

fn arr_max(xs: array<f64>) -> Option<f64> {
    if len(xs) == 0 { return none() }
    var best = xs[0]
    var i = 1
    while i < len(xs) {
        if xs[i] > best { best = xs[i] }
        i = i + 1
    }
    return some(best)
}

fn arr_argmax(xs: array<f64>) -> Option<i64> {
    if len(xs) == 0 { return none() }
    var best_i = 0
    var best_v = xs[0]
    var i = 1
    while i < len(xs) {
        if xs[i] > best_v {
            best_v = xs[i]
            best_i = i
        }
        i = i + 1
    }
    return some(best_i)
}

fn arr_scale(xs: array<f64>, factor: f64) -> array<f64> {
    var out: array<f64> = []
    for x in xs {
        push(out, x * factor)
    }
    return out
}
