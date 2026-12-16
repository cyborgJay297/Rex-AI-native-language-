-- math_ops.rex: Reusable math module for REX v0.2

fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

fn relu(x: f64) -> f64 {
    if x > 0.0 { return x }
    return 0.0
}
