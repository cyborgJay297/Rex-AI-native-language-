-- math_ops.rex: Reusable scalar math & activation helpers.
-- Safe to import in both `rex run` and `rex vm` / `rex build`.

fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

fn relu(x: f64) -> f64 {
    if x > 0.0 { return x }
    return 0.0
}

fn leaky_relu_scalar(x: f64, alpha: f64) -> f64 {
    if x > 0.0 { return x }
    return alpha * x
}

fn sigmoid_scalar(x: f64) -> f64 {
    return 1.0 / (1.0 + exp(-x))
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    return a + (b - a) * t
}

fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    return abs(a - b) <= eps
}

fn normalize_01(x: f64, lo: f64, hi: f64) -> Result<f64, str> {
    if hi == lo {
        return err("normalize_01: hi and lo must differ")
    }
    return ok((x - lo) / (hi - lo))
}

fn safe_div(a: f64, b: f64) -> Result<f64, str> {
    if b == 0.0 {
        return err("safe_div: division by zero")
    }
    return ok(a / b)
}
