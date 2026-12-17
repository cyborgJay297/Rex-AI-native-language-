-- pipeline.rex: Functions, loops, and pipeline operator in REX v0.1

fn scale(x: f64, factor: f64) -> f64 {
    return x * factor
}

fn shift(x: f64, bias: f64) -> f64 {
    return x + bias
}

fn relu(x: f64) -> f64 {
    if x > 0.0 {
        return x
    }
    return 0.0
}

let inputs = [-2.0, -0.5, 0.0, 1.5, 3.0]
for v in inputs {
    let out = v |> scale(2.0) |> shift(0.5) |> relu
    print(v, "->", out)
}
