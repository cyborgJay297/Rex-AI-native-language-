-- main.rex: Multi-file module import example in REX v0.2

import "math_ops.rex"

let samples = [-1.5, 0.25, 2.5]
for s in samples {
    let out = s |> relu |> clamp(0.0, 1.0)
    print(s, "->", out)
}
