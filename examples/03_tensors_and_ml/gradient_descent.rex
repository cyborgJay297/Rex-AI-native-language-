-- gradient_descent.rex: Reverse-mode autograd in action.
-- Part 1 minimizes f(w) = (w - 4)^2.
-- Part 2 fits a linear line y = 3x + 2 from 5 points using Adam.
-- Runs on BOTH `rex run` and `rex vm`.

-- Part 1: 1-D quadratic minimization
let w = tensor_param(tensor_from([0.0]))
let opt1 = sgd([w], 0.25)

for _ in range(0, 15) {
    opt_zero_grad(opt1)
    let diff = w - 4.0
    let loss = sum(diff * diff)
    backward(loss)
    step(opt1)
}
print("Part 1 | w (target 4.0):", t_get(w, [0]))

-- Part 2: 1-D linear regression y = 3x + 2
let xs = tensor_from([1.0, 2.0, 3.0, 4.0, 5.0])
let ys = tensor_from([5.0, 8.0, 11.0, 14.0, 17.0])

let slope = tensor_param(tensor_from([0.0]))
let intercept = tensor_param(tensor_from([0.0]))
let opt2 = adam([slope, intercept], 0.1)

for step_i in range(0, 400) {
    opt_zero_grad(opt2)
    let pred = xs * slope + intercept
    let loss = mse_loss(pred, ys)
    backward(loss)
    step(opt2)
}

print("Part 2 | slope (target 3.0):", t_get(slope, [0]), "intercept (target 2.0):", t_get(intercept, [0]))
