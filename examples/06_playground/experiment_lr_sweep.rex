-- experiment_lr_sweep.rex: Compare SGD, Adam, and AdamW across learning rates
-- on f(w) = (w - 4.0)^2 for 40 steps starting from w = 0.0.
-- Tweak `lrs`, `steps`, or the target formula to experiment!

const STEPS: i64 = 40
const TARGET: f64 = 4.0

fn run_sgd(lr: f64) -> f64 {
    let w = tensor_param(tensor_from([0.0]))
    let opt = sgd([w], lr)
    for _ in range(0, STEPS) {
        opt_zero_grad(opt)
        let d = w - TARGET
        backward(sum(d * d))
        step(opt)
    }
    return abs(t_get(w, [0]) - TARGET)
}

fn run_adam(lr: f64) -> f64 {
    let w = tensor_param(tensor_from([0.0]))
    let opt = adam([w], lr)
    for _ in range(0, STEPS) {
        opt_zero_grad(opt)
        let d = w - TARGET
        backward(sum(d * d))
        step(opt)
    }
    return abs(t_get(w, [0]) - TARGET)
}

fn run_adamw(lr: f64) -> f64 {
    let w = tensor_param(tensor_from([0.0]))
    let opt = adamw([w], lr, 0.01)
    for _ in range(0, STEPS) {
        opt_zero_grad(opt)
        let d = w - TARGET
        backward(sum(d * d))
        step(opt)
    }
    return abs(t_get(w, [0]) - TARGET)
}

let lrs: array<f64> = [0.01, 0.05, 0.1, 0.25, 0.4]
print("Final |w - 4.0| after", STEPS, "steps:")
print("lr     | sgd          | adam         | adamw")
print("-------+--------------+--------------+-------------")
for lr in lrs {
    print(lr, "  |", run_sgd(lr), "|", run_adam(lr), "|", run_adamw(lr))
}
