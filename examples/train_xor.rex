-- REX v1.0.0 — XOR Neural Network Training, Persistence & Inference

seed_rng(123)

let X = tensor_from([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
let Y = tensor_from([[0.0], [1.0], [1.0], [0.0]])

model XorNet {
  layers {
    dense(2, 8)
    tanh()
    dense(8, 1)
    sigmoid()
  }
}

let opt = adam(parameters(XorNet), 0.05)
let init_loss = t_get(mse_loss(forward(XorNet, X), Y), [])
print("Initial loss:", init_loss)

var epoch = 0
while epoch < 200 {
  opt_zero_grad(opt)
  let pred = forward(XorNet, X)
  let loss = mse_loss(pred, Y)
  backward(loss)
  step(opt)
  epoch = epoch + 1
}

let final_loss = t_get(mse_loss(forward(XorNet, X), Y), [])
print("Final loss:", final_loss)

let model_path = "/tmp/rex_xor_example.rexm"
save_model(XorNet, model_path)
let loaded = load_model(model_path)
let preds = infer loaded(X)
print("Loaded model predictions:", preds)
