-- experiment_activation_compare.rex: Compare built-in tensor activations on the same inputs.
-- Runs on BOTH `rex run` and `rex vm`.

let x = tensor_from([-3.0, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0])

print("input     :", x)
print("relu      :", t_relu(x))
print("leaky_relu:", tensor_leaky_relu(x, 0.1))
print("sigmoid   :", t_sigmoid(x))
print("tanh      :", t_tanh(x))
print("gelu      :", tensor_gelu(x))
print("silu      :", tensor_silu(x))
print("softmax   :", t_softmax(x))
