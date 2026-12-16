-- REX v1.0.0 — Native Tensor Runtime & Reverse-Mode Autograd Example

let a = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "f32")
let b = tensor_from([[10.0, 20.0, 30.0]])
let c = a + b
print("Broadcast shape:", shape(c), "dtype:", dtype(c), "c[1,2]:", t_get(c, [1, 2]))

let m = matmul(a, transpose(a))
print("Matmul shape:", shape(m), "m[0,0]:", t_get(m, [0, 0]), "m[1,1]:", t_get(m, [1, 1]))

let r = reshape(a, [3, -1])
print("Reshaped [3, -1]:", shape(r))

let sl = t_slice(a, 1, 1, 3)
print("Sliced [:, 1:3]:", shape(sl), "sl[0,0]:", t_get(sl, [0, 0]))

-- Reverse-mode automatic differentiation
let x = tensor_param(tensor_from([3.0]))
let y = x * x + x * 2.0
backward(y)
print("dy/dx at x=3:", t_get(grad(x), [0]))
zero_grad(x)
print("After zero_grad:", t_get(grad(x), [0]))
