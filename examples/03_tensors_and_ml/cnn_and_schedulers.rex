-- REX v2.0.0 Example: Modern Neural Network Layers, Training, Checkpointing & ONNX-JSON Export

seed_rng(42)

-- 1. Conv2D + MaxPool2D + GELU feature extraction
let img = tensor_ones([2, 3, 8, 8])
let kernel = tensor_kaiming([4, 3, 3, 3])
let bias = tensor_zeros([4])
let feat = conv2d(img, kernel, bias, 1, 1) |> tensor_gelu |> max_pool2d(2)
print("Conv2D+GELU+MaxPool2D shape:", shape(feat))

-- 2. Scaled Dot-Product Attention & Embedding
let tokens = tensor_from([1, 4, 7, 2], "i64")
let emb_table = tensor_rand([16, 8])
let qkv = embedding(emb_table, tokens)
let ctx = attention(qkv, qkv, qkv)
print("Attention output shape:", shape(ctx))

-- 3. Sequential MLP with GELU, Dropout, AdamW, and Cosine LR
let mlp = nn_sequential([
    layer_linear(4, 16),
    layer_gelu(),
    layer_dropout(0.2),
    layer_linear(16, 2),
    layer_sigmoid()
])

let x = tensor_rand([8, 4])
let y = tensor_ones([8, 2])
let opt = adamw(parameters(mlp), 0.02, 0.01)

model_train(mlp)
var step_idx = 0
while step_idx < 20 {
    opt_zero_grad(opt)
    let pred = forward(mlp, x)
    let loss = bce_loss(pred, y)
    backward(loss)
    let norm = clip_grad_norm(parameters(mlp), 1.0)
    step(opt)
    let cur_lr = lr_cosine(opt, step_idx, 20, 0.001)
    if step_idx == 19 {
        print("Step 19 loss:", t_get(loss, []), "grad_norm:", norm, "lr:", cur_lr)
    }
    step_idx = step_idx + 1
}

model_eval(mlp)
let eval_out = forward(mlp, x)
print("Eval output shape:", shape(eval_out))
print("Memory stats:", runtime_memory_stats())
