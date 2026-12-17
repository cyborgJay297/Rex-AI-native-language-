-- REX v1.0.0 — CSV Dataset Loading, Normalization, Split, Training & Evaluation

seed_rng(42)

let raw = dataset_load_csv("examples/data/iris_mini.csv")
print("Loaded rows:", len(raw), "columns:", dataset_columns(raw))

let norm = dataset_normalize(raw)
let splits = dataset_split(norm, 0.75, 42)
let train_ds = splits[0]
let test_ds = splits[1]
print("Train rows:", len(train_ds), "Test rows:", len(test_ds))

model BinaryClf {
  layers {
    dense(2, 4)
    relu()
    dense(4, 2)
  }
}

train BinaryClf using train_ds {
  optimizer: "adam",
  loss: "cross_entropy",
  epochs: 80,
  lr: 0.05
}

let test_batches = dataset_batches(test_ds, 10, false)
let test_x = test_batches[0][0]
let test_y = test_batches[0][1]
let logits = infer BinaryClf(test_x)
print("Test accuracy:", accuracy(logits, test_y))
