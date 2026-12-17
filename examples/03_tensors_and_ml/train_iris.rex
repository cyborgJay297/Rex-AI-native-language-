-- Train, evaluate, save, and reload a classifier on the UCI Iris dataset.

seed_rng(42)

let raw = dataset_load_csv("examples/data/iris_150.csv")
print("Dataset rows:", len(raw))
print("Label IDs: 0=setosa, 1=versicolor, 2=virginica")

let splits = dataset_split(raw, 0.80, 42)
let train_ds = splits[0]
let test_ds = splits[1]
print("Training rows:", len(train_ds), "Held-out test rows:", len(test_ds))

model IrisClassifier {
  layers {
    dense(4, 16)
    relu()
    dense(16, 16)
    relu()
    dense(16, 3)
  }
}

train IrisClassifier using train_ds {
  optimizer: "adam",
  loss: "cross_entropy",
  epochs: 150,
  lr: 0.01
}

let test_batches = dataset_batches(test_ds, 100, false)
let test_batch = test_batches[0]
let test_logits = infer IrisClassifier(test_batch[0])
print("Held-out accuracy:", accuracy(test_logits, test_batch[1]))

save_model(IrisClassifier, "iris_classifier.rexm")
let deployed = load_model("iris_classifier.rexm")
let probes = tensor_from([
  [5.1, 3.5, 1.4, 0.2],
  [6.4, 3.2, 4.5, 1.5],
  [6.3, 3.3, 6.0, 2.5]
])
let probe_labels = tensor_from([0.0, 1.0, 2.0])
let probe_logits = infer deployed(probes)
print("Reloaded probe class IDs:", argmax(probe_logits, 1))
print("Reloaded probe accuracy:", accuracy(probe_logits, probe_labels))
