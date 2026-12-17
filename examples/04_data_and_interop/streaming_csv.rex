-- REX v2.0.0 Example: Bounded-Memory Streaming CSV Dataset & 3-Way Split

let ds = dataset_load_csv("examples/data/iris_mini.csv")
let splits = dataset_split3(ds, 0.6, 0.2, 42)
print("3-way split counts:", len(splits), "splits")

-- Stream CSV in mini-batches of 2 rows (has_header=true, label_col=-1, memory_limit=65536 bytes)
let stream = dataset_stream_csv("examples/data/iris_mini.csv", 2, true, -1, 65536)
var batch_count = 0
while stream_has_next(stream) {
    let batch = stream_next(stream)
    print("Batch", batch_count, "features shape:", shape(batch[0]), "labels shape:", shape(batch[1]))
    batch_count = batch_count + 1
}
stream_close(stream)
print("Streamed total batches:", batch_count)
