-- REX v2.0.0 Example: JSON Maps, SHA-256, Environment Secrets & Device Discovery

fn build_payload(model_name: str, steps: i64) -> str {
    let payload = {
        "model_name": model_name,
        "steps": steps,
        "precision": "f32"
    }
    return json_stringify(payload)
}

let raw_json = build_payload("rex-transformer", 128)
let parsed = json_parse(raw_json)
print("Parsed model:", parsed.model_name, "steps:", parsed.steps)
print("Keys:", map_keys(parsed), "has precision:", map_has(parsed, "precision"))
print("SHA-256:", sha256_str(raw_json))

-- Safe environment variable lookup (never hardcode API keys)
let token = env_get("REX_API_TOKEN", "")
if token == "" {
    print("REX_API_TOKEN not set; skipping authenticated API call.")
} else {
    print("REX_API_TOKEN detected (length:", len(token), ")")
}

-- Honest GPU device discovery
print("Available devices:", gpu_devices())
print("CUDA available:", gpu_is_available("cuda"))
