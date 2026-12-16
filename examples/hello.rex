-- hello.rex: Basic REX v0.1 program

fn greet(name: str) -> str {
  return "Welcome to REX, " + name + "!"
}

let message = "AI Systems Engineer" |> greet
print(message)
