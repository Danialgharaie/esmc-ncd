"""Navigation order for the interactive viewer and print exports."""

tree = {
    "encoder": ["embedding", "stack", "logits", "sae", "complete"],
    "embedding": ["tokens", "mask"],
    "stack": ["block", "scale-norm"],
    "block": ["expanded", "residual", "attention", "swiglu"],
    "attention": ["qkv", "norm", "rope", "head", "merge"],
    "rope": ["pair"],
    "head": ["softmax", "values"],
    "swiglu": ["up", "silu"],
    "logits": ["gelu", "vocab"],
    "sae": ["sae-input", "standard", "encode", "topk", "decode", "error", "sae-output"],
    "sae-input": ["delta"],
    "sae-output": ["idf"],
}


def walk(x):
    yield x
    for c in tree.get(x, []):
        yield from walk(c)


names = list(walk("encoder"))
