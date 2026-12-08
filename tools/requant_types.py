"""Write a llama-quantize --tensor-type-file that pins every tensor to its current type (verbatim copy)
except dense targets, which get a smaller type.
Usage: requant_types.py <profile> <shard1.gguf> [<shard2> ...] > types.txt
Experts (*_exps) and the PLE embedding are never touched.
rq5 (2026-12-08): -451 MiB, KLD 0.063 / top-1 89.9% vs IQ4_XS (noise floor 0.000 / 99.98%) -> REJECTED."""
import re, sys
from gguf import GGUFReader

PROFILES = {  # (name regex, current type, new type)
    "rq5": [(r"\.attn_qkv_gate\.weight$", "Q5_K", "Q4_K"), (r"^output\.weight$", "Q6_K", "Q5_K"), (r".*", "Q8_0", "Q5_K")],
    "rq6": [(r".*", "Q8_0", "Q6_K")],
}


def target(rules, name, ty):
    if "_exps" in name or "per_layer_token_embd" in name:
        return ty
    for rx, cur, new in rules:
        if ty == cur and re.search(rx, name):
            return new
    return ty


if __name__ == "__main__":
    r5 = PROFILES["rq5"]
    assert target(r5, "blk.3.ffn_up_exps.weight", "Q8_0") == "Q8_0"
    assert target(r5, "blk.3.attn_qkv_gate.weight", "Q5_K") == "Q4_K"
    assert target(r5, "blk.3.ssm_out.weight", "Q8_0") == "Q5_K"
    assert target(PROFILES["rq6"], "blk.3.attn_qkv_gate.weight", "Q5_K") == "Q5_K"
    rules = PROFILES[sys.argv[1]]
    for path in sys.argv[2:]:
        for t in GGUFReader(path).tensors:
            print(f"^{re.escape(t.name)}$={target(rules, t.name, t.tensor_type.name).lower()}")
