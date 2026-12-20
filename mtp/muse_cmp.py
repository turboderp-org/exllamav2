"""Compare per-module prefill outputs drafter-vs-no-drafter; first divergent module."""
import torch
a = torch.load("/tmp/muse_draft1.pt", weights_only=False)
b = torch.load("/tmp/muse_draft0.pt", weights_only=False)
print("first drafter=%s nodraft=%s" % (a["first"], b["first"]))
ta, tb = a["tensors"], b["tensors"]
for i in sorted(ta):
    if i not in tb:
        continue
    x, y = ta[i].float().flatten(), tb[i].float().flatten()
    if x.shape != y.shape:
        print("%2d SHAPE DIFF %s vs %s" % (i, x.shape, y.shape))
        continue
    cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
    md = (x - y).abs().max().item()
    rel = md / (y.abs().max().item() + 1e-9)
    flag = " <<< DIVERGE" if cos < 0.999 else ""
    print("%2d %-40s cos=%.6f maxdiff=%.4f rel=%.4f%s"
          % (i, a["stats"][i][0], cos, md, rel, flag))
