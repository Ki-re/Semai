"""Compare quality v2 runs against best-r5: score, by kind, flips, sign test, wall times.
Usage: python tools/qcompare.py <name> [<name> ...]"""
import json, math, sys

rows = [json.loads(l) for l in open("quality.jsonl", encoding="utf-8")]


def last(name):
    r = [x for x in rows if x["name"] == name and x["dataset"].endswith("v2.jsonl") and x.get("ok")]
    return r[-1] if r else None


def sign_p(lost, won):
    n, k = lost + won, min(lost, won)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


if __name__ == "__main__":
    assert sign_p(4, 0) == 0.125 and sign_p(0, 0) == 1.0
    ref = last("best-r5")
    ia = {i["id"]: i for i in ref["items"]}
    for name in ["best-r5"] + sys.argv[1:]:
        x = last(name)
        if not x:
            print(name, "no finished run"); continue
        ib = {i["id"]: i for i in x["items"]}
        lost = [k for k in ia if ia[k]["correct"] and not ib[k]["correct"]]
        won = [k for k in ia if not ia[k]["correct"] and ib[k]["correct"]]
        k = x["accuracy_by_kind"]
        print(f"{name:28s} {x['correct']}/50 code {k['code']['correct']} math {k['math']['correct']} | "
              f"median tok {x['median_completion_tokens']:.0f} median wall {x['median_wall_s_per_item']:.1f}s "
              f"mean wall {x['mean_wall_s_per_item']:.1f}s | lost {lost} won {won} p={sign_p(len(lost), len(won)):.3f}")
