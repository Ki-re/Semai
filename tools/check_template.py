import re, sys, jinja2
def rx(m): raise RuntimeError(m)
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = rx
orig = env.from_string(re.sub(r"{%-? *(end)?generation *-?%}", "", open(sys.argv[1], encoding="utf-8").read()))
new = env.from_string(re.sub(r"{%-? *(end)?generation *-?%}", "", open(sys.argv[2], encoding="utf-8").read()))
msgs = [{"role": "user", "content": "hi"}]
def r(t, **kw): return t.render(messages=msgs, add_generation_prompt=True, **kw)
# every combination the original accepts renders identically
for et in (None, True, False):
    for re_ in (None, "xhigh", "high", "low", "off"):
        kw = {k: v for k, v in (("enable_thinking", et), ("reasoning_effort", re_)) if v is not None}
        try: o = r(orig, **kw)
        except RuntimeError: o = None
        n = r(new, **kw) if not (et is True and re_ == "off") else None
        assert o is None or o == n, kw
# the previously-raising case now equals plain thinking-off
assert r(new, enable_thinking=False, reasoning_effort="low") == r(orig, enable_thinking=False)
print("template OK")
