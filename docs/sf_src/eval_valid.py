"""Valid-spec rate and mean reward of a (possibly adapted) causal LM on held-out tasks, greedy decoding."""
import json, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from implied.data import MarketStore
from implied.forecaster import World, load_tasks, build_context, Executor, baseline, reward_from_prediction
from implied.forecaster.policies import parse_completion
from implied.forecaster.prompts import SYSTEM, USER
db, tasks_path, model_id, adapter, k, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
torch.manual_seed(0)
w = World(MarketStore(db)); ex = Executor(w)
tok = AutoTokenizer.from_pretrained(model_id)
lm = AutoModelForCausalLM.from_pretrained(model_id)
if adapter != "-":
    from peft import PeftModel
    lm = PeftModel.from_pretrained(lm, adapter)
lm.eval()
res = []
t0 = time.time()
for t in load_tasks(tasks_path):
    ctx = build_context(w, t, k=k)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(context=ctx.render())}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt")
    with torch.no_grad():
        g = lm.generate(**ids, max_new_tokens=160, do_sample=False)
    text = tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    prop = parse_completion(text, ctx)
    bp = baseline(w, t, ctx)[1]
    r = -1.0
    if prop.spec is not None:
        try:
            r = reward_from_prediction(t, ex.predict(prop.spec, t), bp, prop.spec)
        except Exception as e:
            r = -1.0
    res.append({"task": t.task_id, "valid": prop.spec is not None, "reward": r, "family": (prop.spec or {}).get("family"),
                "text": text[:200], "error": prop.error[:120]})
summary = {"n": len(res), "valid_rate": sum(x["valid"] for x in res) / len(res),
           "mean_reward": sum(x["reward"] for x in res) / len(res),
           "mean_reward_valid": (sum(x["reward"] for x in res if x["valid"]) / max(1, sum(x["valid"] for x in res))),
           "families": {f: sum(1 for x in res if x["family"] == f) for f in set(x["family"] for x in res)},
           "seconds": round(time.time() - t0)}
json.dump({"summary": summary, "rows": res}, open(out, "w"), indent=1)
print(json.dumps(summary))
