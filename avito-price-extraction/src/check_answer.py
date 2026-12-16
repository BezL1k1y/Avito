import json
import sys

import pandas as pd

answer_path = sys.argv[1] if len(sys.argv) > 1 else "answer.csv"
ans = pd.read_csv(answer_path, dtype=str, keep_default_na=False)
test = pd.read_csv("test.csv", dtype=str, keep_default_na=False)

ok = True
def check(name, cond):
    global ok
    print(("OK   " if cond else "FAIL ") + name)
    ok &= bool(cond)

check("заголовок chat_id,target_price", list(ans.columns) == ["chat_id", "target_price"])
check(f"число строк {len(ans)} = {len(test)}", len(ans) == len(test))
check("chat_id без повторов", ans.chat_id.is_unique)
check("набор chat_id как в test", set(ans.chat_id) == set(test.chat_id))
check("нет пустых значений", (ans.target_price.str.strip() == "").sum() == 0)

texts = {}
for cid, payload in zip(test.chat_id, test.payload):
    texts[cid] = [m["text"] for m in json.loads(payload)]
bad = [c for c, t in zip(ans.chat_id, ans.target_price)
       if t != "NONE" and not any(t in x for x in texts[c])]
check(f"каждая цена есть в тексте диалога (ошибок: {len(bad)})", not bad)

merged = ans.merge(test[["chat_id", "vertical"]], on="chat_id")
share = merged.groupby("vertical").target_price.apply(lambda s: round((s != "NONE").mean(), 3))
print("доля ответов с ценой по категориям:", share.to_dict())
print("ИТОГ:", "всё в порядке" if ok else "есть проблемы")
