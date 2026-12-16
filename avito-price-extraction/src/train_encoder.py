"""Обучение энкодера по кандидатам и финальный бустинг: python -u src/train_encoder.py
Готовые фолды сохраняются в enc_*/ и при повторном запуске пропускаются."""
import os, gc, math, pickle, random, subprocess, sys, collections, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

SRC = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get('MODEL', 'deepvk/RuModernBERT-base')
MAX_LEN = int(os.environ.get('MAX_LEN', 256))
EPOCHS = int(os.environ.get('EPOCHS', 3))
BATCH = int(os.environ.get('BATCH', 32))
LR = float(os.environ.get('LR', 3e-5))
LIMIT = int(os.environ.get('LIMIT', 0))  # >0: быстрая проверка на части данных
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu' and not LIMIT:
    print('CUDA недоступна, обучение на CPU будет очень медленным', flush=True)
OUT = 'enc_' + MODEL.strip('/').split('/')[-1] + f'_{MAX_LEN}_{EPOCHS}' + (f'_limit{LIMIT}' if LIMIT else '')
os.makedirs(OUT, exist_ok=True)

# 1. Кандидаты строятся тем же кодом, что и на компьютере
for n in ['train', 'val', 'test']:
    if not os.path.exists(f'c_{n}.pkl'):
        subprocess.run([sys.executable, os.path.join(SRC, 's1.py'), f'cache{n}'], check=True)
import genv3  # noqa: F401
data = {n: pickle.load(open(f'c_{n}.pkl', 'rb')) for n in ['train', 'val', 'test']}
s1 = np.load('stage1_scores.npz')
assert [c.text for c in data['train']['c']] == s1['train_text'].tolist(), \
    'Кандидаты не совпали с вашими: проверьте, что csv и .py те же, что на компьютере'
assert len(s1['val']) == len(data['val']['c']) and len(s1['test']) == len(data['test']['c'])
fold, y = s1['fold'], np.asarray(data['train']['y'], dtype=np.float32)

# 2. Тексты: кандидат в [[ ]], соседние реплики с обеих сторон
tok = AutoTokenizer.from_pretrained(MODEL)

def role(m):
    return 'Продавец' if m['side'] else 'Покупатель'

def encode(d):
    parts = []
    for c in d['c']:
        ms = d['msgs'][c.row_idx]
        i, t = c.msg_idx, ms[c.msg_idx]['text']
        left = ' '.join(f"{role(m)}: {m['text']}" for m in ms[max(0, i - 6):i])
        left += f' {role(ms[i])}: {t[:c.start]}'
        right = t[c.end:] + ' ' + ' '.join(f"{role(m)}: {m['text']}" for m in ms[i + 1:i + 7])
        parts.append((c.vertical + '. ' , left[-1500:], f' [[ {t[c.start:c.end]} ]] ', right[:1500]))
    cols = [tok([p[k] for p in parts], add_special_tokens=False)['input_ids'] for k in range(4)]
    ids = []
    for head, left, mid, right in zip(*cols):
        mid = mid[:64]
        room = MAX_LEN - 2 - len(head) - len(mid)
        n_right = min(len(right), max(room // 2, room - len(left)))
        n_left = min(len(left), room - n_right)
        ids.append([tok.cls_token_id] + head + left[len(left) - n_left:] + mid + right[:n_right] + [tok.sep_token_id])
    return ids

enc = {n: encode(d) for n, d in data.items()}

def collate(batch):
    n = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for k, (x, _) in enumerate(batch):
        ids[k, :len(x)] = torch.tensor(x)
        mask[k, :len(x)] = 1
    return ids, mask, torch.tensor([t for _, t in batch], dtype=torch.float32)

def predict(model, ids):
    model.eval()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = np.zeros(len(ids), dtype=np.float32)
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == 'cuda'):
        for s in range(0, len(order), 128):
            j = order[s:s + 128]
            a, m, _ = collate([(ids[i], 0) for i in j])
            out[j] = model(input_ids=a.to(DEV), attention_mask=m.to(DEV)).logits[:, 0].float().cpu().numpy()
    return out

# 3. Пять фолдов (те же, что у первой ступени)
loss_fn = torch.nn.BCEWithLogitsLoss()

def hm(sec):
    m = int(sec // 60)
    return f'{m // 60} ч {m % 60:02d} мин' if m >= 60 else f'{m} мин {int(sec % 60):02d} с'

todo = [k for k in range(5) if not os.path.exists(f'{OUT}/fold{k}.npz')]
print(f'готово фолдов: {5 - len(todo)} из 5, осталось посчитать: {len(todo)}', flush=True)
pred_time = 0.0   # предсказания после обучения фолда; известно после первого фолда в этом запуске
for f in range(5):
    path = f'{OUT}/fold{f}.npz'
    if os.path.exists(path):
        print('фолд', f, 'уже готов')
        continue
    random.seed(42 + f); torch.manual_seed(42 + f)
    fold_start = time.time()
    left_folds = len([k for k in todo if k > f])
    tr_idx = np.flatnonzero(fold != f)
    va_idx = np.flatnonzero(fold == f)
    if LIMIT:
        tr_idx = tr_idx[:LIMIT]
    loader = DataLoader([(enc['train'][i], y[i]) for i in tr_idx], batch_size=BATCH, shuffle=True, collate_fn=collate)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(loader) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    train_start = time.time()
    for ep in range(EPOCHS):
        model.train()
        total = 0.0
        for step, (a, m, t) in enumerate(loader, 1):
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                logits = model(input_ids=a.to(DEV), attention_mask=m.to(DEV)).logits[:, 0]
                loss = loss_fn(logits.float(), t.to(DEV))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() >= before:
                sch.step()
            total += loss.item()
            if step % 100 == 0 or step == len(loader):
                done = ep * len(loader) + step
                per_step = (time.time() - train_start) / done
                fold_left = per_step * (steps - done) + pred_time
                all_left = fold_left + left_folds * (per_step * steps + pred_time)
                print(f'фолд {f} эпоха {ep + 1}/{EPOCHS} шаг {step}/{len(loader)} loss {total / step:.4f} | '
                      f'до конца фолда ~{hm(fold_left)}, всех фолдов ~{hm(all_left)}', flush=True)
    pred_start = time.time()
    print('обучение фолда закончено, считаю предсказания...', flush=True)
    res = {'oof': predict(model, [enc['train'][i] for i in va_idx]),
           'val': predict(model, enc['val']), 'test': predict(model, enc['test'])}
    np.savez(path + '.tmp.npz', **res)
    os.replace(path + '.tmp.npz', path)
    pred_time = time.time() - pred_start
    print(f'фолд {f} сохранён, занял {hm(time.time() - fold_start)}; осталось фолдов: {left_folds}', flush=True)
    del model, opt; gc.collect(); torch.cuda.empty_cache()

e_oof = np.zeros(len(y), dtype=np.float32)
e_val = np.zeros(len(data['val']['c']), dtype=np.float32)
e_test = np.zeros(len(data['test']['c']), dtype=np.float32)
for f in range(5):
    r = np.load(f'{OUT}/fold{f}.npz')
    e_oof[fold == f] = r['oof']
    e_val += r['val'] / 5
    e_test += r['test'] / 5

# 4. Бустинг с оценками энкодера и без них (функции берутся из s2.py)
import lightgbm as lgb
ns = {}
exec(open(os.path.join(SRC, 's2.py'), encoding='utf-8').read().split("tr=load('train')")[0], ns)
P, feats, best, decide, thresholds = (ns[k] for k in ['P', 'feats', 'best', 'decide', 'thresholds'])
tr, va, te = data['train'], data['val'], data['test']

def enc_feats(d, e):
    by = collections.defaultdict(list)
    for i, c in enumerate(d['c']):
        by[c.row_idx].append(i)
    X = np.zeros((len(d['c']), 5), dtype=np.float32)
    for idx in by.values():
        sc = e[idx]
        rank = np.argsort(-sc).argsort()
        for k, i in enumerate(idx):
            text = d['c'][i].text
            rest = [e[j] for j in idx if d['c'][j].text != text]
            same = [e[j] for j in idx if d['c'][j].text == text]
            X[i] = [e[i], rank[k], e[i] - sc.max(), e[i] - max(rest, default=-20), max(same)]
    return X

base = [np.nan_to_num(feats(d, p), posinf=1e30) for d, p in [(tr, s1['oof']), (va, s1['val']), (te, s1['test'])]]
extra = [enc_feats(tr, e_oof), enc_feats(va, e_val), enc_feats(te, e_test)]
params = dict(objective='binary', learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbosity=-1, seed=42)

def boost(A, V, T):
    po, pv, pt = np.zeros(len(y)), np.zeros(len(V)), np.zeros(len(T))
    for f in range(5):
        m = lgb.train(params, lgb.Dataset(A[fold != f], y[fold != f]), 1200)
        po[fold == f] = m.predict(A[fold == f])
        pv += m.predict(V) / 5
        pt += m.predict(T) / 5
    return po, pv, pt

preds = {}
for name, (A, V, T) in {'без энкодера': base,
                        'с энкодером': [np.hstack([b, x]) for b, x in zip(base, extra)]}.items():
    po, pv, pt = boost(A, V, T)
    th = thresholds(tr, po)
    for split, d, p in [('oof', tr, po), ('val', va, pv)]:
        pred = decide(d, *best(d, p), th)
        r = P.evaluate_predictions(d['df'], pred)
        print(name, split, round(r['macro_f1'], 4), {k: round(v['f1'], 4) for k, v in r['verticals'].items()})
    preds[name] = (decide(va, *best(va, pv), th), decide(te, *best(te, pt), th))

# парный бутстрэп на val
rng = np.random.default_rng(0)
yt, vv = va['df'].target.to_numpy(), va['df'].vertical.to_numpy()
a, b = (np.array(preds[k][0], dtype=object) for k in ['без энкодера', 'с энкодером'])
diff = []
for _ in range(1000):
    fa, fb = [], []
    for v in P.VERTICALS:
        idx = np.flatnonzero(vv == v)
        s = rng.choice(idx, len(idx))
        fa.append(P.exact_metric(yt[s], a[s])['f1']); fb.append(P.exact_metric(yt[s], b[s])['f1'])
    diff.append(np.mean(fb) - np.mean(fa))
print('прибавка энкодера на val (2.5%, медиана, 97.5%):', np.quantile(diff, [.025, .5, .975]).round(4))

pred = preds['с энкодером'][1]
out = pd.DataFrame({'chat_id': te['df'].chat_id, 'target_price': pred})
assert len(out) == len(te['df']) and out.chat_id.is_unique and (out.target_price != '').all()
out.to_csv('answer_nn.csv', index=False, encoding='utf-8')
print('Готово: answer_nn.csv,', len(out), 'строк, отличий от варианта без энкодера:',
      sum(p != q for p, q in zip(pred, preds['без энкодера'][1])))
