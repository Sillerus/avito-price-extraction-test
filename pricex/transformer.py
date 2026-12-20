"""Optional GPU booster: a fine-tuned BERT cross-encoder that scores each candidate span
in its dialog context. Its out-of-fold scores are fed into stage 2 of PriceExtractor as extra
features. Needs torch + transformers and a GPU (Colab T4 is enough).

Input for one candidate (text pair):
    A: "<vertical>: <buyer message with the candidate wrapped in [[ ]]>"
    B: chronological window of the dialog around that message ("Покупатель: ..." / "Продавец: ...")
"""
import json
import re

import numpy as np

from .candidates import clean_text

VERT_RU = {'Goods': 'Товары', 'Transport': 'Транспорт', 'Realty': 'Недвижимость', 'Services': 'Услуги'}
ROLE = {False: 'Покупатель', True: 'Продавец'}


def _squash(s):
    return re.sub(r'\s+', ' ', s).strip()


def build_pairs(df, meta, msg_chars=220, ctx_chars=900):
    rows = {r['chat_id']: r for r in df.to_dict('records')}
    cache, A, B = {}, [], []
    for m in meta:
        if m.chat_id not in cache:
            msgs = json.loads(rows[m.chat_id]['payload'])
            cache[m.chat_id] = [(bool(x['side']), clean_text(x.get('text') or '')) for x in msgs]
        msgs = cache[m.chat_id]
        t = msgs[m.mi][1]
        lo, hi = max(0, m.s - msg_chars // 2), min(len(t), m.e + msg_chars // 2)
        marked = t[lo:m.s] + ' [[' + t[m.s:m.e] + ']] ' + t[m.e:hi]
        A.append(f'{VERT_RU.get(m.vertical, m.vertical)}: {_squash(marked)}')
        lines = {m.mi: f'{ROLE[msgs[m.mi][0]]}: {_squash(marked)}'}
        budget = ctx_chars - len(lines[m.mi])
        i, j = m.mi - 1, m.mi + 1
        while budget > 0 and (i >= 0 or j < len(msgs)):
            for k in (i, j):
                if 0 <= k < len(msgs) and k not in lines and budget > 0:
                    line = f'{ROLE[msgs[k][0]]}: {_squash(msgs[k][1])[:msg_chars]}'
                    lines[k] = line
                    budget -= len(line)
            i, j = i - 1, j + 1
        B.append(' | '.join(lines[k] for k in sorted(lines)))
    return A, B


def _predict(model, tok, A, B, bs, max_len, device):
    import torch
    order = np.argsort([len(a) + len(b) for a, b in zip(A, B)])
    out = np.zeros(len(A), np.float32)
    model.eval()
    with torch.no_grad():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            enc = tok([A[i] for i in idx], [B[i] for i in idx], truncation='only_second',
                      max_length=max_len, padding=True, return_tensors='pt').to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(**enc).logits.float().squeeze(-1)
            out[idx] = torch.sigmoid(logits).cpu().numpy()
    return out


def train_cross_encoder(A, B, y, A_pred_sets, model_name, epochs=2, lr=3e-5, bs=32,
                        max_len=256, seed=0, log=print):
    """Fine-tune once and return predictions for each (A, B) set in A_pred_sets."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)
    idx = np.arange(len(A))

    def collate(batch):
        enc = tok([A[i] for i in batch], [B[i] for i in batch], truncation='only_second',
                  max_length=max_len, padding=True, return_tensors='pt')
        enc['labels'] = torch.tensor([float(y[i]) for i in batch])
        return enc

    dl = DataLoader(idx, batch_size=bs, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for step, batch in enumerate(dl):
            labels = batch.pop('labels').to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(**batch).logits.float().squeeze(-1)
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        log(f'  epoch {ep}: loss {tot / max(1, len(dl)):.4f}')
    preds = [_predict(model, tok, a, b, bs * 2, max_len, device) for a, b in A_pred_sets]
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return preds


def cross_encoder_scores(pe, test_df, test_cands, model_name='DeepPavlov/rubert-base-cased-conversational',
                         prune=0.005, epochs=2, lr=3e-5, bs=32, max_len=256, log=print):
    """OOF scores for pe's training candidates (same folds as stage 1) and fold-averaged test scores.
    Candidates that stage-1 GBM already rejects (score < prune) are skipped and get 0."""
    M, y, folds = pe.M, pe.y, pe.folds
    keep = pe.oof1['gbm'] >= prune
    A, B = build_pairs(pe.train_df, M)
    Dt, St, Mt = test_cands
    s1_test = pe.predict_stage1_gbm(test_cands)
    keep_t = s1_test >= prune
    At, Bt = build_pairs(test_df, Mt)
    At = [a for a, k in zip(At, keep_t) if k]
    Bt = [b for b, k in zip(Bt, keep_t) if k]
    oof = np.zeros(len(M), np.float32)
    test = np.zeros(len(Mt), np.float32)
    log(f'cross-encoder: {keep.sum()} / {len(M)} train candidates, {keep_t.sum()} / {len(Mt)} test candidates')
    for f in range(pe.n_folds):
        tr = np.where(keep & (folds != f))[0]
        te = np.where(keep & (folds == f))[0]
        log(f'fold {f}: train {len(tr)}, predict {len(te)}')
        p_te, p_test = train_cross_encoder(
            [A[i] for i in tr], [B[i] for i in tr], y[tr],
            [([A[i] for i in te], [B[i] for i in te]), (At, Bt)],
            model_name, epochs=epochs, lr=lr, bs=bs, max_len=max_len, seed=f, log=log)
        oof[te] = p_te
        test[np.where(keep_t)[0]] += p_test / pe.n_folds
    return oof, test
