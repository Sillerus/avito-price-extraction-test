import csv

import pandas as pd


def read_split(path):
    """Read a split keeping chat_id as string (e.g. '007' stays '007') and 'NONE' as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_answer(pred, test_df, path):
    out = pd.DataFrame({'chat_id': test_df.chat_id.values,
                        'target_price': [pred.get(c, 'NONE') or 'NONE' for c in test_df.chat_id]})
    out.to_csv(path, index=False, encoding='utf-8', quoting=csv.QUOTE_MINIMAL, lineterminator='\n')
    return out


def check_answer(path, test_df, pred=None):
    """Re-read the file the way the checker does and validate it."""
    with open(path, encoding='utf-8') as f:
        header = f.readline().strip()
    assert header == 'chat_id,target_price', header
    a = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(a) == len(test_df), (len(a), len(test_df))
    assert a.chat_id.is_unique
    assert set(a.chat_id) == set(test_df.chat_id)
    assert (a.target_price != '').all(), 'empty prediction'
    if pred is not None:
        for c, p in zip(a.chat_id, a.target_price):
            assert pred.get(c, 'NONE') == p, (c, p, pred.get(c))
    return {'rows': len(a), 'with_price': int((a.target_price != 'NONE').sum()),
            'by_vertical': a.merge(test_df[['chat_id', 'vertical']], on='chat_id')
                            .assign(has=lambda x: x.target_price != 'NONE')
                            .groupby('vertical').has.mean().round(3).to_dict()}
