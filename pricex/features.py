import re, json, math, collections
import numpy as np
from .candidates import gen_candidates, clean_text, NUM_CORE, learn_suffixes

TOK_RE = re.compile(r'\d+|[A-Za-zА-Яа-яЁё]+|[^\sA-Za-zА-Яа-яЁё\d]')
K_RE = re.compile(r'(?:^|[^а-яa-z])(к|k|кк|т|тр|т\.?\s?р|тыс|тысяч[аиу]?|тыщ[иу]?|тысч|тыч)(?:[^а-яa-z]|$)', re.I)
M_RE = re.compile(r'(млн|мил|мл|м|лям|лимон|миллион)', re.I)
CUR_RE = re.compile(r'(₽|\$|€|руб|рубл|(?:^|[^а-я])р(?:[^а-я]|$)|рэ|евро|долл)', re.I)

WORDVAL = {
 'один':1,'одна':1,'одну':1,'одного':1,'единичку':1,'два':2,'две':2,'двух':2,'пару':2,'три':3,'трех':3,'трёх':3,'четыре':4,'четырех':4,
 'пять':5,'пяти':5,'пятёрку':5,'пятерку':5,'шесть':6,'шести':6,'семь':7,'семи':7,'восемь':8,'восьми':8,'девять':9,'девяти':9,
 'десять':10,'десятку':10,'десятка':10,'одиннадцать':11,'двенадцать':12,'тринадцать':13,'четырнадцать':14,'пятнадцать':15,
 'шестнадцать':16,'семнадцать':17,'восемнадцать':18,'девятнадцать':19,'двадцать':20,'двадцатку':20,'тридцать':30,'сорок':40,
 'пятьдесят':50,'пятьсят':50,'полтинник':50,'шестьдесят':60,'семьдесят':70,'восемьдесят':80,'девяносто':90,'сто':100,'сотку':100,
 'сотня':100,'сотни':100,'двести':200,'двестиписят':250,'триста':300,'трехсот':300,'трёхсот':300,'четыреста':400,'пятьсот':500,
 'пятисот':500,'пятихатку':500,'шестьсот':600,'семьсот':700,'восемьсот':800,'девятьсот':900,'полтора':1.5,'полторы':1.5,
}
WORDMULT = {'тысяча':1e3,'тысячу':1e3,'тысячи':1e3,'тысяч':1e3,'тыщу':1e3,'тыщи':1e3,'косарь':1e3,'косаря':1e3,'штуку':1e3,'штука':1e3,
 'миллион':1e6,'миллиона':1e6,'миллионов':1e6,'мильон':1e6,'милион':1e6,'лям':1e6,'ляма':1e6,'лямов':1e6,'лямон':1e6,'лямчик':1e6,
 'лимон':1e6,'лимона':1e6,'полмиллиона':5e5}

def parse_core(core):
    c = core.replace('\u00a0', ' ').replace('\u202f', ' ').replace('’', "'")
    c = c.replace(' ', '')
    parts = re.split(r"[.,']", c)
    if len(parts) == 1:
        return float(parts[0]), 0
    tails = parts[1:]
    if all(len(p) == 3 for p in tails) and (len(tails) >= 2 or c[len(parts[0])] in ".'" or len(parts[0]) <= 3):
        return float(''.join(parts)), 1  # thousand separators
    # decimal: first separator as decimal point
    try:
        return float(parts[0] + '.' + ''.join(tails)), 2
    except ValueError:
        return float(parts[0]), 3

def parse_value(text, kind):
    """returns (value, explicit_mult, has_currency)"""
    low = text.lower()
    if kind == 'word':
        total, cur = 0.0, 0.0
        mult_seen = 0
        for w in re.findall(r'[а-яё]+', low):
            if w in WORDVAL:
                cur += WORDVAL[w]
            elif w in WORDMULT:
                total += (cur if cur else 1) * WORDMULT[w]; cur = 0; mult_seen = 1
        v = total + cur
        if total >= 1e6 and 0 < cur < 1000:
            v = total + cur * 1e3
        return (v if v else 1.0), mult_seen, int(bool(CUR_RE.search(low)))
    if kind == 'head':
        m = NUM_CORE.search(text)
        n, _ = parse_core(m.group())
        base = 1e6 if M_RE.match(low) else 1e3
        if base == 1e6:
            return base + n * (1e3 if n < 1000 else 1), 1, 0
        return n * 1e3, 1, 0
    m = NUM_CORE.match(text)
    n, _ = parse_core(m.group())
    ext = low[m.end():]
    mult = 1
    if ext.strip():
        mm = re.match(r'\s*(млн|мил|мл|м|лям|лимон|миллион)', ext)
        kk = re.match(r'\s*(кк)', ext)
        k1 = re.match(r'\s*(к|k|т|тр|тыс|тысяч|тыщ|тысч|тыч|тис)', ext)
        if kk: mult = 1e6
        elif mm: mult = 1e6
        elif k1: mult = 1e3
        tail = re.search(r'\d+', ext)
        if mult == 1e6 and tail:
            t = float(tail.group())
            return n * 1e6 + (t * 1e3 if t < 1000 else t), 1, int(bool(CUR_RE.search(ext)))
    return n * mult, int(mult > 1), int(bool(CUR_RE.search(ext)))

def toks(s):
    return [re.sub(r'\d+', '0', t.lower()) for t in TOK_RE.findall(s)]

RANGE_L = re.compile(r'\d\s?[-–—]\s?$')
RANGE_R = re.compile(r'^\s?[-–—]\s?\d')
NEG_R = re.compile(r'^\s*[,.]?\s*(не|нет|никак)\b', re.I)
OTHER_L = re.compile(r'(нашл[аи]?|нашел|нашёл|предлагают|брал[аи]?|купил[аи]?|стоит|стоил[аи]?|продают|видел[аи]?)\s+(\S+\s+){0,2}$')

VERTS = {'Goods': 0, 'Transport': 1, 'Realty': 2, 'Services': 3}

def dialog_numbers(msgs, suffix_shapes):
    """All candidates in all messages with parsed values."""
    res = []
    for mi, m in enumerate(msgs):
        t = m['clean']
        for (s, e, ct, ce, kind) in gen_candidates(t, suffix_shapes):
            try:
                v, em, cur = parse_value(ct, kind)
            except Exception:
                continue
            res.append(dict(mi=mi, side=m['side'], s=s, e=e, text=ct, ce=ce, kind=kind, v=v, em=em, cur=cur))
    return res

def build_dialog(row, suffix_shapes):
    msgs = json.loads(row['payload'])
    for m in msgs:
        m['clean'] = clean_text(m.get('text') or '')
    allc = dialog_numbers(msgs, suffix_shapes)
    return msgs, allc

Cand = collections.namedtuple('Cand', 'di chat_id vertical text label vn mi s e')

DENSE_NAMES = [
    'vertical', 'kind', 'n_msgs', 'n_buyer_msgs', 'msg_idx', 'msg_idx_from_end', 'buyer_msg_rank', 'buyer_msg_rank_from_end',
    'is_first_buyer_msg', 'is_last_buyer_msg', 'rel_pos_in_msg', 'msg_len', 'n_cands_in_msg', 'n_cores_in_dialog', 'n_cands_in_dialog',
    'n_cores_in_msg', 'core_idx_in_msg', 'core_idx_from_end', 'cand_len', 'suffix_len', 'has_suffix', 'variant_idx', 'n_variants',
    'is_longest_variant', 'explicit_mult', 'has_currency', 'ends_with_dot', 'has_inner_space', 'log_raw_value', 'log_norm_value',
    'scale_power', 'dist_to_dialog_scale', 'year_like', 'n_digits', 'time_like', 'percent_like', 'is_fractional', 'value_rank_desc',
    'is_max_value', 'n_distinct_values', 'ratio_to_max_buyer', 'ratio_to_max_seller', 'value_said_by_seller', 'seller_has_numbers',
    'same_text_count', 'has_prev_seller_msg', 'has_next_seller_msg', 'msg_ends_with_q', 'msg_is_mostly_price', 'range_upper',
    'range_lower', 'seller_said_before', 'seller_said_after', 'prev_seller_has_digit', 'prev_seller_has_q', 'min_logdist_to_seller',
    'ratio_to_last_seller_price', 'negation_right', 'other_price_left',
]

def featurize(df, suffix_shapes):
    """One row per candidate span in buyer messages.
    Returns dense matrix, list of sparse token-features, list of Cand meta."""
    rows_dense, rows_sparse, meta = [], [], []
    for di, row in enumerate(df.to_dict('records')):
        msgs, allc = build_dialog(row, suffix_shapes)
        n_msgs = len(msgs)
        buyer_idx = [i for i, m in enumerate(msgs) if not m['side']]
        brank = {mi: r for r, mi in enumerate(buyer_idx)}
        nb = len(buyer_idx)
        bc = [c for c in allc if not c['side']]
        sc = [c for c in allc if c['side']]
        # reference magnitude
        bigs = [c['v'] for c in allc if c['v'] >= 1000 or c['em']]
        bigs = [b for b in bigs if 0 < b < 1e10]
        R = float(np.median(np.log10(bigs))) if bigs else None
        def vnorm(c):
            v = c['v']
            if v <= 0: return v, 0
            if c['em'] or R is None or v >= 1000:
                return v, 0
            best = (abs(math.log10(v) - R), 0)
            for k in (3, 6):
                d = abs(math.log10(v) + k - R)
                if d < best[0]: best = (d, k)
            return v * 10 ** best[1], best[1]
        for c in allc:
            c['vn'], c['k'] = vnorm(c)
        bvn = sorted(set(round(c['vn'], 4) for c in bc if c['vn'] > 0), reverse=True)
        max_b = max([c['vn'] for c in bc] + [0])
        max_s = max([c['vn'] for c in sc if c['vn'] < 1e10] + [0])
        s_vals = set(round(c['vn'], 4) for c in sc)
        text_counts = collections.Counter(c['text'] for c in bc)
        # variants per core
        core_groups = collections.defaultdict(list)
        for c in bc:
            core_groups[(c['mi'], c['s'])].append(c)
        msg_cands = collections.Counter(c['mi'] for c in bc)
        msg_cores = collections.defaultdict(list)
        for (mi, s) in core_groups:
            msg_cores[mi].append(s)
        tgt = row.get('target', None)
        sc_valid = [x for x in sc if 0 < x['vn'] < 1e10]
        last_s_before = {}
        cur = None
        for mi2 in range(n_msgs):
            last_s_before[mi2] = cur
            vals = [x['vn'] for x in sc if x['mi'] == mi2 and 0 < x['vn'] < 1e10]
            if vals: cur = max(vals)
        buyer_all = set()
        for mi2 in buyer_idx:
            buyer_all.update(toks(msgs[mi2]['clean'])[:60])
        for c in bc:
            mi = c['mi']; t = msgs[mi]['clean']
            grp = sorted(core_groups[(mi, c['s'])], key=lambda x: x['e'])
            var_idx = [g['e'] for g in grp].index(c['e'])
            cores_sorted = sorted(msg_cores[mi])
            core_idx = cores_sorted.index(c['s'])
            ext = t[c['ce']:c['e']]
            before = t[max(0, c['s'] - 1):c['s']]
            after = t[c['e']:c['e'] + 1]
            after2 = t[c['e']:c['e'] + 3]
            vn = c['vn']
            lv = math.log10(vn) if vn > 0 else -1
            rank = bvn.index(round(vn, 4)) if round(vn, 4) in bvn else -1
            prev_s = next((msgs[j] for j in range(mi - 1, -1, -1) if msgs[j]['side']), None)
            next_s = next((msgs[j] for j in range(mi + 1, n_msgs) if msgs[j]['side']), None)
            digits_only = re.sub(r'\D', '', c['text'])
            dense = [
                VERTS.get(row['vertical'], -1),
                {'num': 0, 'word': 1, 'head': 2}[c['kind']],
                n_msgs, nb, mi, n_msgs - 1 - mi, brank[mi], nb - 1 - brank[mi],
                int(mi == buyer_idx[0]), int(mi == buyer_idx[-1]),
                c['s'] / max(1, len(t)), len(t), msg_cands[mi], len(core_groups), len(bc),
                len(msg_cores[mi]), core_idx, len(msg_cores[mi]) - 1 - core_idx,
                len(c['text']), len(ext), int(ext.strip() != ''), var_idx, len(grp), int(var_idx == len(grp) - 1),
                c['em'], c['cur'], int(c['text'].endswith('.')), int(' ' in c['text'] or '\u00a0' in c['text']),
                math.log10(c['v']) if c['v'] > 0 else -1, lv, c['k'],
                (abs(lv - R) if (R is not None and vn > 0) else -1),
                int(1900 <= c['v'] <= 2035 and not c['em'] and c['kind'] == 'num' and len(digits_only) == 4),
                len(digits_only), int(':' in after or ':' in before), int('%' in after2),
                int(c['v'] != int(c['v'])),
                rank, int(rank == 0), len(bvn),
                (vn / max_b if max_b > 0 else -1), (vn / max_s if max_s > 0 else -1),
                int(round(vn, 4) in s_vals), int(max_s > 0),
                text_counts[c['text']],
                int(bool(prev_s)), int(bool(next_s)),
                int(msgs[mi]['clean'].strip().endswith('?')),
                int(bool(re.fullmatch(r'\s*\D{0,4}' + re.escape(c['text']) + r'\s*\??\s*', t))),
                int(bool(RANGE_L.search(t[:c['s']]))), int(bool(RANGE_R.match(t[c['e']:]))),
                int(any(abs(x['vn'] - vn) <= 1e-6 * max(1, vn) and x['mi'] < mi for x in sc)),
                int(any(abs(x['vn'] - vn) <= 1e-6 * max(1, vn) and x['mi'] > mi for x in sc)),
                int(prev_s is not None and bool(re.search(r'\d', prev_s['clean']))),
                int(prev_s is not None and '?' in prev_s['clean']),
                (min(abs(math.log10(vn / x['vn'])) for x in sc_valid) if (sc_valid and vn > 0) else -1),
                (vn / last_s_before[mi] if (vn > 0 and last_s_before.get(mi)) else -1),
                int(bool(NEG_R.match(t[c['e']:]))),
                int(bool(OTHER_L.search(t[:c['s']].lower()))),
            ]
            sp = []
            lt = toks(t[:c['s']])[-4:]
            rt = toks(t[c['e']:])[:4]
            for i, w in enumerate(reversed(lt)):
                sp.append(f'L{i}_{w}')
                sp.append(f'L_{w}')
            for i, w in enumerate(rt):
                sp.append(f'R{i}_{w}')
                sp.append(f'R_{w}')
            for w in set(toks(t)):
                sp.append(f'M_{w}')
            if prev_s:
                for w in set(toks(prev_s['clean'])[:40]):
                    sp.append(f'P_{w}')
            if next_s:
                for w in set(toks(next_s['clean'])[:40]):
                    sp.append(f'N_{w}')
            pb = next((msgs[j] for j in range(mi - 1, -1, -1) if not msgs[j]['side']), None)
            nb_ = next((msgs[j] for j in range(mi + 1, n_msgs) if not msgs[j]['side']), None)
            if pb:
                for w in set(toks(pb['clean'])[:25]): sp.append(f'PB_{w}')
            if nb_:
                for w in set(toks(nb_['clean'])[:25]): sp.append(f'NB_{w}')
            for w in buyer_all: sp.append(f'D_{w}')
            sp.append('X_' + re.sub(r'\d', '9', ext.lower()))
            sp.append('B_' + (before if before and not before.isalnum() else ('a' if before.isalpha() else ('d' if before.isdigit() else '^'))))
            sp.append('A_' + (after if after and not after.isalnum() else ('a' if after.isalpha() else ('d' if after.isdigit() else '$'))))
            sp.append('S_' + re.sub(r'\d+', '9', c['text'].lower()))
            sp.append('V_' + row['vertical'])
            sp.append('VR0_' + row['vertical'] + '_' + (rt[0] if rt else '$'))
            sp.append('VL0_' + row['vertical'] + '_' + (lt[-1] if lt else '^'))
            rows_dense.append(dense)
            rows_sparse.append(sp)
            lab = int(tgt is not None and c['text'] == tgt)
            meta.append(Cand(di, row['chat_id'], row['vertical'], c['text'], lab, vn, mi, c['s'], c['e']))
    return np.array(rows_dense, dtype=np.float32), rows_sparse, meta
