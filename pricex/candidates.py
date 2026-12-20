import re, json, collections

NUM_CORE = re.compile(r'(?<![\d])\d+(?:(?:[ \u00a0\u202f](?=\d{3}(?!\d)))\d{3}|[.,’\']\d+)*')
ESCAPE_RE = re.compile(r'\\u[0-9A-Fa-f]{4}')
COMPOUND_TAIL = re.compile(r'[ \u00a0]?(?:млн\.?|мил\.?|мл\.?|м|лям|миллион(?:а|ов)?)[ \u00a0]?\d+(?:[ \u00a0]?(?:т|тр|тыс\.?|тысяч|к|р|руб|₽))?', re.I)
WORD_HEAD = re.compile(r'(?<![А-Яа-яЁё])(?:миллион|мил+ион|лям|тысяч|тыс|мил)[ \u00a0]?\d+', re.I)

PLACEHOLDER_RE = re.compile(r'<([A-Z_]+)-#\d+>')

def clean_text(t, mask_placeholders=False):
    """Remove digits that are not part of the message: escaped emoji (\\uD83D...).
    Masking anonymisation placeholders (<PERSON_NAME-#0>) was tried and did not help
    (CV 0.847 -> 0.843, within noise), so it is off by default."""
    t = ESCAPE_RE.sub(' ', t)
    return PLACEHOLDER_RE.sub(r'<\1>', t) if mask_placeholders else t

UNIT_GENERIC = re.compile(
    r'(?:[ \u00a0\u202f]?(?:кк|к|k|т|тр|т\.?\s?р\.?|тыс\.?|тысяч[аиу]?|тыщ[иу]?|тыщ|млн\.?|мл\.?|мил\.?|'
    r'миллион(?:а|ов)?|мил+ион(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?|м|р\.?|руб\.?|рубл(?:ей|я|ь)|₽|\$|€|usd|евро|долл?ар(?:ов|а)?)){1,3}',
    re.I)

WORDNUM = [
 'один','одна','одну','одного','два','две','двух','пару','три','трех','трёх','четыре','четырех','пять','пятёрку','пятерку','пяти',
 'шесть','шести','семь','семи','восемь','восьми','девять','девяти','десять','десятку','десятка','одиннадцать','двенадцать','тринадцать',
 'четырнадцать','пятнадцать','шестнадцать','семнадцать','восемнадцать','девятнадцать','двадцать','двадцатку','тридцать','сорок',
 'пятьдесят','пятьсят','полтинник','шестьдесят','семьдесят','восемьдесят','девяносто','сто','сотку','сотня','сотни','двести','двестиписят',
 'триста','трехсот','трёхсот','четыреста','пятьсот','пятисот','шестьсот','семьсот','восемьсот','девятьсот','тысяча','тысячу','тысячи',
 'тысяч','тыщу','тыщи','косарь','косаря','миллион','миллиона','миллионов','мильон','милион','лям','ляма','лямов','лямон','лямчик','лимон',
 'лимона','полтора','полторы','полмиллиона','пол','единичку','пятихатку','штуку','штука','рублей','рубля','рубль','руб'
]
WORDNUM_CORE = set(WORDNUM) - {'рублей','рубля','рубль','руб','пол'}
WORD_RE = re.compile(r'[A-Za-zА-Яа-яЁё]+')

def suffix_shape(s):
    return re.sub(r'\d', '9', s.lower())

def learn_suffixes(targets):
    shapes = collections.Counter()
    for t in targets:
        if t == 'NONE':
            continue
        m = NUM_CORE.match(t)
        if m and m.start() == 0:
            shapes[suffix_shape(t[m.end():])] += 1
    return shapes

def _ext_endpoints(text, start, maxlen=28):
    """Possible end positions after `start`: every position where a token ends."""
    ends = []
    n = len(text)
    lim = min(n, start + maxlen)
    for e in range(start + 1, lim + 1):
        c_prev = text[e - 1]
        c_next = text[e] if e < n else ' '
        if c_prev.isspace():
            continue
        # token boundary: letter->non-letter, digit->non-digit, symbol
        if c_prev.isalpha() and c_next.isalpha():
            continue
        if c_prev.isdigit() and c_next.isdigit():
            continue
        ends.append(e)
    return ends

def gen_candidates(text, suffix_shapes):
    """Return list of (start, end, cand_text, core_end, kind)."""
    out = []
    seen = set()
    for m in NUM_CORE.finditer(text):
        s, ce = m.start(), m.end()
        cand_ends = [ce]
        for e in _ext_endpoints(text, ce):
            ext = text[ce:e]
            if '\n' in ext:
                break
            sh = suffix_shape(ext)
            if sh in suffix_shapes or UNIT_GENERIC.fullmatch(ext):
                cand_ends.append(e)
        mt = COMPOUND_TAIL.match(text, ce)
        if mt:
            cand_ends.append(mt.end())
        for e in cand_ends:
            key = (s, e)
            if key not in seen:
                seen.add(key)
                out.append((s, e, text[s:e], ce, 'num'))
    for m in WORD_HEAD.finditer(text):
        key = (m.start(), m.end())
        if key not in seen:
            seen.add(key)
            out.append((m.start(), m.end(), m.group(), m.end(), 'head'))
    # word numerals
    words = [(w.start(), w.end(), w.group().lower()) for w in WORD_RE.finditer(text)]
    i = 0
    while i < len(words):
        if words[i][2] in WORDNUM_CORE or (words[i][2] == 'пол' and i + 1 < len(words) and words[i+1][2] in WORDNUM_CORE):
            j = i
            while j + 1 < len(words) and words[j+1][2] in WORDNUM and text[words[j][1]:words[j+1][0]].strip() == '':
                j += 1
            for a in range(i, j + 1):
                if words[a][2] not in WORDNUM_CORE and words[a][2] != 'пол':
                    continue
                for b in range(a, j + 1):
                    s, e = words[a][0], words[b][1]
                    if (s, e) not in seen:
                        seen.add((s, e))
                        out.append((s, e, text[s:e], e, 'word'))
            i = j + 1
        else:
            i += 1
    return out
