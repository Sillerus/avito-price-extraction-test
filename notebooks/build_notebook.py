"""Generates notebooks/avito_price_extraction.ipynb (run from the repo root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Максимальная цена покупателя из диалога (Авито)

**Задача.** По переписке покупателя и продавца найти максимальную цену, которую покупатель сам предложил
или назвал приемлемой, и вернуть её **ровно так, как она написана** (`13 тысяч`, `12,5к`), либо `NONE`.
Метрика — макро-F1 по четырём вертикалям с посимвольным совпадением.

**Подход: генерация кандидатов + ранжирование.**
1. В 99.7% диалогов с ценой эталон — дословная подстрока реплики **покупателя**. Поэтому задача сводится
   к выбору одного фрагмента из реплик покупателя (или `NONE`).
2. Регулярками достаём все «ценоподобные» фрагменты: число с разделителями разрядов + все варианты хвоста
   (`к`, ` тыс`, `т.р.`, ` млн`, `₽`, ` рублей` …), числа словами (`полтора`, `сотку`, `миллион двести`),
   составные `2 млн 400`. Варианты хвоста берём из разметки train, поэтому модель сама учится, где
   эталон обрывает цену. Покрытие эталона кандидатами — 98.8% на val.
3. **Стадия 1:** LightGBM и логистическая регрессия оценивают каждый кандидат по ~60 числовым признакам
   (позиция в диалоге, значение и его масштаб, сравнение с ценами продавца, диапазон `10-12к`, отрицание
   справа, «нашёл за …») и мешку слов контекста (слова слева/справа, реплика, соседние реплики).
4. **Стадия 2:** LightGBM поверх out-of-fold скоров стадии 1 по *остальным* кандидатам диалога: есть ли
   вероятная цена выше? позже? повторяется ли значение? Это ловит «если назвал несколько цен — берём самую
   высокую» и поправки вида «ошибся, хотел 850».
5. Для каждого диалога берём лучший кандидат; если его скор ниже порога вертикали — `NONE`. Пороги
   подбираются по out-of-fold предсказаниям (кривая F1 слегка сглажена, чтобы не переобучиться на «Услугах»).
6. (Опционально, GPU) BERT cross-encoder оценивает кандидата в контексте диалога; его OOF-скор
   добавляется признаком во вторую стадию — раздел 7.

Ноутбук работает и в Colab, и локально из корня репозитория. Время на CPU — около 20 минут.
""")

md("## 1. Окружение")
code(r"""
import os, sys
IN_COLAB = 'google.colab' in sys.modules
REPO_URL = 'https://github.com/Sillerus/avito-price-extraction-test.git'  # адрес репозитория с кодом

if IN_COLAB and not os.path.exists('pricex'):
    if not os.path.exists('repo'):
        !git clone -q {REPO_URL} repo
    %cd repo
    !pip -q install -r requirements.txt
elif not os.path.exists('pricex') and os.path.exists('../pricex'):
    os.chdir('..')  # запуск из папки notebooks/
sys.path.insert(0, os.getcwd())
""")

md("""
## 2. Данные
Два способа: перетащить `train.csv`, `val.csv`, `test.csv` в панель «Файлы» Colab или указать в `DATA_URL`
ссылку на zip с ними. Сами переписки в репозиторий не входят.
""")
code(r"""
import json, re, shutil
import numpy as np, pandas as pd

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

# Вариант 1: перетащите train.csv, val.csv, test.csv в панель «Файлы» Colab (они попадут в /content).
for s in ['train', 'val', 'test']:
    if not os.path.exists(f'{DATA_DIR}/{s}.csv') and os.path.exists(f'/content/{s}.csv'):
        shutil.copy(f'/content/{s}.csv', DATA_DIR)

# Вариант 2: скачать zip с csv по ссылке (например, из GitHub Releases).
DATA_URL = ''
if DATA_URL and not os.path.exists(f'{DATA_DIR}/test.csv'):
    !wget -q -O data.zip "{DATA_URL}" && unzip -oqj data.zip '*.csv' -d {DATA_DIR}

from pricex import read_split
train, val, test = (read_split(f'{DATA_DIR}/{s}.csv') for s in ['train', 'val', 'test'])
for name, d in [('train', train), ('val', val), ('test', test)]:
    print(f'{name:5s}', d.shape, d.vertical.value_counts().to_dict())
pd.DataFrame({n: d.groupby('vertical').target.apply(lambda t: (t != 'NONE').mean()).round(3)
              for n, d in [('train', train), ('val', val)]}).rename_axis('доля диалогов с ценой')
""")

md("## 3. Что из себя представляет ответ")
code(r"""
lab = pd.concat([train, val], ignore_index=True)
pos = lab[lab.target != 'NONE']
in_buyer = in_seller = 0
for p, t in zip(pos.payload, pos.target):
    msgs = json.loads(p)
    in_buyer += any(t in m['text'] for m in msgs if not m['side'])
    in_seller += any(t in m['text'] for m in msgs if m['side'])
print(f'эталон — подстрока реплики покупателя: {in_buyer / len(pos):.4f}, продавца: {in_seller / len(pos):.4f}')
shape = pos.target.map(lambda t: re.sub(r'\d+', '9', t))
print('самые частые «формы» ответа (цифры заменены на 9):')
print(shape.value_counts().head(25).to_dict())
""")

md("""
Выводы: ответ почти всегда — фрагмент реплики покупателя; форм записи много (`9.9`, `9к`, `9 тыс`, `9\\xa09\\xa0₽`,
`9т.р.` …), и хвост то включается, то нет. Поэтому вместо «нормализации» цены выбираем готовый фрагмент текста.
""")

md("## 4. Кандидаты")
code(r"""
from pricex import gen_candidates, learn_suffixes, clean_text

suffixes = learn_suffixes(train.target)
example = [{'side': False, 'text': 'За 12 тысяч заберу.'},
           {'side': True, 'text': 'Могу за 14.'},
           {'side': False, 'text': 'Ну максимум 13 тысяч.'}]   # пример из условия
for m in example:
    if not m['side']:
        print(m['text'], '->', [c[2] for c in gen_candidates(clean_text(m['text']), suffixes)])

def recall(df):
    hit = n = 0
    for p, t in zip(df.payload, df.target):
        if t == 'NONE':
            continue
        n += 1
        hit += t in {c[2] for m in json.loads(p) if not m['side']
                     for c in gen_candidates(clean_text(m['text']), suffixes)}
    return hit / n
print(f'покрытие эталона кандидатами: train {recall(train):.4f}, val {recall(val):.4f}')
""")

md("""
## 5. Честная проверка: обучение на train, оценка на val
Пороги `NONE` подбираются только по out-of-fold предсказаниям на train, val в подборе не участвует.
""")
code(r"""
from pricex import PriceExtractor, macro_f1, best_per_dialog, apply_thresholds

pe = PriceExtractor().fit(train)
M_val, s_val = pe.predict_scores(val)
best_val = best_per_dialog(M_val, s_val)
pred_val = apply_thresholds(best_val, pe.thresholds, val.chat_id)
score, per_vert = macro_f1(val, pred_val)
print(f'VAL macro-F1 = {score:.4f}', {k: round(v, 4) for k, v in per_vert.items()})
""")

md("""
### Разбор ошибок на val
Типы: `FP` — вернули цену, а в эталоне `NONE`; `FN` — пропустили цену; `FORMAT` — те же цифры, но другой
фрагмент (`3млн` vs `3млн.`); `WRONG` — выбрали не ту цену.
""")
code(r"""
def error_type(p, t):
    if p == t: return 'OK'
    if t == 'NONE': return 'FP'
    if p == 'NONE': return 'FN'
    return 'FORMAT' if re.sub(r'\D', '', p) == re.sub(r'\D', '', t) else 'WRONG'

val_err = val.assign(pred=val.chat_id.map(pred_val))
val_err['err'] = [error_type(p, t) for p, t in zip(val_err.pred, val_err.target)]
pd.crosstab(val_err.vertical, val_err.err)
""")
code(r"""
def show(chat_id, n=5, width=100):
    r = val_err.set_index('chat_id').loc[chat_id]
    print(f'[{r.vertical}] эталон={r.target!r} предсказание={r.pred!r}')
    for m in json.loads(r.payload)[:n]:
        print('   ', 'Продавец: ' if m['side'] else 'Покупатель:', m['text'][:width].replace('\n', ' '))

for cid in val_err[val_err.err == 'WRONG'].chat_id.head(2):
    show(cid); print()
""")

md("""
Что подсказали ошибки по ходу работы (подробнее — в README):
* **Цифры внутри экранированных эмодзи.** Первая версия генератора теряла эталон `200` в реплике
  `Добрый день\\uD83C\\uDF38 200 заберу`: `38 200` склеивалось в одно число. Маскирование `\\uXXXX` вместе
  с разбором составных чисел (`2 млн 400`) подняло покрытие кандидатов на val с 98.2% до 98.8%.
* **«Самая высокая из названных».** Одностадийная модель выбирала `4000` в «За 4000 не готов купить… За 3000
  приобрёл бы» и `1500` в «…за 1500 возьму … Давайте 1600 и по рукам». Каждый кандидат оценивался отдельно,
  без знания о соседях. Отсюда признаки отрицания справа, «эту сумму уже называл продавец» и вторая
  стадия со скорами соседних кандидатов (в финальной конфигурации OOF 0.842 → 0.847).
* Самая слабая вертикаль — «Услуги» (F1 ≈ 0.67): покупатель часто цитирует чужие цены («нашла за 1500»)
  или сам что-то продаёт сервису. Признаков из мешка слов тут не хватает — это мотивация для BERT в разделе 7.
""")

md("## 6. Финальная модель: train + val → test")
code(r"""
full = pd.concat([train, val], ignore_index=True)
pe_full = PriceExtractor().fit(full)
print('5-fold OOF macro-F1 на train+val:', round(pe_full.cv_score[0], 4),
      {k: round(v, 4) for k, v in pe_full.cv_score[1].items()})
print('пороги:', pe_full.thresholds)

from pricex import write_answer, check_answer
test_cands = pe_full.candidates(test)
pred_test = pe_full.predict(test, cands=test_cands)
write_answer(pred_test, test, 'answer.csv')
print(check_answer('answer.csv', test, pred_test))
pd.read_csv('answer.csv', dtype=str, keep_default_na=False).head()
""")

md("""
## 7. (Опционально, GPU) BERT cross-encoder как дополнительный признак
Для каждого кандидата (кроме явно отброшенных стадией 1) модель видит реплику с отмеченной ценой `[[…]]`
и окно диалога вокруг. Обучаем на тех же 5 фолдах, OOF-скоры идут во вторую стадию, тестовые скоры
усредняются по фолдам. Решение о замене `answer.csv` принимаем по OOF макро-F1 на тех же фолдах.

На T4: `rubert-base-cased-conversational` — около 30 минут, `cointegrated/rubert-tiny2` — около 5 минут.
Включите `RUN_BERT = True` и выберите среду выполнения с GPU.
""")
code(r"""
RUN_BERT = False
BERT_MODEL = 'DeepPavlov/rubert-base-cased-conversational'   # или 'cointegrated/rubert-tiny2'

if RUN_BERT:
    !pip -q install transformers
    from pricex.transformer import cross_encoder_scores
    base_cv = pe_full.cv_score[0]
    oof_bert, test_bert = cross_encoder_scores(pe_full, test, test_cands, model_name=BERT_MODEL,
                                               epochs=2, lr=3e-5, bs=32, max_len=256)
    pe_full.fit_stage2({'bert': oof_bert})
    print(f'OOF macro-F1: без BERT {base_cv:.4f} -> с BERT {pe_full.cv_score[0]:.4f}')
    pred_bert = pe_full.predict(test, extra={'bert': test_bert}, cands=test_cands)
    write_answer(pred_bert, test, 'answer_bert.csv')
    print(check_answer('answer_bert.csv', test, pred_bert))
""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}, 'accelerator': 'GPU',
                  'colab': {'provenance': []}}
nbf.write(nb, 'notebooks/avito_price_extraction.ipynb')
print('written')
