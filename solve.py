"""Build answer.csv.

    python solve.py --data_dir data --out answer.csv            # train on train+val, predict test
    python solve.py --data_dir data --out answer.csv --validate # + honest check: fit on train, score val
"""
import argparse
import os

import pandas as pd

from pricex import PriceExtractor, macro_f1, read_split, write_answer, check_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--out', default='answer.csv')
    ap.add_argument('--validate', action='store_true', help='fit on train, report macro-F1 on val first')
    ap.add_argument('--no_lr', action='store_true')
    args = ap.parse_args()

    train = read_split(os.path.join(args.data_dir, 'train.csv'))
    val = read_split(os.path.join(args.data_dir, 'val.csv'))
    test = read_split(os.path.join(args.data_dir, 'test.csv'))

    if args.validate:
        pe = PriceExtractor(use_lr=not args.no_lr).fit(train)
        print('VAL macro-F1 (fit on train, thresholds from train OOF):', macro_f1(val, pe.predict(val)))

    full = pd.concat([train, val], ignore_index=True)
    pe = PriceExtractor(use_lr=not args.no_lr).fit(full)
    print('5-fold OOF macro-F1 on train+val:', pe.cv_score)
    pred = pe.predict(test)
    write_answer(pred, test, args.out)
    print('answer check:', check_answer(args.out, test, pred))


if __name__ == '__main__':
    main()
