"""Запустить на своём компьютере в папке проекта: соберёт оценки первой ступени в stage1_scores.npz."""
import pickle
import numpy as np
import genv3  # noqa: F401  (нужен для чтения c_train.pkl)

d = pickle.load(open('c_train.pkl', 'rb'))
oof = np.zeros(len(d['c']), dtype=np.float32)
fold = np.full(len(d['c']), -1, dtype=np.int8)
for i, (_, b) in enumerate(d['folds']):
    oof[b] = np.load(f'p_f{i}.npy')
    fold[b] = i
assert (fold >= 0).all()
np.savez_compressed('stage1_scores.npz', oof=oof, fold=fold,
                    val=np.load('p_val.npy'), test=np.load('p_testtr.npy'),
                    train_text=np.array([c.text for c in d['c']]))
print('Готово: stage1_scores.npz, кандидатов', len(oof))
