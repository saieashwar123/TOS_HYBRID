"""Run one cross-validated experiment in its own process (keeps TensorFlow memory bounded).
Usage: python src/run_cv.py MODEL [--split grouped|random|orig] [--input corrected|original|pad] [--seeds 0 1 2] [--tag NAME]"""
import argparse, os, sys, json, time, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from tos_lib import load_dataset, build_volume, polar_features, relative_strain, metrics
from models import polar_lstm, polar_tcn, cnn_lstm, vit_lstm, cnn3d
from train import shift_aug
from experiments import cv_deep

ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--split', default='grouped')
ap.add_argument('--input', default='corrected'); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
ap.add_argument('--tag'); ap.add_argument('--data', default='data/Cardiac-Video-Sequence/2023-11-15-cine-myo-masks-and-TOS.npy')
a = ap.parse_args(); tag = a.tag or f'{a.model}_{a.split}_{a.input}'
masks, Y, G, _ = load_dataset(a.data)
if a.input == 'original':
    V = build_volume(masks, 'pad', scale=1 / 255.)
elif a.input == 'pad':
    V = build_volume(masks, 'pad')
else:
    V = build_volume(masks, 'resample')


class Fixed:
    def __init__(s, tr, te): s.tr, s.te = tr, te
    def split(s, *_): yield s.tr, s.te


if a.split == 'grouped':
    sp = GroupKFold(5)
elif a.split == 'random':
    sp = KFold(5, shuffle=True, random_state=0)
else:
    tr, te = train_test_split(np.arange(len(Y)), test_size=0.2, random_state=42); sp = Fixed(tr, te)

image = dict(aug=shift_aug, epochs=150, patience=25)
spec = {'polar_lstm': (polar_lstm, 'polar', {}), 'polar_tcn': (polar_tcn, 'polar', {}),
        'cnn_lstm': (cnn_lstm, 'img', image), 'vit_lstm': (vit_lstm, 'img', image),
        'vit_meanpool': (lambda m: vit_lstm(m, temporal='mean'), 'img', image),
        'cnn3d': (cnn3d, 'img3d', dict(epochs=150, patience=25))}
build, kind, kw = spec[a.model]
X = np.roll(relative_strain(polar_features(V)), 60, axis=1) if kind == 'polar' else (V[..., None] if kind == 'img3d' else V)
t = time.time()
P, hist, _ = cv_deep(build, X, Y, G, seeds=tuple(a.seeds), splitter=sp, **kw)
os.makedirs('outputs/runs', exist_ok=True)
np.savez_compressed(f'outputs/runs/{tag}.npz', P=P)
json.dump(hist, open(f'outputs/runs/{tag}_history.json', 'w'))
idx = sp.te if a.split == 'orig' else slice(None)
m = metrics(Y[idx], P[idx])
print(f'[{tag}] {time.time()-t:.0f} s | epochs/fold: {[len(h["loss"]) for h in hist]} | ' + ', '.join(f'{k}={v:.3f}' for k, v in m.items()), flush=True)
