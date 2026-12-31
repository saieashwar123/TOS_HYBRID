import os, numpy as np, tensorflow as tf, keras, time
from sklearn.model_selection import GroupShuffleSplit, GroupKFold


def shift_aug(x, max_shift=4):
    """Random in-plane translation of image volumes (B,H,W,T)."""
    dy, dx = np.random.randint(-max_shift, max_shift + 1, 2)
    return np.roll(np.roll(x, dy, 1), dx, 2)


def fit_predict(build, Xtr, ytr, Xte, groups_tr, seed=0, epochs=200, bs=8, lr=1e-3, loss='huber',
                aug=None, patience=30, verbose=0):
    keras.utils.set_random_seed(seed)
    epochs = int(os.environ.get('SMOKE_EPOCHS', epochs))  # smoke-test hook; unset for real runs
    gss = GroupShuffleSplit(1, test_size=0.15, random_state=seed)
    itr, iva = next(gss.split(Xtr, ytr, groups_tr))
    model = build(ytr[itr].mean(0))
    lossf = keras.losses.Huber(delta=5.0) if loss == 'huber' else loss
    model.compile(keras.optimizers.AdamW(lr, weight_decay=1e-4), lossf, metrics=['mae'])
    cb = [keras.callbacks.EarlyStopping('val_mae', patience=patience, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau('val_mae', factor=0.5, patience=12, min_lr=1e-5)]
    if aug is None:
        h = model.fit(Xtr[itr], ytr[itr], validation_data=(Xtr[iva], ytr[iva]), epochs=epochs,
                      batch_size=bs, callbacks=cb, verbose=verbose)
    else:
        def gen():
            while True:
                idx = np.random.permutation(itr)
                for k in range(0, len(idx), bs):
                    b = idx[k:k + bs]; yield aug(Xtr[b]), ytr[b]
        steps = int(np.ceil(len(itr) / bs))
        h = model.fit(gen(), steps_per_epoch=steps, validation_data=(Xtr[iva], ytr[iva]), epochs=epochs,
                      callbacks=cb, verbose=verbose)
    pred = model.predict(Xte, batch_size=8, verbose=0)
    return pred, h.history, model


def grouped_cv(build, X, Y, G, n_splits=5, seeds=(0,), **kw):
    P = np.zeros((len(seeds),) + Y.shape, np.float32); hist = []; t = time.time()
    for f, (tr, te) in enumerate(GroupKFold(n_splits).split(X, Y, G)):
        for si, s in enumerate(seeds):
            p, h, _ = fit_predict(build, X[tr], Y[tr], X[te], G[tr], seed=s + 100 * f, **kw)
            P[si, te] = p; hist.append(h)
    return P.mean(0), P, hist, time.time() - t
