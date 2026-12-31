"""Keras models for ToS regression (TensorFlow 2.20 / Keras 3)."""
import numpy as np, tensorflow as tf, keras
from keras import layers

N_OUT = 126


def _head(x, y_mean, dropout=0.3):
    x = layers.Dropout(dropout)(x)
    return layers.Dense(N_OUT, kernel_initializer=keras.initializers.RandomNormal(stddev=1e-3),
                        bias_initializer=keras.initializers.Constant(y_mean), name='tos')(x)


class CircularPad1D(layers.Layer):
    def __init__(self, p, **kw):
        super().__init__(**kw); self.p = p
    def call(self, x):
        return tf.concat([x[:, -self.p:], x, x[:, :self.p]], axis=1)
    def get_config(self):
        return {**super().get_config(), 'p': self.p}


def polar_tcn(y_mean, n_sect=126, T=25, ch=2, width=32):
    """Sector-wise model: circular convolutions over the 126 sectors, time x mechanics as channels."""
    inp = keras.Input((n_sect, T, ch))
    x = layers.Reshape((n_sect, T * ch))(inp)
    for d in (1, 2, 4, 8):
        h = CircularPad1D(2 * d)(x)
        h = layers.Conv1D(width, 5, dilation_rate=d, activation='gelu')(h)
        x = h if x.shape[-1] != width else layers.Add()([x, h])
        x = layers.LayerNormalization()(x)
    g = layers.GlobalAveragePooling1D()(x)
    g = layers.RepeatVector(n_sect)(layers.Dense(width, activation='gelu')(g))
    x = layers.Concatenate()([x, g])
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(1, 1, kernel_initializer=keras.initializers.RandomNormal(stddev=1e-3))(x)
    out = layers.Add(name='tos')([layers.Flatten()(x), keras.ops.convert_to_tensor(y_mean[None].astype('float32'))])
    return keras.Model(inp, out, name='PolarTCN')


def polar_lstm(y_mean, n_sect=126, T=25, ch=2):
    """Temporal model on regional mechanics: per-frame sector profile -> LSTM -> curve."""
    inp = keras.Input((n_sect, T, ch))
    x = layers.Permute((2, 1, 3))(inp)                         # (T,S,ch)
    x = layers.Reshape((T, n_sect * ch))(x)
    x = layers.TimeDistributed(layers.Dense(64, activation='gelu'))(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.LSTM(64)(x)
    return keras.Model(inp, _head(x, y_mean), name='PolarLSTM')


def frame_cnn(H=80):
    inp = keras.Input((H, H, 1)); x = inp
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    return keras.Model(inp, layers.GlobalAveragePooling2D()(x), name='frame_cnn')


def cnn_lstm(y_mean, T=25, H=80):
    inp = keras.Input((H, H, T))
    x = layers.Permute((3, 1, 2))(inp); x = layers.Reshape((T, H, H, 1))(x)
    x = layers.TimeDistributed(frame_cnn(H))(x)
    x = layers.LSTM(64)(x)
    return keras.Model(inp, _head(x, y_mean), name='CNN_LSTM')


class AddPosition(layers.Layer):
    """Learnable 1-D positional embedding added to the patch tokens."""
    def __init__(self, n_tokens, dim, **kw):
        super().__init__(**kw); self.n_tokens, self.dim = n_tokens, dim
        self.pos = self.add_weight(shape=(1, n_tokens, dim), initializer='random_normal', name='pos')
    def call(self, x):
        return x + self.pos
    def get_config(self):
        return {**super().get_config(), 'n_tokens': self.n_tokens, 'dim': self.dim}


def vit_encoder(H=80, patch=10, dim=64, depth=2, heads=4):
    inp = keras.Input((H, H, 1))
    n = (H // patch) ** 2
    x = layers.Conv2D(dim, patch, strides=patch)(inp)          # linear projection of flattened patches
    x = layers.Reshape((n, dim))(x)
    x = AddPosition(n, dim)(x)
    for _ in range(depth):
        h = layers.LayerNormalization()(x)
        h = layers.MultiHeadAttention(heads, dim // heads, dropout=0.1)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization()(x)
        h = layers.Dense(dim * 2, activation='gelu')(h); h = layers.Dense(dim)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization()(x)
    return keras.Model(inp, layers.GlobalAveragePooling1D()(x), name='vit_encoder')


def vit_lstm(y_mean, T=25, H=80, temporal='lstm'):
    """Hybrid ViT (per-frame patch transformer) + temporal LSTM, trained from scratch on 0/1 masks."""
    inp = keras.Input((H, H, T))
    x = layers.Permute((3, 1, 2))(inp); x = layers.Reshape((T, H, H, 1))(x)
    x = layers.TimeDistributed(vit_encoder(H))(x)
    if temporal == 'lstm':
        x = layers.LSTM(64)(x)
    else:  # ablation: temporal average pooling (ViT+Dense analogue)
        x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inp, _head(x, y_mean), name=f'ViT_{temporal}')


def cnn3d(y_mean, T=25, H=80):
    inp = keras.Input((H, H, T, 1)); x = inp
    for f in (16, 32, 64):
        x = layers.Conv3D(f, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool3D((2, 2, 1) if f == 16 else 2)(x)
    x = layers.GlobalAveragePooling3D()(x)
    return keras.Model(inp, _head(x, y_mean), name='CNN3D')
