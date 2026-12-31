"""Method diagrams (pipeline and architectures) drawn with matplotlib."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, fc='#e8eef7', ec='#3a6ea5', fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#444'))


def pipeline(path):
    fig, ax = plt.subplots(figsize=(13, 4.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4); ax.axis('off')
    steps = [('Raw .npy\n128 slices\n24 subjects', '#f3e9d2', '#b08d57'),
             ('Integrity checks\nboolean masks,\n20 or 25 frames,\nToS floor 17 ms', '#e8eef7', '#3a6ea5'),
             ('Corrected pre-processing\n• masks kept in {0,1}\n• resample to 25 frames\n• polar mechanics maps', '#e8eef7', '#3a6ea5'),
             ('Model families\n• mean/median curve\n• random forest\n• Polar-LSTM / TCN\n• CNN-LSTM, ViT-LSTM\n• 3D CNN', '#e4f1e1', '#5b8c5a'),
             ('Subject-grouped\n5-fold CV\n(GroupKFold on\npatient_id)', '#fbe3e1', '#c0504d'),
             ('Evaluation\nMAE, RMSE, R², curve r,\nLMA F1, peak error,\nbootstrap CI, Wilcoxon', '#efe6f5', '#7a5195')]
    w, h, gap = 1.85, 2.6, 0.27
    for i, (t, fc, ec) in enumerate(steps):
        x = 0.1 + i * (w + gap); box(ax, x, 0.9, w, h, t, fc, ec, 7.6)
        if i: arrow(ax, x - gap, 0.9 + h / 2, x, 0.9 + h / 2)
    ax.text(6.5, 4.15, 'End-to-end experimental pipeline', ha='center', fontsize=12, weight='bold')
    ax.text(6.5, 0.35, 'Ablations: input scaling (÷255 vs 0/1) · zero-padding vs resampling · LSTM vs temporal mean-pooling · leaky vs grouped splitting',
            ha='center', fontsize=8.5, style='italic')
    plt.savefig(path, dpi=200, bbox_inches='tight'); plt.close()


def architectures(path):
    fig, axs = plt.subplots(3, 1, figsize=(13, 6.4)); 
    rows = [('(a) Hybrid ViT-LSTM (proposed image model)',
             ['Input\n80×80×25 masks', 'Per frame:\n10×10 patches →\nlinear proj. (d=64)\n+ position emb.', '2 × Transformer\nencoder blocks\n(4-head MHSA + MLP)',
              'Token mean →\nframe embedding\n(25×64)', 'LSTM(64)\nacross 25 frames', 'Dropout 0.3 →\nDense(126)\nbias = mean curve']),
            ('(b) CNN-LSTM (image)',
             ['Input\n80×80×25 masks', 'Per frame CNN:\nConv 16-32-64 +\nBN + max-pool', 'Conv 64 →\nglobal avg. pool\n(25×64)', 'LSTM(64)', 'Dropout 0.3 →\nDense(126)\nbias = mean curve']),
            ('(c) Polar-LSTM / Polar-TCN (regional mechanics)',
             ['Masks →\npolar sectors\n(126 × 25)', 'Wall thickening +\ninward motion\n(rel. to frame 1)', 'Circular shift\n(60 sectors)\nalignment',
              'Polar-LSTM: Dense(64) →\n2 × LSTM(64)\nPolar-TCN: dilated circular\nConv1D (d=1,2,4,8)', 'Dense / 1×1 conv\n→ 126 ToS values\n+ mean curve'])]
    for ax, (title, blocks) in zip(axs, rows):
        ax.set_xlim(0, 13); ax.set_ylim(0, 2.3); ax.axis('off'); ax.set_title(title, loc='left', fontsize=11, weight='bold')
        n = len(blocks); w = (12.6 - 0.3 * (n - 1)) / n
        for i, t in enumerate(blocks):
            x = 0.2 + i * (w + 0.3); box(ax, x, 0.15, w, 1.85, t, fs=9.2)
            if i: arrow(ax, x - 0.3, 1.07, x, 1.07)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches='tight'); plt.close()


if __name__ == '__main__':
    import sys; out = sys.argv[1] if len(sys.argv) > 1 else 'figures/'
    pipeline(out + 'fig_pipeline.png'); architectures(out + 'fig_architectures.png')
