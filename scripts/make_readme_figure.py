"""Assemble the supplied result images without changing their pixel intensities."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROWS = [(mod, channel) for mod in ('2D', '3D', 'Video')
        for channel in ('Single_Channel', 'Multi_Channel')]
COLUMNS = [('reference', 'Reference'), ('ffn', 'FFN'),
           ('siren', 'SIREN'), ('wire', 'WIRE')]


def main():
    fig, axes = plt.subplots(6, 4, figsize=(12, 17), dpi=180)
    fig.patch.set_facecolor('white')
    for row, (mod, channel) in enumerate(ROWS):
        for col, (key, title) in enumerate(COLUMNS):
            ax = axes[row, col]
            img = mpimg.imread(ROOT / 'results' / f'{mod}_{channel}_{key}.png')
            if mod == '3D':
                img = np.rot90(img, k=-1)  # 90 degrees clockwise, preserving pixel values.
            ax.imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=17, weight='bold', pad=16)
            if col == 0:
                ax.set_ylabel(f'{mod}\n{channel.replace("_", " ").lower()}',
                              fontsize=12, rotation=0, ha='right', va='center', labelpad=18)
    fig.subplots_adjust(left=.20, right=.99, top=.96, bottom=.02, hspace=.10, wspace=.045)
    output = ROOT / 'results' / 'readme_comparison.png'
    fig.savefig(output, facecolor='white', bbox_inches='tight', pad_inches=.20)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
