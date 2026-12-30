"""Replay the seven scans in the video or rotate one prediction."""
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ('plane', 'chair', 'table', 'two', 'zero', 'second-two', 'seven')


def reconstruct(s):
    """Run the standalone 234-byte program with a single depth map."""
    env = {'s': s}
    exec((ROOT / 'model.py').read_bytes(), env)
    return env['h']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('object', nargs='?', choices=NAMES, default='plane')
    parser.add_argument('--check', action='store_true', help='verify all outputs without a display')
    parser.add_argument('--save', type=Path, help='save the selected view as an image')
    args = parser.parse_args()
    with np.load(ROOT / 'assets/inputs.npz') as data:
        frames = data['depth']
        if args.check:
            assert (ROOT / 'model.py').stat().st_size == 234
            expected = np.unpackbits(data['predicted']).reshape(len(NAMES), 24, 24, 24)
            for name, s, reference in zip(NAMES, frames, expected):
                h = reconstruct(s.copy())
                np.testing.assert_array_equal(h, reference)
                assert h.dtype == bool
                print(name, np.count_nonzero(s), 'points,', h.sum(), 'occupied voxels, OK')
            return
    h = reconstruct(frames[NAMES.index(args.object)])
    import matplotlib.pyplot as plt
    ax = plt.figure(figsize=(7, 7)).add_subplot(projection='3d')
    ax.voxels(h, facecolors='#9461ff')
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=61, azim=-65)
    if args.save:
        plt.savefig(args.save, bbox_inches='tight')
    else:
        plt.show()


if __name__ == '__main__':
    main()
