import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
# matplotlib.use('Agg')


def plot_results(cfg) -> None:

    # SNR Maps
    slc = 15
    use_clim = True
    if use_clim:
        custom_clims = [[(0, 2.0e-5), (0, 0.001), (0, 120), (0, 2.5),   # R = 1, Top row
                        (0, 2.0e-5), (0, 0.001),   (0, 120), (0, 2.5)], # R = 1, Bottom row
                        [(0, 4.0e-5), (0, 0.001), (0, 70), (0, 2.5),   # R = 7, Top row
                        (0, 4.0e-5), (0, 0.001),   (0, 70), (0, 2.5)]] # R = 7, Bottom row
    else:
        custom_clims = None

    # Loading arrays
    save_path = str(Path(__file__).resolve().parent.parent.parent / "results")
    global_snr = np.load(Path.joinpath(Path(save_path), 'global_snr.npy'))
    mag_map = np.load(Path.joinpath(Path(save_path), 'mag_map.npy'))
    noise_map = np.load(Path.joinpath(Path(save_path), 'noise_map.npy'))
    snr_map = np.load(Path.joinpath(Path(save_path), 'snr_map.npy'))
    gfactor = np.load(Path.joinpath(Path(save_path), 'gfactor.npy'))

    # Plotting SNR Maps
    for r in range(snr_map.shape[0]):
        fig, axs = plt.subplots(2, 4, figsize=(12, 6))
        axs = axs.flatten()
        map_list = [noise_map[r, 0, 0], mag_map[r, 0, 0], snr_map[r, 0, 0], gfactor[r, 0]*0,
                    noise_map[r, 1, slc], mag_map[r, 1, slc], snr_map[r, 1, slc], gfactor[r, slc]]
        for i, map in enumerate(map_list):
            if custom_clims is not None:
                kwargs = {'vmin': custom_clims[r][i][0], 'vmax': custom_clims[r][i][1]} if custom_clims[r][i] else {}
            else:
                {}
            img = axs[i].imshow(map, cmap='gray', **kwargs)
            axs[i].axis('off')  # Hide axes for clean look
            fig.colorbar(img, orientation='vertical', fraction=0.046, pad=0.04)
        plt.tight_layout()
        # plt.show()
        map_name = 'maps_' + str(r)
        fig.savefig(Path.joinpath(Path(save_path), map_name), dpi=500)
        plt.close()

    
    # Scatter plot
    color_list = ['#f9ffe5', '#22c6a2']
    label_list = ['R ≈ 1', 'R ≈ 7']
    
    # Position logic
    delta = 0.5
    spread = 2
    r_len = global_snr.shape[0]
    midpoints = np.linspace(0, delta, r_len+1)
    midpoints = midpoints[:-1] + (np.diff(midpoints) / 2)
    midpoints -=  (delta/2)
    
    # Loop over undersampling factor
    fig, ax = plt.subplots()
    for r in range(r_len):

        # Data pre-processing
        data =  [global_snr[r][0][0], global_snr[r][1], global_snr[r][2], global_snr[r][3]]
        positions = spread * ((np.arange(len(data)) + midpoints[r]) + 1)

        # Scatter points (jittered) on top of boxes
        for x_pos, y_vals in zip(positions, data):
            jitter = 0.05 * np.random.randn(np.size(y_vals))
            x_jitter = x_pos + jitter
            label = label_list[r] if label_list[r] not in plt.gca().get_legend_handles_labels()[1] else ''
            ax.scatter(x_jitter,
                       y_vals,
                       s=50,
                       color='black',
                       alpha=0.6,
                       zorder=3,
                       facecolors=color_list[r],
                       edgecolors='black',
                       label=label)

    # Labels
    ax.set_xticks(spread * np.array([1, 2, 3, 4]))
    ax.set_xticklabels(['AMR','PMR', '2-ROI', 'krad'], fontsize=12)
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=11)
    ax.tick_params(axis='both', labelsize=12)    
    ax.set_xlabel('Method', fontsize=13)         
    ax.set_ylabel('SNR', fontsize=13)    
    ax.set_ylim(19, 36)
    fig.savefig(Path.joinpath(Path(save_path), 'scatter_plot'), dpi=500)
    plt.close()