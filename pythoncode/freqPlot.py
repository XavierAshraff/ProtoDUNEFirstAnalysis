# Plot a heatmap of frequencies in the waveform vs offline channel number and do so for each trigger
#
# Usage: python pythoncode/freqPlot.py        -> all triggers
#        python pythoncode/freqPlot.py 0 3    -> only triggers 0 and 3

# Imports
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from rawdatautils.unpack.wibeth import np_array_adc

from meanADC import setup, WIBEth_paths, channel_info

FILENAME = "/unix/dune/asztuc/data/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Figures" / "Freq Heatmaps"
TICK_SECONDS = 512e-9 # WIBEth sampling period (1.953 MHz sampling rate)


# Gets the rfft amplitude of every channel in one trigger
# Returns the offline channel numbers, the frequencies in kHz, and amplitudes with shape (frequency, channel)
def get_trigger_spectra(f, records, cmap, trigger):
    channels = []
    waveforms = []

    # Loop over the WIBEth streams and get the adc waveforms and their corresponding offline channels
    for p in WIBEth_paths(f, records, trigger):
        frag = f.get_frag(p)
        adc = np_array_adc(frag) # Shape (ticks, 64)
        if len(adc) == 0:
            continue
        offline_channels, _ = channel_info(frag, cmap)
        channels.extend(offline_channels)
        waveforms.append(adc)

    if not waveforms:
        raise ValueError(f"No WIBEth data in trigger {trigger}")

    # Fragments can differ slightly in length, so cut to the shortest to give every channel the same frequency bins
    n_ticks = min(len(adc) for adc in waveforms)

    spectra = []
    for adc in waveforms:
        adc = adc[:n_ticks].astype(float)
        adc -= adc.mean(axis=0) # Remove the pedestal, otherwise the 0 Hz bin dominates
        # Raw fft output grows with no. ticks so we divide by n_ticks. rfft only returns positive frequencies so we multiply by 2 to scale for the negative frequencies we got rid of.
        spectra.append(np.abs(np.fft.rfft(adc, axis=0)) * 2 / n_ticks)

    freqs = np.fft.rfftfreq(n_ticks, d=TICK_SECONDS) / 1e3 # Converts units to kHz
    return np.array(channels), freqs, np.concatenate(spectra, axis=1)


# Plots and saves the heatmap for one trigger
def plot_heatmap(records, channels, freqs, amplitudes, trigger):
    record_number = records[trigger][0] # Each record ID is (record number, sequence number)

    # Put each channel at its offline number, channels with no data stay as NaN and are drawn grey
    first, last = channels.min(), channels.max()
    grid = np.full((len(freqs), last - first + 1), np.nan, dtype=np.float32)
    grid[:, channels - first] = amplitudes

    # Set colour limits to the 1% and 99% amplitudes to stop very noisy channels from skewing the colour scheme
    vmin, vmax = np.percentile(amplitudes[amplitudes > 0], [1, 99.9])

    # Setup the colour map
    col_map = plt.get_cmap("inferno").copy()
    col_map.set_bad("lightgrey")
    col_map.set_under(col_map(0.0))
    half_bin = (freqs[1] - freqs[0]) / 2

    # Plot the heatmap
    fig, ax = plt.subplots(figsize=(14, 8), layout="constrained")
    image = ax.imshow(
        np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=col_map,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        extent=(first - 0.5, last + 0.5, freqs[0] - half_bin, freqs[-1] + half_bin),
    )
    fig.colorbar(image, ax=ax, label="Amplitude (ADC)")
    ax.set_xlabel("Offline channel number")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(f"Waveform frequencies per channel. Trigger: {trigger}. Record number: {record_number}")
    output = OUTPUT_DIR / f"freq_heatmap_trigger_{trigger}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main():
    f, records, cmap = setup(FILENAME)
    triggers = [int(arg) for arg in sys.argv[1:]] or range(len(records))

    for trigger in triggers:
        if not 0 <= trigger < len(records):
            sys.exit(f"Trigger {trigger} does not exist, choose from 0 to {len(records) - 1}")
        channels, freqs, amplitudes = get_trigger_spectra(f, records, cmap, trigger)
        output = plot_heatmap(records, channels, freqs, amplitudes, trigger)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
