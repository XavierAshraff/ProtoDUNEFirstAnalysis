# Plots heatmaps of frequencies in the waveform vs offline channel number:
#   1. for each trigger
#   2. averaged over all triggers
#   3. for each trigger minus the average
#
# Usage: python pythoncode/freqPlot.py        -> all triggers
#        python pythoncode/freqPlot.py 0 3    -> 1 and 3 for only triggers 0 and 3 (the average still uses all triggers)

# Imports
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from rawdatautils.unpack.wibeth import np_array_adc, get_n_frames

from meanADC import setup, WIBEth_paths, channel_info

FILENAME = "/unix/dune/asztuc/data/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Figures" / "Freq Heatmaps"
TICK_SECONDS = 512e-9 # WIBEth sampling period (1.953 MHz sampling rate)
TICKS_PER_FRAME = 64 # Each WIBEth frame holds 64 ticks


# Gets the shortest waveform length (in ticks) across every fragment of every trigger.
# Some triggers are one WIBEth frame (64 ticks) shorter than others, depending on where the 5 ms readout window lands relative
# to the frames. Cutting every trigger to this length (from the end) gives them all the same frequency bins so they can be averaged.
def get_min_ticks(f, records):
    lengths = [get_n_frames(f.get_frag(p)) * TICKS_PER_FRAME for trigger in range(len(records)) for p in WIBEth_paths(f, records, trigger)]
    return min(n for n in lengths if n > 0) # Ignore empty fragments, get_trigger_spectra skips them


# Gets the rfft amplitude of every channel in one trigger, using only the first n_ticks ticks of each waveform
# Returns the offline channel numbers, the frequencies in kHz, and amplitudes with shape (frequency, channel)
def get_trigger_spectra(f, records, cmap, trigger, n_ticks):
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

    if min(len(adc) for adc in waveforms) < n_ticks:
        raise ValueError(f"Trigger {trigger} has a fragment shorter than {n_ticks} ticks")

    spectra = []
    for adc in waveforms:
        adc = adc[:n_ticks].astype(float)
        adc -= adc.mean(axis=0) # Remove the pedestal, otherwise the 0 Hz bin dominates
        # Raw fft output grows with no. ticks so we divide by n_ticks. rfft only returns positive frequencies so we multiply by 2 to scale for the negative frequencies we got rid of.
        spectra.append(np.abs(np.fft.rfft(adc, axis=0)) * 2 / n_ticks)

    freqs = np.fft.rfftfreq(n_ticks, d=TICK_SECONDS) / 1e3 # Converts units to kHz
    channels = np.array(channels)
    amplitudes = np.concatenate(spectra, axis=1) # Join the fragments side by side, shape (frequency, channel)

    # Sort by channel number so that the columns line up between triggers
    order = np.argsort(channels) # The positions of the columns in order of ascending channel number
    sorted_amplitudes = amplitudes[:, order]
    return channels[order], freqs, sorted_amplitudes


# Gets the mean amplitude over all triggers for every frequency and channel
def get_average_spectra(f, records, cmap, n_ticks):
    channels, freqs, total = get_trigger_spectra(f, records, cmap, 0, n_ticks) # We treat trigger 0 as the reference trigger to compare the others to, so we can check if they all have the same number of channels and waveform length.

    # For each trigger (other than 0) call get_trigger_spectra and then add them to the running total
    for trigger in range(1, len(records)):
        trigger_channels, trigger_freqs, amplitudes = get_trigger_spectra(f, records, cmap, trigger, n_ticks)
        if not np.array_equal(trigger_channels, channels) or len(trigger_freqs) != len(freqs):
            raise ValueError(f"Trigger {trigger} has different channels or waveform length to trigger 0, so they can't be averaged")
        total += amplitudes

    return channels, freqs, total / len(records)


# Sets colour limits to the 1% and 99.9% amplitudes to stop very noisy channels from skewing the colour scheme
def get_colour_limits(amplitudes):
    return np.percentile(amplitudes[amplitudes > 0], [1, 99.9])


# Draws and saves a heatmap, used by all three types of plot. values has shape (frequency, channel)
def save_heatmap(channels, freqs, values, norm, colours, label, title, filename):
    # Put each channel at its offline number, channels with no data stay as NaN and are drawn grey
    first, last = channels.min(), channels.max()
    grid = np.full((len(freqs), last - first + 1), np.nan, dtype=np.float32)
    grid[:, channels - first] = values

    # Setup the colour map
    col_map = plt.get_cmap(colours).copy()
    col_map.set_bad("lightgrey")
    half_bin = (freqs[1] - freqs[0]) / 2

    # Plot the heatmap
    fig, ax = plt.subplots(figsize=(14, 8), layout="constrained")
    image = ax.imshow(
        np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=col_map,
        norm=norm,
        extent=(first - 0.5, last + 0.5, freqs[0] - half_bin, freqs[-1] + half_bin),
    )
    fig.colorbar(image, ax=ax, label=label)
    ax.set_xlabel("Offline channel number")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(title)
    output = OUTPUT_DIR / filename
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    f, records, cmap = setup(FILENAME)
    triggers = [int(arg) for arg in sys.argv[1:]] or range(len(records))

    for trigger in triggers:
        if not 0 <= trigger < len(records):
            sys.exit(f"Trigger {trigger} does not exist, choose from 0 to {len(records) - 1}")

    # Save the heatmap of the average over all triggers
    n_ticks = get_min_ticks(f, records)
    print(f"Cutting every waveform to {n_ticks} ticks")
    channels, freqs, average = get_average_spectra(f, records, cmap, n_ticks)
    avg_min, avg_max = get_colour_limits(average)
    save_heatmap(channels, freqs, average, norm=LogNorm(vmin=avg_min, vmax=avg_max), colours="inferno", label="Mean RFFT amplitude (ADC)", title=f"Average waveform frequencies per channel. Averaged across {len(triggers)} records.", filename="freq_heatmap_average.png")
    

    # Save both the heatmaps for each trigger normally and the heatmaps for each trigger minus the average
    for trigger in triggers:
        channels, freqs, amplitudes = get_trigger_spectra(f, records, cmap, trigger, n_ticks)
        record_number = records[trigger][0] # Each record ID is (record number, sequence number)

        
        vmin, vmax = get_colour_limits(amplitudes)
        # Heatmap of the trigger
        #save_heatmap(channels, freqs, amplitudes, norm=LogNorm(vmin=vmin, vmax=vmax), colours="inferno", label="RFFT Amplitude (ADC)", title=f"Waveform frequencies per channel. Trigger: {trigger}. Record number: {record_number}", filename=f"freq_heatmap_trigger_{trigger}.png")

        # Heatmap of the trigger minus the average
        # The difference can be negative so a normal log scale doesn't work. SymLogNorm is a log scale in both directions
        # and linear close to 0. The limits come from the average so every trigger has the same colour scale.
        save_heatmap(channels, freqs, amplitudes - average, norm=SymLogNorm(linthresh=avg_min, vmin=-avg_max, vmax=avg_max), colours="RdBu_r", label="Amplitude minus average (ADC)", title=f"Waveform frequencies minus average. Trigger: {trigger}. Record number: {record_number}", filename=f"freq_heatmap_trigger_{trigger}_minus_average.png")


if __name__ == "__main__":
    main()
