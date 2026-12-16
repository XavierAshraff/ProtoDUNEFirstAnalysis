from hdf5libs import HDF5RawDataFile
import numpy as np
import matplotlib.pyplot as plt
from rawdatautils.unpack.wibeth import np_array_adc
import daqdataformats
import fddetdataformats as fdd
from detchannelmaps import make_tpc_map
import scipy


# Read the file and get the WIBEth paths from all records
def setup(filename):
    f = HDF5RawDataFile(filename)
    records = f.get_all_record_ids()                                 # number of events, how many times the trigger goes off
    cmap = make_tpc_map("PD2VDTPCChannelMap")                        # PD2 VD TPC Channel Map
    return f, records, cmap


# Gets the WIBEth paths for a given trigger record
def WIBEth_paths(f, records, trigger):
    paths = f.get_fragment_dataset_paths(records[trigger])
    wib_paths = [p for p in paths if "WIBEth" in p]
    return wib_paths

# Function gets you the offline channel labels (and their planes) for one fragment
def channel_info(frag, cmap):
    h = fdd.WIBEthFrame(frag.get_data()).get_daqheader() # Gets you the header at the start of the first WIBEth frame in the fragment
    off = [cmap.get_offline_channel_from_det_crate_slot_stream_chan(h.det_id, 
             h.crate_id, h.slot_id, h.stream_id, ch) for ch in range(64)] # For each channel in the fragment/stream get the offline channel
    return off, [cmap.get_plane_from_offline_channel(c) for c in off] # Return the offline channel number and its plane



# Makes a lookup table so you can convert the offline channel number to the path and column in a specific trigger
def create_lookup(f, wib_paths, cmap):
    lookup = {}
    for p in wib_paths:
        frag = f.get_frag(p)
        off, pl = channel_info(frag, cmap)
        for col, c in enumerate(off):
            lookup[c] = (p, col)
    return lookup

# Gets all of the channel means for one trigger
def get_trigger_means(f, records, cmap, trigger):
    wib_paths = WIBEth_paths(f, records, trigger)

    channel_means = []

    for p in wib_paths:
        frag = f.get_frag(p)
        adc = np_array_adc(frag).astype(float) # Gets the adcs from one fragment
        offline_channels, _ = channel_info(frag, cmap)

        means = adc.mean(axis=0)  # Mean over ticks, one value per channel
        channel_means.extend(zip(offline_channels, means)) # Zips the channel number and mean into tuples

    channel_means.sort(key=lambda item: item[0]) # Sorts the channel means by channel number
    channels = [item[0] for item in channel_means]
    means = [item[1] for item in channel_means]
    return channels, means

# Finds the total number of channels in a given trigger
def count_channels(f, records, cmap, trigger=0):
    wib_paths = WIBEth_paths(f, records, trigger)
    channels = set()

    for p in wib_paths:
        frag = f.get_frag(p)
        offline_channels, _ = channel_info(frag, cmap)
        channels.update(offline_channels)

    return len(channels)
    
# Gets the maximum and minimum mean values of the adc across all triggers
def channel_mean_maxmin(f, records, cmap):
    n_channels = count_channels(f, records, cmap)
    running_min = np.full(n_channels, float("inf"))
    running_max = np.full(n_channels, float("-inf"))
    for trigger in range(len(records)):
        channels, means = get_trigger_means(f, records, cmap, trigger) # Gets the channels and their means
        running_min = np.minimum(running_min, means) # Updates the running min
        running_max = np.maximum(running_max, means) # Updates the running max

    return channels, running_min, running_max

# Gets the means for selected channels in one trigger
def get_selected_channel_means(f, records, cmap, trigger, selected_channels):
    wib_paths = WIBEth_paths(f, records, trigger)
    lookup = create_lookup(f, wib_paths, cmap)
    adc_by_path = {}
    means = {}

    for channel in selected_channels:
        if channel not in lookup:
            continue
        path, col = lookup[channel]
        if path not in adc_by_path:
            frag = f.get_frag(path)
            adc_by_path[path] = np_array_adc(frag).astype(float)
        means[channel] = adc_by_path[path][:, col].mean()

    return means


def main():
    f, records, cmap = setup("/unix/dune/asztuc/data/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied")

    channels, mean_min, mean_max = channel_mean_maxmin(f, records, cmap)
    mean_spread = np.subtract(mean_max, mean_min)

    # Plot the minimum and maximum values and the range of the mean of the adc across the triggers to see if there is discrepancy
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9), layout="constrained")
    axes[0].scatter(channels, mean_min)
    axes[0].set_ylabel("Minimum mean ADC")
    axes[1].scatter(channels, mean_max)
    axes[1].set_ylabel("Maximum mean ADC")
    axes[2].plot(channels, mean_spread)
    axes[2].set_ylabel("Mean range (max - min)")
    axes[2].set_xlabel("Offline channel number")
    fig.savefig("Figures/channel_mean_min_max_spread.png", dpi=150)
    plt.close(fig)

    # Select the channels with range of means greater than 50 and print them
    spread_channels = [
        int(channel) for channel, spread in zip(channels, mean_spread)
        if spread > 50
    ]
    print(f"Channels with mean spread > 50: {spread_channels}")

    # Get the adc means for the selected channels that have a wide mean spread and then put them in order of trigger
    mean_history = {channel: [] for channel in spread_channels}
    for trigger in range(len(records)):
        trigger_means = get_selected_channel_means(f, records, cmap, trigger, spread_channels)
        for channel in spread_channels:
            mean_history[channel].append(trigger_means.get(channel, np.nan))

    # Plot the adc mean trigger history over the records, 2 different figures one for induction planes and one for collection plane
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 10), layout="constrained")
    trigger_indices = np.arange(1, len(records) + 1)
    for channel, means in mean_history.items():
        axes[0].plot(trigger_indices, means, label=str(channel))
        axes[1].plot(trigger_indices, means, label=str(channel))
    axes[0].set_ylim(7900, 8700)
    axes[0].set_ylabel("Mean ADC")
    axes[0].set_title("Induction Planes")
    axes[1].set_ylim(500, 1100)
    axes[1].set_ylabel("Mean ADC")
    axes[1].set_xlabel("Trigger index")
    axes[1].set_xticks(trigger_indices)
    axes[1].set_title("Collection Plane")
    if spread_channels: # Checks if there are any channels in spread_channels
        axes[0].legend(title="Offline channel", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.savefig("Figures/Mean Ranges/channel_means_over_triggers_split_ranges.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()