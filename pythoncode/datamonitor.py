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
def get_channel_means(f, records, cmap, trigger):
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

    

def channel_mean_maxmin(f, records, cmap)
    running_min = np.full(float("inf"))
        running_max = np.full(float("-inf"))
        for trigger in range(len(records)):
            channels, means = get_channel_means(f, records, cmap, trigger) # Gets the channels and their means
            running_min = np.minimum(running_min, means) # Updates the running min
            running_max = np.maximum(running_max, means) # Updates the running max

    return running_min, running_max

def main():
    f, records, cmap = setup("/unix/dune/asztuc/data/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied")

    mean_min, mean_max = channel_means_maxmin(f, records, cmap)
    

    
    
    


        

main()