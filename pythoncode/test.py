from hdf5libs import HDF5RawDataFile
import numpy as np
import matplotlib.pyplot as plt
from rawdatautils.unpack.wibeth import np_array_adc
import daqdataformats # Have to import otherwise f.get_frag(wib_path[0]) doesn't work
import fddetdataformats as fdd
from detchannelmaps import make_tpc_map

f = HDF5RawDataFile("/home/xashraff/ProtoDUNE/fddaq-v5.5.0-a9-1/DataFiles/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied")
records = f.get_all_record_ids()                                 # number of events, how many times the trigger goes off
paths = f.get_fragment_dataset_paths(records[0])                 # How many fragments in the first record, one frag per WIB stream
wib_paths = [p for p in paths if "WIBEth" in p]                  # Gets WIBEth paths
#print(len(records), "records,", len(wib_paths), "WIB fragments")


frag = f.get_frag(wib_paths[0])                                  # Gets the first fragment in the first record
adc = np_array_adc(frag)                                         # Has a shape of (n_ticks, 64)
t_us = np.arange(len(adc)) * 0.512                               # Array of ticks which happen every 0.512 microseconds
wf = adc[:, 0]                                                   # Gets one waveform from one WIB channel
plt.plot(t_us, wf - np.median(wf))                               # Plot one WIB channel over the course of the trigger
plt.savefig("test.png", dpi=150)
plt.close()


cmap = make_tpc_map("PD2VDTPCChannelMap")  # PD2 VD TPC Channel Map

# Function gets you the offline channel labels (and their planes) for one fragment
def channel_info(frag):
    h = fdd.WIBEthFrame(frag.get_data()).get_daqheader() # Gets you the header at the start of the first WIBEth frame in the fragment
    off = [cmap.get_offline_channel_from_det_crate_slot_stream_chan(h.det_id, 
             h.crate_id, h.slot_id, h.stream_id, ch) for ch in range(64)] # For each channel in the fragment/stream get the offline channel number from the channel map and the header
    return off, [cmap.get_plane_from_offline_channel(c) for c in off] # Return the offline channel number and its plane

#print(channel_info(frag))

rows = []
for p in wib_paths:
    frag = f.get_frag(p)
    adc = np_array_adc(frag).astype(float)
    off, pl = channel_info(frag)
    mean = adc.mean(axis=0)                 # Get mean of adc, "pedestal" is like the overall offset
    rms = adc.std(axis=0)                   # Get std of adc, "noise" how noisy the channel is
    rows += zip(off, pl, mean, rms)

ch, plane, mean, rms = np.array(rows).T
plt.scatter(ch, mean, c=plane, s=4)
plt.xlabel("Offline Channel Number")
plt.ylabel("Mean")
plt.savefig("scatter.png", dpi=150)
    
