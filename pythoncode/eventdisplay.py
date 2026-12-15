from hdf5libs import HDF5RawDataFile
import numpy as np
import matplotlib.pyplot as plt
from rawdatautils.unpack.wibeth import np_array_adc
import daqdataformats # Have to import otherwise f.get_frag(wib_path[0]) doesn't work
import fddetdataformats as fdd
from detchannelmaps import make_tpc_map
import os

# Read the file and get the WIBEth paths from all records
def setup(filename):
    f = HDF5RawDataFile(filename)
    records = f.get_all_record_ids()                                 # number of events, how many times the trigger goes off
    cmap = make_tpc_map("PD2VDTPCChannelMap")                        # PD2 VD TPC Channel Map
    return f, records, cmap

# Function gets you the offline channel labels (and their planes) for one fragment
def channel_info(frag, cmap):
    h = fdd.WIBEthFrame(frag.get_data()).get_daqheader() # Gets you the header at the start of the first WIBEth frame in the fragment
    off = [cmap.get_offline_channel_from_det_crate_slot_stream_chan(h.det_id, 
             h.crate_id, h.slot_id, h.stream_id, ch) for ch in range(64)] # For each channel in the fragment/stream get the offline channel
    return off, [cmap.get_plane_from_offline_channel(c) for c in off] # Return the offline channel number and its plane


# Gets the rms and std for all channels
def stats(f, wib_paths, cmap):
    rows = []
    lookup = {}                                 # offline channel -> (path, column)
    for p in wib_paths:
        frag = f.get_frag(p)
        adc = np_array_adc(frag).astype(float)
        off, pl = channel_info(frag, cmap)
        mean = adc.mean(axis=0)                 # Get mean of adc, "pedestal" is like the overall offset
        rms = adc.std(axis=0)                   # Get std of adc, "noise" how noisy the channel is
        rows += zip(off, pl, mean, rms)
        for col, c in enumerate(off):           # Puts the path, p, and the column, col, for each channel in each fragment in this record
            lookup[c] = (p, col)
    vals = np.array(rows).T
    return vals, lookup

# Makes a scatter plot of the rms of each channel
def scatter(vals, trigger):
    fig, ax = plt.subplots()
    ch, plane, mean, rms = vals
    sc = ax.scatter(ch, rms, c=plane, s=4)
    handles, labels = sc.legend_elements()           # one handle per distinct colour value
    ax.legend(handles, ["Plane 0", "Plane 1", "Plane 2"], title="Plane", markerscale=2)
    ax.set_xlabel("Offline Channel Number")
    ax.set_ylabel("RMS")
    fig.savefig(f"Figures/record_{trigger}_scatter.png", dpi=150)
    #print(rms.min(), rms.max())

# Makes a histogram of the rms of all channels in a record
def hist(vals):
    fig, ax = plt.subplots()
    ch, plane, mean, rms = vals
    ax.hist(rms, bins=300, range=(0, 600))
    ax.set_xlabel("rms")
    ax.set_ylabel("counts")
    #ax.set_xlim((0, 10))
    fig.savefig("hist.png", dpi=150)


# Plot a waveform for one channel
def waveform(f, p, col):
    fig, ax = plt.subplots()
    frag = f.get_frag(p)
    adc = np_array_adc(frag)
    t_us = np.arange(len(adc)) * 0.512                               # Array of ticks which happen every 0.512 microseconds
    wf = adc[:, col]                                                 # Gets one waveform from one WIB channel
    ax.plot(t_us, wf - np.median(wf))                                # Plot one WIB channel over the course of the trigger
    fig.savefig("Figures/waveform.png", dpi=150)


# Find the noisy and dead channels in a record
def noisy_and_dead(vals, lower, upper):
    ch, plane, mean, rms = vals
    noisy = []
    dead = []
    for i, std in enumerate(rms):              # Make lists of all noisy and dead channels which are above or below cutoff RMSs respectively
        if std > upper:
            noisy.append(int(ch[i]))
        elif std < lower:
            dead.append(int(ch[i]))
    return noisy, dead

# Image of event display using heatmap
def Display(f, vals, lookup, selected_plane, CRP, rec_num):
    fig, ax = plt.subplots()
    ch, plane, mean, rms = vals

    if CRP == 0:
        select_ch = np.sort(ch[(plane==selected_plane) & (ch < 3072)].astype(int)) # Selects only channels from the selected plane and CRP 0 
    else:
        select_ch = np.sort(ch[(plane==selected_plane) & (ch > 3072)].astype(int)) # Selects from CRP 1

    paths, cols = zip(*[lookup[c] for c in select_ch])    # Gets the p and col for each selected channel (all channels in this plane)
    n_ticks = np_array_adc(f.get_frag(paths[0])).shape[0] # Gets the length of the adc
    wfArray = np.empty((len(select_ch), n_ticks)) # Make array where all the waveforms will be stored
    t_us = np.arange(n_ticks) * 0.512 # Makes the time for the y axis of the heatmap

    for i, (p, c) in enumerate(zip(paths, cols)):
        frag = f.get_frag(p)
        adc = np_array_adc(frag)
        wf = adc[:, c]
        # Quicker to recalculate the mean than try to figure out how to index mean from the selected select_ch
        wfArray[i] = wf - wf.mean() # Add the wavefunction to the array
    
    ax.imshow(wfArray.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-250, vmax=250,
                extent=[select_ch[0], select_ch[-1], t_us[0], t_us[-1]])
    ax.set_xlabel("Offline Channel")
    ax.set_ylabel(r"Time [$\mu$s]")
    ax.set_title("Plane 0, CRP 0")
    fig.savefig(f"EventDisplays/Record_{rec_num}_Plane_{selected_plane}_CRP_{CRP}.png", dpi=150)
    plt.close(fig)
            


def LoopTriggers(f, records, cmap, plane, CRP, num_triggers):
    for i in range(num_triggers):
        paths = f.get_fragment_dataset_paths(records[i])           
        wib_paths = [p for p in paths if "WIBEth" in p]                  # Gets WIBEth paths
        vals, lookup = stats(f, wib_paths, cmap)
        Display(f, vals, lookup, plane, CRP, i)




# Build a (n_channels, n_ticks) array of pedestal-subtracted waveforms.
# Each fragment is unpacked once and reused, instead of once per channel.
def plane_waveforms(f, lookup, chans):
    cache = {}
    rows = []
    for c in chans:
        p, col = lookup[c]
        if p not in cache:
            cache[p] = np_array_adc(f.get_frag(p)).astype(float)
        wf = cache[p][:, col]
        rows.append(wf - wf.mean())
    n = min(len(r) for r in rows)                  # In case fragments differ in length
    return np.array([r[:n] for r in rows])


# Plot every channel in one plane (all CRPs) for one trigger record
def LoopPlane(f, records, cmap, plane, trigger, crp_size=3072):
    paths = f.get_fragment_dataset_paths(records[trigger])
    wib_paths = [p for p in paths if "WIBEth" in p]
    vals, lookup = stats(f, wib_paths, cmap)
    ch, pl, mean, rms = vals

    plane_ch = np.sort(ch[pl == plane].astype(int))  # All channels in this plane
    crp_of = plane_ch // crp_size                     # 0-3071 -> CRP 0, 3072-6143 -> CRP 1
    crps = np.unique(crp_of)

    fig, axes = plt.subplots(1, len(crps), sharey=True, squeeze=False,
                             figsize=(6 * len(crps), 5), layout="constrained")
    for ax, crp in zip(axes[0], crps):
        sel = plane_ch[crp_of == crp]
        wfs = plane_waveforms(f, lookup, sel)
        t_us = np.arange(wfs.shape[1]) * 0.512
        im = ax.imshow(wfs.T, aspect="auto", origin="lower", cmap="RdBu_r",
                       vmin=-250, vmax=250,
                       extent=[sel[0] - 0.5, sel[-1] + 0.5, t_us[0], t_us[-1]])
        ax.set_title(f"CRP {crp}  ({len(sel)} channels)")
        ax.set_xlabel("Offline Channel")
    axes[0, 0].set_ylabel(r"Time [$\mu$s]")
    fig.colorbar(im, ax=axes[0].tolist(), label="ADC - mean")

    rid = records[trigger]
    rec_label = rid[0] if isinstance(rid, (tuple, list)) else rid   # Record IDs are often (record, sequence) pairs
    fig.suptitle(f"Record {rec_label}, Plane {plane}")

    os.makedirs("EventDisplays", exist_ok=True)
    fig.savefig(f"EventDisplays/Record_{trigger}_Plane_{plane}_AllCRPs.png", dpi=150)
    plt.close(fig)


def main():
    f, records, cmap = setup("/unix/dune/asztuc/data/np02vd_raw_run045097_0014_df-s02-d0_dw_0_20260818T105201.hdf5.copied")
    plane = 2
    CRP = 0
    trigger = 8
    paths = f.get_fragment_dataset_paths(records[trigger])
    wib_paths = [p for p in paths if "WIBEth" in p]
    vals, lookup = stats(f, wib_paths, cmap)

    scatter(vals, trigger) # Make scatter plot of RMSs
    #hist(vals) # Make histogram of RMSs
    #noisy, dead = noisy_and_dead(vals, 2, 100) # Find channels that have less than 2 RMS or more than 100
    #print("Noisy:", noisy, "\nDead:", dead)

    #p, col = lookup[2500]
    #waveform(f, p, col) # Prints the waveform of the specified channel 

    #LoopTriggers(f, records, cmap, plane, CRP, 10) # Loop through the first 10 triggers and make event displays for each
    LoopPlane(f, records, cmap, plane, trigger) # Loops over a plane and makes a plot of all the channels in that plane

    

main()