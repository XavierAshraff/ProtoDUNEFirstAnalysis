from hdf5libs import HDF5RawDataFile
import numpy as np
import matplotlib.pyplot as plt
from rawdatautils.unpack.wibeth import np_array_adc
import daqdataformats
import fddetdataformats as fdd
from detchannelmaps import make_tpc_map
í

# Read the file and get the WIBEth paths from all records
def setup(filename):
    f = HDF5RawDataFile(filename)
    records = f.get_all_record_ids()                                 # number of events, how many times the trigger goes off
    cmap = make_tpc_map("PD2VDTPCChannelMap")                        # PD2 VD TPC Channel Map
    return f, records, cmap


# Extract WIBEth data from every channel and every trigger and group it in easy to access arrays
def get_adc(f, records):
    paths_by_trigger = [f.get_fragment_dataset_paths(record) for record in records] # Get every path from every trigger
    WIBEth_paths = [p for p in paths_by_trigger if "WIBEth" in p] # Select only the WIBEth paths

    max_paths = max((len(paths) for paths in WIBEth_paths), default=0) # Gets the maximum number of paths in a trigger, should always be 96 for every trigger in ProtoDUNE
    path_array = np.full((len(records), max_paths), None, dtype=object) # Makes an empty 2d array for the paths to be organised into

    for trigger, paths in enumerate(paths_by_trigger):
        path_array[trigger, :len(paths)] = paths # Puts the paths into a 2d array, rows are triggers and columns are paths

    



# Analyse the data