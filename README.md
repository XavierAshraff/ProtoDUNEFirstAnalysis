In order to run this code on the HEP cluster at UCL complete the following:

1. Run source source /cvmfs/dunedaq.opensciencegrid.org/tools/dbt/v8.13.1/env.sh
   There are more up to date version of the DAQ build tools but this one currently works.
   This sets up the tools in order to setup a DAQ release.

2. Run dbt-create fddaq-v5.5.0-a9 <name_of_area>
   This creates a work area with a python virtual environment, places for C++ and python code, dbt-workarea-constants.sh tells you what version of the DAQ you are using, and env.sh which sets up the environment variables to allow you to access the right files from cvmfs and .venv.
   Note: There are many version of the fddaq you can use (list them using dbt-create -l), however this one works with the current version of dqmtools.

Run these only once to create the work area. Then once you have done this you need only run these commands:\
cd <name_of_area> && source env.sh\
python -c "import hdf5libs, rawdatautils, detchannelmaps"\
whenever you enter a new terminal.



For more information see https://dune-daq-sw.readthedocs.io/en/latest/packages/daq-buildtools/