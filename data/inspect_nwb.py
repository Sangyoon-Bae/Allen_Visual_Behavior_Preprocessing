"""Inspect NWB file structure."""

from pynwb import NWBHDF5IO

nwb_file = './visual_behavior_behavior_ophys_experiment_775614751.nwb'

with NWBHDF5IO(nwb_file, 'r') as io:
    nwb = io.read()

    print("=== Top-level groups ===")
    print(dir(nwb))

    print("\n=== Intervals ===")
    if hasattr(nwb, 'intervals') and nwb.intervals:
        print(f"Available intervals: {list(nwb.intervals.keys())}")
        for key in nwb.intervals.keys():
            print(f"\n{key}:")
            try:
                df = nwb.intervals[key].to_dataframe()
                print(f"  Shape: {df.shape}")
                print(f"  Columns: {list(df.columns)}")
            except Exception as e:
                print(f"  Error: {e}")
    else:
        print("No intervals found")

    print("\n=== Stimulus ===")
    if hasattr(nwb, 'stimulus') and nwb.stimulus:
        print(f"Available stimulus: {list(nwb.stimulus.keys())}")
    else:
        print("No stimulus found")

    print("\n=== Processing ===")
    if hasattr(nwb, 'processing') and nwb.processing:
        print(f"Available processing modules: {list(nwb.processing.keys())}")
        for key in nwb.processing.keys():
            print(f"\n{key}:")
            module = nwb.processing[key]
            print(f"  Data interfaces: {list(module.data_interfaces.keys())}")
    else:
        print("No processing modules found")
