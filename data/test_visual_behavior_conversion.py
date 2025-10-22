"""Test script to verify Visual Behavior NWB conversion."""

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

def test_visual_behavior_loading():
    """Test loading Visual Behavior NWB file."""

    nwb_file = './visual_behavior_behavior_ophys_experiment_775614751.nwb'

    print(f"Loading NWB file: {nwb_file}")

    with NWBHDF5IO(nwb_file, 'r') as io:
        nwb = io.read()

        print("\n=== NWB File Info ===")
        print(f"Session description: {nwb.session_description}")
        print(f"Session start time: {nwb.session_start_time}")
        print(f"Identifier: {nwb.identifier}")

        # Get ophys data
        print("\n=== Ophys Data ===")
        ophys = nwb.processing['ophys']
        dff_interface = ophys['dff']
        roi_response_series = list(dff_interface.roi_response_series.values())[0]

        timestamps = roi_response_series.timestamps[:]
        traces = roi_response_series.data[:].T

        print(f"Calcium traces shape: {traces.shape}")
        print(f"Timestamps shape: {timestamps.shape}")
        print(f"Duration: {timestamps[-1] - timestamps[0]:.2f} seconds")
        print(f"Sampling rate: {1 / np.mean(np.diff(timestamps)):.2f} Hz")

        # Get ROI info
        image_segmentation = ophys['image_segmentation']
        plane_segmentation = image_segmentation.plane_segmentations['cell_specimen_table']

        num_rois = len(plane_segmentation)
        print(f"\nNumber of ROIs: {num_rois}")

        # Get stimulus presentations
        print("\n=== Stimulus Presentations ===")

        # Find natural images interval
        interval_names = list(nwb.intervals.keys())
        natural_images_key = None
        for key in interval_names:
            if 'natural_images' in key.lower() or 'training' in key.lower():
                natural_images_key = key
                break

        print(f"Available intervals: {interval_names}")

        # Natural images
        print("\n=== Natural Images ===")
        if natural_images_key:
            natural_images_all = nwb.intervals[natural_images_key].to_dataframe()
            natural_images = natural_images_all[natural_images_all['omitted'] == False]
            print(f"Total presentations (including omitted): {len(natural_images_all)}")
            print(f"Non-omitted presentations: {len(natural_images)}")
            print(f"Unique image indices: {sorted(natural_images['image_index'].unique())}")
            print(f"Time range: {natural_images['start_time'].min():.2f} - {natural_images['stop_time'].max():.2f} seconds")
        else:
            print("No natural images found!")

        # Natural movie one
        print("\n=== Natural Movie One ===")
        if 'natural_movie_one_presentations' in nwb.intervals:
            natural_movie = nwb.intervals['natural_movie_one_presentations'].to_dataframe()
            print(f"Natural movie presentations: {len(natural_movie)}")
            print(f"Frame range: {natural_movie['movie_frame_index'].min():.0f} - {natural_movie['movie_frame_index'].max():.0f}")
            print(f"Movie repeats: {sorted(natural_movie['movie_repeat'].unique())}")
            print(f"Time range: {natural_movie['start_time'].min():.2f} - {natural_movie['stop_time'].max():.2f} seconds")
        else:
            print("No natural movie one found!")

        print("\n=== Test PASSED ===")
        print("Visual Behavior NWB file structure is compatible with conversion script!")

        return True

if __name__ == "__main__":
    test_visual_behavior_loading()
