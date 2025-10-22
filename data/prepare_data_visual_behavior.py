"""Load data, processes it, save it."""

import argparse
import datetime
import logging
import os
from sklearn.preprocessing import MinMaxScaler

import numpy as np
import pandas as pd
import sys
import csv
from pynwb import NWBHDF5IO
import h5py
from tqdm import tqdm
from allensdk.brain_observatory.behavior.behavior_project_cache import VisualBehaviorOphysProjectCache

import sys
sys.path.append('..')
from kirby.taxonomy import *
from kirby.data import (
    Data,
    RegularTimeSeries,
    IrregularTimeSeries,
    Interval,
    DatasetBuilder,
    ArrayDict,
)
from kirby.utils import find_files_by_extension
from kirby.utils import find_files_by_extension
from kirby.taxonomy.mice import *
from kirby.taxonomy.subject import *

logging.basicConfig(level=logging.INFO)

# copying from neuropixel dataloader:
# https://github.com/nerdslab/project-kirby/blob/venky/allen/data/scripts/allen_visual_behavior_neuropixels/prepare_data.py
WINDOW_SIZE = 1.0
STEP_SIZE = 0.5
JITTER_PADDING = 0.25


class VisualBehaviorNWBWrapper:
    """Wrapper for Visual Behavior NWB files to mimic BrainObservatoryCache interface."""

    def __init__(self, nwb_file_path):
        self.nwb_file_path = nwb_file_path
        self._io = None
        self._nwb = None
        self._load_nwb()

    def _load_nwb(self):
        """Load the NWB file."""
        # Load with validation disabled to avoid missing extension errors
        self._io = NWBHDF5IO(self.nwb_file_path, 'r', load_namespaces=True)
        self._nwb = self._io.read()

    def get_dff_traces(self):
        """Get delta F/F traces from ophys module."""
        # Use h5py to read directly, avoiding extension issues
        with h5py.File(self.nwb_file_path, 'r') as f:
            # Navigate: processing/ophys/dff/traces/data
            traces_data = f['processing']['ophys']['dff']['traces']['data'][:]  # shape: (time, neurons)
            timestamps = f['processing']['ophys']['dff']['traces']['timestamps'][:]

        # Transpose to match expected format (neurons, time)
        traces = traces_data.T

        return timestamps, traces

    def get_roi_ids(self):
        """Get ROI IDs."""
        ophys = self._nwb.processing['ophys']
        image_segmentation = ophys['image_segmentation']
        plane_segmentation = image_segmentation.plane_segmentations['cell_specimen_table']

        return plane_segmentation.id[:]

    def get_roi_mask(self):
        """Get ROI masks as a list of mask objects."""
        ophys = self._nwb.processing['ophys']
        image_segmentation = ophys['image_segmentation']
        plane_segmentation = image_segmentation.plane_segmentations['cell_specimen_table']

        class MaskWrapper:
            def __init__(self, image_mask):
                self.image_mask = image_mask

            def get_mask_plane(self):
                return self.image_mask

        masks = []
        for i in range(len(plane_segmentation)):
            image_mask = plane_segmentation['image_mask'][i]
            masks.append(MaskWrapper(image_mask))

        return masks

    def get_metadata(self):
        """Get metadata from NWB file."""
        # Get imaging depth from imaging plane or use default
        imaging_depth = 375.0  # default
        if 'imaging_plane_1' in self._nwb.imaging_planes:
            plane = self._nwb.imaging_planes['imaging_plane_1']
            # Try to get depth from various possible attributes
            if hasattr(plane, 'imaging_depth'):
                imaging_depth = plane.imaging_depth
            elif hasattr(plane, 'depth'):
                imaging_depth = plane.depth

        # Get targeted structure
        targeted_structure = 'VISp'  # default
        if 'imaging_plane_1' in self._nwb.imaging_planes:
            plane = self._nwb.imaging_planes['imaging_plane_1']
            if hasattr(plane, 'location'):
                targeted_structure = plane.location

        metadata = {
            'nwb_file': self.nwb_file_path,
            'session_start_time': self._nwb.session_start_time,
            'sex': self._nwb.subject.sex if self._nwb.subject else 'unknown',
            'cre_line': getattr(self._nwb.subject, 'genotype', 'unknown') if self._nwb.subject else 'unknown',
            'imaging_depth_um': imaging_depth,
            'targeted_structure': targeted_structure,
        }
        return metadata

    def close(self):
        """Close the NWB file."""
        if self._io:
            self._io.close()


def min_max_scale(data, data_min, data_max):
    return 2 * ((data - data_min) / (data_max - data_min)) - 1


def get_roi_position(ROI_masks, num_rois):
    """
    input: ROI object from allensdk

    output: sinusoidal encoding of all ROIs position
    """
    centroids = np.zeros((num_rois, 2))

    for count, curr in enumerate(ROI_masks):
        mask = ROI_masks[count].get_mask_plane()
        y_coords, x_coords = np.nonzero(mask)
        centroid_y = np.mean(y_coords)
        centroid_x = np.mean(x_coords)

        centroids[count] = [centroid_y, centroid_x]

    return centroids


def get_roi_feats(ROI_masks, num_rois):
    """
    input: ROI object from allensdk

    output: minmax scaled area, height and width for each ROI
    """
    areas = np.zeros(num_rois)
    heights = np.zeros(num_rois)
    widths = np.zeros(num_rois)

    for count, curr in enumerate(ROI_masks):
        mask = ROI_masks[count].get_mask_plane()
        areas[count] = np.count_nonzero(mask)

        rows, cols = np.where(mask)
        heights[count] = np.max(rows) - np.min(rows) + 1
        widths[count] = np.max(cols) - np.min(cols) + 1

    normalized_areas = min_max_scale(areas, 101.0, 551.0)
    normalized_heights = min_max_scale(heights, 8.0, 44.0)
    normalized_widths = min_max_scale(widths, 9.0, 42.0)

    return normalized_areas, normalized_heights, normalized_widths


def extract_natural_images_trials(nwbfile):
    """Extract natural images stimulus trials for visual behavior experiments.

    Visual Behavior uses static natural images (8 unique images).
    Data is extracted from the intervals group which contains detailed presentation timing.
    """
    # Use h5py to read directly, avoiding extension issues
    with h5py.File(nwbfile.get_metadata()['nwb_file'], 'r') as f:
        # Find natural images interval in intervals group
        intervals_group = f['intervals']
        natural_images_key = None

        for key in intervals_group.keys():
            if 'natural_images' in key.lower() or 'training' in key.lower():
                natural_images_key = key
                break

        if natural_images_key is None:
            raise ValueError(f"No natural images presentations found in intervals. Available: {list(intervals_group.keys())}")

        # Read data from the interval
        interval_data = intervals_group[natural_images_key]
        start_times = interval_data['start_time'][:]
        stop_times = interval_data['stop_time'][:]
        image_indices = interval_data['image_index'][:]
        omitted = interval_data['omitted'][:]

        # Get image names if available
        if 'image_name' in interval_data:
            image_names_data = interval_data['image_name'][:]
            # Convert bytes to strings if needed
            if len(image_names_data) > 0 and isinstance(image_names_data[0], bytes):
                image_names = np.array([name.decode('utf-8') if isinstance(name, bytes) else name for name in image_names_data])
            else:
                image_names = image_names_data
        else:
            image_names = None

    # Filter out omitted presentations
    non_omitted_mask = omitted == False
    start_times = start_times[non_omitted_mask]
    stop_times = stop_times[non_omitted_mask]
    image_indices = image_indices[non_omitted_mask]
    if image_names is not None:
        image_names = image_names[non_omitted_mask]

    # Build trials dict
    trials_data = {
        'start': np.array(start_times),
        'end': np.array(stop_times),
        'timestamps': (np.array(start_times) + np.array(stop_times)) / 2,
        'image_index': np.array(image_indices).astype(np.int64),
        'timekeys': ["start", "end", "timestamps"],
    }

    # Add image names if available
    if image_names is not None:
        trials_data['image_name'] = image_names

    trials = Interval(**trials_data)

    return trials


def extract_nm1_stim_trials(nwbfile):
    """Extract natural movie one stimulus trials for visual behavior experiments.

    Visual Behavior uses natural_movie_one instead of natural_movie_three.
    Data is extracted from the intervals group.
    """
    # Use h5py to read directly, avoiding extension issues
    with h5py.File(nwbfile.get_metadata()['nwb_file'], 'r') as f:
        # Get natural movie one presentations from intervals
        if 'natural_movie_one_presentations' not in f['intervals']:
            raise ValueError("No natural_movie_one_presentations found in intervals")

        interval_data = f['intervals']['natural_movie_one_presentations']
        start_times = interval_data['start_time'][:]
        stop_times = interval_data['stop_time'][:]
        frame_numbers = interval_data['movie_frame_index'][:]

    trials = Interval(
        start=np.array(start_times),
        end=np.array(stop_times),
        timestamps=(np.array(start_times) + np.array(stop_times)) / 2,
        frame_number=np.array(frame_numbers).astype(np.float32).reshape(-1, 1),
        timekeys=["start", "end", "timestamps"],
    )

    return trials


def get_nm1_split(nwbfile):
    """Get natural movie one epochs for visual behavior experiments.

    Visual Behavior uses natural_movie_one with multiple repeats.
    """
    # Use h5py to read directly, avoiding extension issues
    with h5py.File(nwbfile.get_metadata()['nwb_file'], 'r') as f:
        # Get natural movie one presentations from intervals
        if 'natural_movie_one_presentations' not in f['intervals']:
            raise ValueError("No natural_movie_one_presentations found in intervals")

        interval_data = f['intervals']['natural_movie_one_presentations']
        start_times_all = interval_data['start_time'][:]
        stop_times_all = interval_data['stop_time'][:]
        movie_repeats = interval_data['movie_repeat'][:]

    # Group by repeat number
    unique_repeats = np.unique(movie_repeats)

    start_times = []
    end_times = []
    repeat_nums = []

    for repeat_num in unique_repeats:
        mask = movie_repeats == repeat_num
        # Get first frame's start time and last frame's end time for this repeat
        start_times.append(start_times_all[mask].min())
        end_times.append(stop_times_all[mask].max())
        repeat_nums.append(int(repeat_num))

    natural_movie_one_split = Interval(
        start=np.array(start_times),
        end=np.array(end_times),
        mv_start=np.array(start_times),
        repeat_num=np.array(repeat_nums).astype(np.int64),
        timekeys=["start", "end", "mv_start"],
    )
    return natural_movie_one_split


def get_maps():
    cre_line_map = {
        "Cux2-CreERT2/Cux2-CreERT2": Cre_line.CUX2_CREERT2,
        "Cux2-CreERT2/wt": Cre_line.CUX2_CREERT2,
        "Emx1-IRES-Cre/wt": Cre_line.EXM1_IRES_CRE,
        "Fezf2-CreER/wt": Cre_line.FEZF2_CREER,
        "Nr5a1-Cre/wt": Cre_line.NR5A1_CRE,
        "Ntsr1-Cre_GN220/wt": Cre_line.NTSR1_CRE_GN220,
        "Pvalb-IRES-Cre/wt": Cre_line.PVALB_IRES_CRE,
        "Rbp4-Cre_KL100/wt": Cre_line.RBP4_CRE_KL100,
        "Rorb-IRES2-Cre/wt": Cre_line.RORB_IRES2_CRE,
        "Scnn1a-Tg3-Cre/wt": Cre_line.SCNN1A_TG3_CRE,
        "Slc17a7-IRES2-Cre/wt": Cre_line.SLC17A7_IRES2_CRE,
        "Sst-IRES-Cre/wt": Cre_line.SST_IRES_CRE,
        "Tlx3-Cre_PL56/wt": Cre_line.TLX3_CRE_PL56,
        "Vip-IRES-Cre/wt": Cre_line.VIP_IRES_CRE,
    }
    sex_map = {"male": Sex.MALE, "female": Sex.FEMALE}

    vis_area_map = {
        "VISrl": Vis_areas.VIS_RL,
        "VISpm": Vis_areas.VIS_PM,
        "VISal": Vis_areas.VIS_AL,
        "VISam": Vis_areas.VIS_AM,
        "VISp": Vis_areas.VIS_P,
        "VISl": Vis_areas.VIS_L,
    }
    return cre_line_map, sex_map, vis_area_map


def get_depth_mapping(nwbfile):
    depth = nwbfile.get_metadata()["imaging_depth_um"]
    if depth <= 250:
        return Depth_classes.DEPTH_CLASS_1
    elif depth <= 350:
        return Depth_classes.DEPTH_CLASS_2
    elif depth <= 500:
        return Depth_classes.DEPTH_CLASS_3
    elif depth <= 600:
        return Depth_classes.DEPTH_CLASS_4
    else:
        return Depth_classes.DEPTH_CLASS_5


def extract_calcium_traces(nwbfile):
    timestamps, traces = nwbfile.get_dff_traces()
    traces = np.transpose(traces)
    # timestamps = np.array(timestamps).astype(np.float32)
    # traces = np.array(traces.astype(np.float32))

    # estimate sampling rate
    # assert np.std(np.diff(timestamps)) < 1e-5  # less than 10 ns
    sampling_rate = 1 / np.mean(np.diff(timestamps))

    calcium_traces = RegularTimeSeries(
        df_over_f=np.array(traces),
        sampling_rate=sampling_rate,
        domain=Interval(
            np.array([float(timestamps[0])]),
            np.array([float(timestamps[0] + (len(timestamps) - 1) / sampling_rate)]),
        ),
    )

    return calcium_traces


def extract_units(nwbfile):
    roi_ids = nwbfile.get_roi_ids()

    ROI_masks = nwbfile.get_roi_mask()
    unit_positions = get_roi_position(ROI_masks, roi_ids.shape[0])
    unit_area, unit_width, unit_height = get_roi_feats(ROI_masks, roi_ids.shape[0])

    units = ArrayDict(
        id=roi_ids.astype(str),
        imaging_plane_xy=np.array(unit_positions),
        imaging_plane_area=np.array(unit_area),
        imaging_plane_width=np.array(unit_width),
        imaging_plane_height=np.array(unit_height),
    )

    return units


def main():
    # Use argparse to extract two arguments from the command line:
    # input_dir and output_dir
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="/scratch/x3312a02/allenBO/data/visual_behavior")
    parser.add_argument("--output_dir", type=str, default="/scratch/x3312a02/allenBO/data/processed_visual_behavior")
    parser.add_argument("--cache_dir", type=str, default="/scratch/x3312a02/allenBO/data/visual_behavior_cache")

    args = parser.parse_args()

    # Initialize Allen SDK cache
    logging.info(f"Loading Visual Behavior cache from {args.cache_dir}")
    cache = VisualBehaviorOphysProjectCache.from_s3_cache(cache_dir=args.cache_dir)

    # Get behavior session table with metadata
    logging.info("Loading behavior_session_table...")
    behavior_session_table = cache.get_behavior_session_table()
    behavior_session_table = behavior_session_table.reset_index()

    # Get experiment table to map ophys_experiment_id to behavior_session_id
    logging.info("Loading ophys_experiment_table...")
    expt_table = cache.get_ophys_experiment_table()
    expt_table = expt_table.reset_index()

    # Filter behavior sessions for only ones with 'images' in image_set
    if 'image_set' in behavior_session_table.columns:
        images_sessions = behavior_session_table[
            behavior_session_table['image_set'].astype(str).str.contains('images', case=False, na=False)
        ].copy()
        logging.info(f"Found {len(images_sessions)} behavior sessions with 'images' in image_set out of {len(behavior_session_table)} total")
    else:
        logging.warning("'image_set' column not found in behavior_session_table, processing all sessions")
        images_sessions = behavior_session_table.copy()

    # Get behavior_session_ids that have images
    valid_behavior_session_ids = set(images_sessions['behavior_session_id'].dropna().astype(int))

    # Filter experiments that belong to these behavior sessions
    if 'behavior_session_id' in expt_table.columns:
        images_only = expt_table[expt_table['behavior_session_id'].isin(valid_behavior_session_ids)].copy()
        logging.info(f"Found {len(images_only)} ophys experiments matching filtered behavior sessions")
    else:
        logging.warning("'behavior_session_id' column not found in experiment table")
        images_only = expt_table.copy()

    # Normalize dtypes
    for col in ("ophys_experiment_id", "ophys_session_id", "behavior_session_id"):
        if col in images_only.columns:
            images_only[col] = pd.to_numeric(images_only[col], errors="coerce").astype("Int64")
    for col in ("behavior_session_id",):
        if col in images_sessions.columns:
            images_sessions[col] = pd.to_numeric(images_sessions[col], errors="coerce").astype("Int64")

    db = DatasetBuilder(
        raw_folder_path=args.input_dir,
        processed_folder_path=args.output_dir,
        # metadata for dataset
        experiment_name="allen_visual_behavior_ophys",
        origin_version="v2",
        derived_version="0.0.1",
        source="https://allensdk.readthedocs.io/en/latest/visual_behavior_optical_physiology.html",
        description="This dataset includes experiments from "
        "Allen Institute Visual Behavior Ophys with natural images stimulus (image_set='images').",
    )

    # Find all Visual Behavior NWB files in the input directory
    nwb_files = find_files_by_extension(args.input_dir, ".nwb")

    for count, file_path in enumerate(nwb_files):
        logging.info(f"Processing file {count}: {file_path}")
        # FOR TESTING!!!!
        # if count >= 10:
        #    break

        try:
            # Extract ophys_experiment_id from filename (e.g., visual_behavior_behavior_ophys_experiment_775614751.nwb)
            filename = os.path.basename(file_path)
            if 'experiment_' in filename:
                experiment_id_str = filename.split('experiment_')[1].replace('.nwb', '')
                ophys_experiment_id = int(experiment_id_str)
            else:
                logging.warning(f"Cannot extract experiment_id from filename: {filename}, skipping")
                continue

            # Check if this experiment is in the filtered table (image_set='images')
            if ophys_experiment_id not in images_only['ophys_experiment_id'].values:
                logging.info(f"Skipping experiment {ophys_experiment_id}: not in image_set='images'")
                continue

            # Get metadata from experiment table
            expt_row = images_only[images_only['ophys_experiment_id'] == ophys_experiment_id].iloc[0]

            # Get behavior_session_id and corresponding session metadata
            behavior_session_id = expt_row.get('behavior_session_id', None)
            if behavior_session_id and behavior_session_id in images_sessions['behavior_session_id'].values:
                session_row = images_sessions[images_sessions['behavior_session_id'] == behavior_session_id].iloc[0]
            else:
                session_row = None

            # Load NWB file using wrapper
            nwbfile = VisualBehaviorNWBWrapper(file_path)

        except OSError as e:
            if "truncated file" in str(e) or "Unable to synchronously open file" in str(e):
                logging.error(f"SKIPPING corrupted/truncated file: {file_path}")
                logging.error(f"Error: {e}")
                logging.error("This file needs to be re-downloaded.")
                continue
            else:
                raise
        except Exception as e:
            logging.error(f"SKIPPING file due to error: {file_path}")
            logging.error(f"Error: {e}")
            continue

        try:
            with db.new_session() as session:

                session_meta_data = nwbfile.get_metadata()
                cre_line_map, sex_map, vis_area_map = get_maps()

                # Get metadata from behavior_session_table and experiment table (more reliable)
                # Priority: session_row > expt_row > nwb metadata

                # Get sex with fallback
                sex_str = "unknown"
                if session_row is not None:
                    sex_str = session_row.get('sex', sex_str)
                sex_str = expt_row.get('sex', sex_str)
                sex_str = session_meta_data.get("sex", sex_str)
                sex = sex_map.get(sex_str, Sex.UNKNOWN)

                # Get cre_line from tables - use first value if not found
                cre_line_str = "unknown"
                if session_row is not None:
                    cre_line_str = session_row.get('cre_line', cre_line_str)
                cre_line_str = expt_row.get('cre_line', cre_line_str)
                cre_line_str = session_meta_data.get("cre_line", cre_line_str)
                if cre_line_str in cre_line_map:
                    cre_line = cre_line_map[cre_line_str]
                else:
                    # Use first cre line as default if not found
                    cre_line = Cre_line.CUX2_CREERT2

                # Get target area from experiment table (ophys-specific)
                target_area_str = expt_row.get('targeted_structure', session_meta_data.get("targeted_structure", "VISp"))
                target_area = vis_area_map.get(target_area_str, Vis_areas.VIS_P)

                # Get imaging depth from experiment table (ophys-specific)
                imaging_depth = expt_row.get('imaging_depth', session_meta_data.get("imaging_depth_um", 375.0))

                subject = SubjectDescription(
                    id=str(ophys_experiment_id),
                    species=Species.MUS_MUSCULUS,
                    sex=sex,
                    cre_line=cre_line,
                    depth=str(imaging_depth),
                    depth_class=get_depth_mapping(nwbfile),
                    target_area=target_area,
                )

                session.register_subject(subject)

                recording_date = session_meta_data["session_start_time"]
                sortset_id = str(ophys_experiment_id)

                # register session
                session.register_session(
                    id=str(ophys_experiment_id),
                    recording_date=recording_date,
                    task=Task.DISCRETE_VISUAL_CODING,
                )

                calcium_traces = extract_calcium_traces(nwbfile)
                units = extract_units(nwbfile)

                # Visual Behavior uses natural_images instead of drifting_gratings
                natural_images = extract_natural_images_trials(nwbfile)
                # Visual Behavior uses natural_movie_one instead of natural_movie_three
                natural_movie_one = extract_nm1_stim_trials(nwbfile)

                session.register_sortset(id=sortset_id, units=units)

                data = Data(
                    calcium_traces=calcium_traces,
                    units=units,
                    natural_images=natural_images,
                    natural_movie_one=natural_movie_one,
                    domain=calcium_traces.domain,
                )

                session.register_data(data)

                # split and register trials into train, validation and test
                # Split natural images trials (static images)
                train_trials, valid_trials, test_trials = natural_images.split(
                    [0.7, 0.1, 0.2], shuffle=True, random_seed=42
                )

                # Get natural movie one epochs and split
                natural_movie_one_split = get_nm1_split(nwbfile)
                nm1_train_trials, nm1_valid_trials, nm1_test_trials = (
                    natural_movie_one_split.split([0.8, 0.1, 0.1], shuffle=False)
                )

                data.natural_movie_one_epochs = natural_movie_one_split

                session.register_split("train", train_trials | nm1_train_trials)
                session.register_split("valid", valid_trials | nm1_valid_trials)
                session.register_split("test", test_trials | nm1_test_trials)

                # stim_trials.allow_split_mask_overlap()

                # save data to disk
                session.save_to_disk()

                logging.info(f"Successfully processed experiment {ophys_experiment_id}")

        except Exception as e:
            logging.error(f"Error processing experiment {ophys_experiment_id} from {file_path}")
            logging.error(f"Error: {e}")
            import traceback
            logging.error(traceback.format_exc())
        finally:
            # Close the NWB file
            try:
                nwbfile.close()
            except:
                pass

    # all sessions added, finish by generating a description file for the entire dataset
    db.finish()


if __name__ == "__main__":
    main()
