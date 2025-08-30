# File 1: Save this code as 'spice_utils.py'
# ---------------------------------------------------
# This module contains the function to calculate the position of Solar Orbiter.

import spiceypy
import datetime
import os
import urllib.request
import ssl
import pandas as pd
import numpy as np

def download_kernel(url, local_path):
    """Helper function to download a file if it doesn't exist."""
    if not os.path.exists(local_path):
        print(f"Downloading {os.path.basename(local_path)}...")
        try:
            context = ssl._create_unverified_context()
            with urllib.request.urlopen(url, context=context) as response, open(local_path, 'wb') as out_file:
                out_file.write(response.read())
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return False
    return True

def get_solo_distance_au(datetimes_list):
    """
    Calculates the distance of Solar Orbiter from the Sun for a list of dates.

    This function handles the download and loading of the necessary SPICE kernels,
    calculates the distance for each provided timestamp, and then unloads the kernels.

    Args:
        datetimes_list (list or array): A list or array of datetime objects
                                        (standard Python or numpy.datetime64).

    Returns:
        numpy.ndarray: An array of distances from the Sun in Astronomical Units (AU),
                       corresponding to each input date.
    """
    # --- 1. Settings and Kernel Downloads ---
    kernels_url = "https://spiftp.esac.esa.int/data/SPICE/SOLAR-ORBITER/kernels/"
    metakernel_path = "mk/solo_ANC_soc-flown-mk_V111_20250723_002.tm"
    metakernel_local_path = os.path.join("kernels", "mk", os.path.basename(metakernel_path))

    kernel_dirs = ["lsk", "sclk", "fk", "ik", "pck", "spk", "mk"]
    for d in kernel_dirs:
        os.makedirs(os.path.join("kernels", d), exist_ok=True)

    if not download_kernel(kernels_url + metakernel_path, metakernel_local_path):
        print("FATAL ERROR: Could not download the metakernel.")
        return None

    lsk_url = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls"
    lsk_local = os.path.join("kernels", "lsk", "naif0012.tls")
    if not download_kernel(lsk_url, lsk_local):
        print("FATAL ERROR: Could not download the LSK kernel.")
        return None
    spiceypy.furnsh(lsk_local)
    
    # --- 2. Metakernel Parsing and Loading ---
    print("Parsing metakernel and loading all necessary kernels...")
    in_kernels_to_load_block = False
    with open(metakernel_local_path, 'r') as f:
        for line in f:
            line = line.strip()
            if 'KERNELS_TO_LOAD' in line:
                in_kernels_to_load_block = True
                continue
            if in_kernels_to_load_block:
                if line.startswith(')'):
                    in_kernels_to_load_block = False
                    break
                try:
                    kernel_file_path = line.split("'")[1]
                    cleaned_path = kernel_file_path.replace('$KERNELS/', '').replace('../..', '').strip('/')
                    download_url = kernels_url + cleaned_path
                    parts = [p for p in cleaned_path.split('/') if p]
                    local_path = os.path.join("kernels", *parts)
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    if download_kernel(download_url, local_path):
                        spiceypy.furnsh(local_path)
                except IndexError:
                    continue
    
    print("All kernels loaded successfully.")

    # --- 3. Position Calculation ---
    time_utc_strings = pd.to_datetime(datetimes_list).strftime("%Y-%m-%dT%H:%M:%S").tolist()
    et_array = [spiceypy.utc2et(s) for s in time_utc_strings]

    positions, _ = spiceypy.spkpos(
        targ="SOLAR ORBITER",
        et=et_array,
        ref="ECLIPJ2000",
        abcorr="NONE",
        obs="SUN"
    )

    distances_km = np.linalg.norm(positions, axis=1)
    distances_au = spiceypy.convrt(distances_km, 'KM', 'AU')

    # --- 4. Cleanup and Return Result ---
    print("Calculation complete. Unloading kernels.")
    spiceypy.kclear()
    
    return distances_au