# Optimizing Chi-Square Computation for Binary Star Models
print('importing libraries')
# Import Required Libraries
import numpy as np
import bottleneck as bn
import os
import shutil
import tempfile
import time
import matplotlib.pyplot as plt
from astropy.table import Table, join, vstack, hstack
from astropy.io import fits, ascii
import multiprocessing as mp
from functools import partial, lru_cache
import multiprocessing as mp
from tqdm import tqdm
import sys
import warnings
warnings.filterwarnings("ignore")

# Import parallel processing tools
from concurrent.futures import ProcessPoolExecutor
try:
    from joblib import Parallel, delayed, Memory
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False
    print("joblib not found. Install with: pip install joblib")

# Import Numba for JIT compilation
try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    print("numba not found. Install with: pip install numba")

# Import tqdm for progress tracking
try:
    from tqdm import tqdm
    from tqdm.notebook import tqdm as tqdm_notebook
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("tqdm not found. Install with: pip install tqdm")

# set OG data dir
model_data_dir = '/Users/alex/BRISTOL/recent_stuff_from_nodes/files_for_transfer'
print('Model grid data dir', model_data_dir)

FLOAT64 = 8
FLOAT32 = 4
TIME_BLOCK_SIZE = 200
TRACKS_PER_BLOCK = 4
DISK_RESERVE_BYTES = 10_000_000_000

def check_memory_budget(required_bytes, label, safety_fraction=0.85):
    """Raise MemoryError if required_bytes exceeds the safe share of available RAM."""
    import psutil
    available = psutil.virtual_memory().available
    limit = available * safety_fraction
    print(f"[memory] {label}: need {required_bytes/1e9:.2f} GB, "
          f"available {available/1e9:.2f} GB (limit {limit/1e9:.2f} GB)")
    if required_bytes > limit:
        raise MemoryError(
            f"{label} needs ~{required_bytes/1e9:.1f} GB but only {limit/1e9:.1f} GB is safe to use. "
            f"Close other applications or reduce the number of processes.")

def max_safe_processes(per_star_bytes, safety_fraction=0.85):
    """Largest number of worker processes whose estimated peak fits in available RAM."""
    import psutil
    spare = psutil.virtual_memory().available * safety_fraction
    return max(0, int(spare // per_star_bytes)) if spare > 0 else 0


def make_prior_factors(deltas, valid):
    """Prepare float64 prior factors without expanding them to the full grid."""
    shape = valid.shape
    if len(shape) != 5 or any(len(delta) != shape[i] for i, delta in enumerate(deltas)):
        raise ValueError("Prior axes must match the five dimensions of the validity grid")
    sums = tuple(np.sum(delta, dtype=np.float64) * (np.prod(shape) // shape[i])
                 for i, delta in enumerate(deltas))
    counts = np.sum(valid, axis=4, dtype=np.int64)
    top_sum = np.sum(
        counts * deltas[1][None, :, None, None] * deltas[2][None, None, :, None],
        dtype=np.float64,
    )
    if not np.isfinite(top_sum) or top_sum <= 0 or any(not np.isfinite(s) or s <= 0 for s in sums):
        raise ValueError("Prior grid has no positive, finite normalization")
    return deltas, sums, top_sum


def prior_block(valid_block, metal_index, factors):
    """Compute one metallicity/time block of the original float64 prior."""
    deltas, sums, top_sum = factors
    top = deltas[1][None, :, None, None, None] * deltas[2][None, None, :, None, None]
    theta = top * valid_block
    theta *= deltas[0][metal_index] / sums[0]
    theta /= top_sum
    theta *= deltas[3][None, None, None, :, None] / sums[3]
    theta *= 1.0 / sums[4]
    return theta


def sum_prior(valid, factors):
    """Sum the prior in bounded blocks, including every metallicity."""
    total = 0.0
    for metal_index in range(valid.shape[0]):
        for start in range(0, valid.shape[4], TIME_BLOCK_SIZE):
            block = valid[metal_index:metal_index + 1, :, :, :, start:start + TIME_BLOCK_SIZE]
            total += np.sum(prior_block(block, metal_index, factors), dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Prior grid has no positive, finite total")
    return total


def check_disk_budget(directory, required_bytes):
    free = shutil.disk_usage(directory).free
    if free < required_bytes + DISK_RESERVE_BYTES:
        raise OSError(
            f"Need {required_bytes / 1e9:.2f} GB of temporary disk space plus "
            f"a {DISK_RESERVE_BYTES / 1e9:.0f} GB reserve; {free / 1e9:.2f} GB is free.")


def save_sparse_chi_sq(chi_sq, output_path, chunk_size=1_000_000, timings=None):
    """Save finite chi-squared values in the existing sparse NPZ format."""
    started = time.perf_counter()
    if chi_sq.ndim != 5 or not chi_sq.flags.c_contiguous:
        raise ValueError("chi-squared grid must be a C-contiguous five-dimensional array")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    flat = chi_sq.reshape(-1)
    count = sum(np.count_nonzero(np.isfinite(flat[start:start + chunk_size]))
                for start in range(0, flat.size, chunk_size))
    output_dir = os.path.dirname(os.path.abspath(output_path))
    sparse_bytes = count * (chi_sq.ndim * np.dtype(np.int64).itemsize + chi_sq.dtype.itemsize)
    check_disk_budget(output_dir, 2 * sparse_bytes + 64_000_000)
    with tempfile.TemporaryDirectory(prefix=".chi-sparse-", dir=output_dir) as temp_dir:
        indices = np.lib.format.open_memmap(
            os.path.join(temp_dir, "indices.npy"), mode="w+", dtype=np.int64,
            shape=(count, chi_sq.ndim))
        values = np.lib.format.open_memmap(
            os.path.join(temp_dir, "values.npy"), mode="w+", dtype=chi_sq.dtype,
            shape=(count,))
        offset = 0
        for start in range(0, flat.size, chunk_size):
            block = flat[start:start + chunk_size]
            local_indices = np.flatnonzero(np.isfinite(block))
            end = offset + len(local_indices)
            for axis, coordinates in enumerate(np.unravel_index(local_indices + start, chi_sq.shape)):
                indices[offset:end, axis] = coordinates
            values[offset:end] = block[local_indices]
            offset = end
        indices.flush()
        values.flush()
        archive = os.path.join(temp_dir, "chis.npz")
        if timings is not None:
            timings["Sparse preparation"] = time.perf_counter() - started
        compression_start = time.perf_counter()
        np.savez_compressed(archive, indices=indices, values=values, shape=chi_sq.shape)
        del indices, values
        os.replace(archive, output_path)
        if timings is not None:
            timings["NPZ compression and write"] = time.perf_counter() - compression_start

# This guard is required for multiprocessing to work properly
if __name__ == '__main__':
    # Load model grid and validation mask (standard way...)
    # Memory-mapped: the 65 GB grid stays on disk and only the blocks being processed are read into RAM
    MODEL = np.load(os.path.join(model_data_dir, 'model_grid_full_size.dat'), mmap_mode='r')
    VALID = np.load(os.path.join(model_data_dir, 'valid_grid_full_size.dat'), mmap_mode='r')
    if MODEL.shape[:-1] != VALID.shape:
        raise ValueError("Model grid and validity grid shapes do not match")
    prior_block_cells = int(np.prod(VALID.shape[1:4])) * min(TIME_BLOCK_SIZE, VALID.shape[4])
    check_memory_budget(VALID.nbytes + 2 * prior_block_cells * FLOAT64, "Prior preparation")

    # read compressed .npz grid of models and validation mask
    # data = np.load('model_grid_full_size.npz')
    # MODEL = data['MODEL']
    # VALID = data['VALID']

    print(f"MODEL shape: {MODEL.shape}")
    print(f"VALID shape: {VALID.shape}")
    
    # Load the master table and other necessary data
    # This is a simplified version - you may need to adjust according to your actual data loading process
    try:
        # Read in observational data
        #Obs_Data_Table = ascii.read(os.path.join(original_data_dir, '../../abund_data/X_Fe_table_3.dat'), delimiter='&')
        #param_mass_table = ascii.read(os.path.join(original_data_dir, '../../abund_data/param_mass_table.dat'), format='latex')
        
        #full_obs_data_table = join(param_mass_table, Obs_Data_Table, keys='stars')
        
        #cristallo_data = ascii.read(os.path.join(original_data_dir, '../../abund_data/Cristallo_2016.dat'))
        #goswami_2020_data = ascii.read(os.path.join(original_data_dir, '../../abund_data/Gos_Rat_Gos_2020.dat'))
        #goswami_2021_data = ascii.read(os.path.join(original_data_dir, '../../abund_data/Gos_Rat_Gos_CEMPs_2021.dat'))
        #DeCastro_Roriz = ascii.read(os.path.join(original_data_dir, '../../abund_data/DeCastro_Roriz_Table.dat'))

        #SAGA_MP = ascii.read(os.path.join(original_data_dir, '../../abund_data/SAGA_metalpoor_heavies_APTable.dat'))
        #SAGA_MR = ascii.read(os.path.join(original_data_dir, '../../abund_data/SAGA_metalrich_heavies_APTable.dat'))
    
        #Hallakoun_data = ascii.read(os.path.join('/Users/alex/BRISTOL/recent_stuff_from_nodes/abund_data/Hallakoun_candidates.dat'))

        # Stack all tables
        #master_table = vstack([full_obs_data_table, cristallo_data, goswami_2020_data, goswami_2021_data, DeCastro_Roriz], join_type='inner') # SAGA_MP, SAGA_MR
        master_table = None #Hallakoun_data
        # names of the observed elements
        obs_names = np.array(['C','C_sig','FeH','FeH_sig','Sr','Sr_sig','Y','Y_sig','Zr','Zr_sig','Nb','Nb_sig','Mo','Mo_sig','Ru','Ru_sig','Ba','Ba_sig','La','La_sig','Ce','Ce_sig','Pr','Pr_sig','Nd','Nd_sig','Sm','Sm_sig','Eu','Eu_sig','Dy','Dy_sig','Pb','Pb_sig'])
        
        print(f"Loaded master_table with {len(master_table)} rows")       
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Will need to recreate all arrays from the original notebook.")

    # If arrays are missing, recreate them from the original notebook
    # This is a simplified version that recreates the core arrays needed for computation

    # Define split_surf_file function (needed for parameter creation)
    def split_surf_file(surf_file):
        """
        from file string, extract
        model name,
        metallicity, 
        AGB mass
        inital mass
        final mass
        """
        model_name = surf_file.split('/')[-1][12:]
        metalZ = model_name.split('_')[-1][1:]
        AGB_mass = model_name.split('_')[-2][3:] 
        init_mass = (model_name.split('_')[0][1]+'.'+model_name.split('_')[0][3:5])
        final_mass = (model_name.split('_')[1][1]+'.'+model_name.split('_')[1][3:5])
        return metalZ, AGB_mass, init_mass, final_mass

    # Define create_delta function
    def create_delta(input_list):
        """
        Create delta array for given input list - allows computation of grid cell volume
        """
        delta_list = []
        for i in range(len(input_list)-1):
            diff = (float(input_list[i+1]) - float(input_list[i])) / 2
            delta_list.append(diff)
        delta_list.insert(0, delta_list[0])
        return np.array(delta_list)

    # Load surface files list
    list_surf_files = np.genfromtxt(os.path.join(model_data_dir, 'list_surface_files_full'), dtype=str)

    # Generate indices
    split = [split_surf_file(sf) for sf in list_surf_files if split_surf_file(sf) is not None]

    # Select unique indices
    unique = [list(np.unique(spl)) for spl in np.array(split).T]

    # Convert unique values to floats
    # Convert Z values to floats
    metal_Z = []
    for z in unique[0]:
        capZ = np.log10(float('0.'+z)/0.0142)
        metal_Z.append(capZ)
    metal_Z = np.array(metal_Z)

    # Convert agb values to floats
    agb_masses = []
    for m_agb in unique[1]:
        value = float(m_agb[0] + '.' + m_agb[-1])
        agb_masses.append(value)
    agb_masses = np.array(agb_masses)

    # Convert initial and final masses to floats
    initial_masses = []
    for m_initial in unique[2]:
        value = float(m_initial)
        initial_masses.append(value)
    initial_masses = np.array(initial_masses)

    final_masses = []
    for m_final in unique[3]:
        value = float(m_final)
        final_masses.append(value)
    final_masses = np.array(final_masses)

    # Create delta arrays for the grid
    delta_metal_Z = create_delta(metal_Z)
    delta_m_agb = create_delta(agb_masses)
    delta_m_init = create_delta(initial_masses)
    delta_m_final = create_delta(final_masses)
    delta_time = np.ones(VALID.shape[4], dtype=np.float64)

    prior_factors = make_prior_factors(
        (delta_metal_Z, delta_m_agb, delta_m_init, delta_m_final, delta_time), VALID)
    prior_sum = sum_prior(VALID, prior_factors)
    print(f"Prior grid shape: {VALID.shape} (computed in float64 blocks)")


def get_star_params(table_in_question, star_index):
    star_name = table_in_question['stars'][star_index]
    # parse observed abunds and errors into array
    obs_data = [table_in_question['C'][star_index],   table_in_question['C_sig'][star_index],   # C
                table_in_question['FeH'][star_index], table_in_question['FeH_sig'][star_index], # (Fe)
                table_in_question['Sr'][star_index],  table_in_question['Sr_sig'][star_index],  # Sr
                table_in_question['Y'][star_index],   table_in_question['Y_sig'][star_index],   # Y
                table_in_question['Zr'][star_index],  table_in_question['Zr_sig'][star_index],  # Zr
                table_in_question['Nb'][star_index],  table_in_question['Nb_sig'][star_index],  # Nb
                table_in_question['Mo'][star_index],  table_in_question['Mo_sig'][star_index],  # Mo
                table_in_question['Ru'][star_index],  table_in_question['Ru_sig'][star_index],  # Ru
                table_in_question['Ba'][star_index],  table_in_question['Ba_sig'][star_index],  # Ba
                table_in_question['La'][star_index],  table_in_question['La_sig'][star_index],  # La
                table_in_question['Ce'][star_index],  table_in_question['Ce_sig'][star_index],  # Ce
                table_in_question['Pr'][star_index],  table_in_question['Pr_sig'][star_index],  # Pr
                table_in_question['Nd'][star_index],  table_in_question['Nd_sig'][star_index],  # Nd
                table_in_question['Sm'][star_index],  table_in_question['Sm_sig'][star_index],  # Sm
                table_in_question['Eu'][star_index],  table_in_question['Eu_sig'][star_index],  # Eu
                table_in_question['Dy'][star_index],  table_in_question['Dy_sig'][star_index],  # Dy
                table_in_question['Pb'][star_index],  table_in_question['Pb_sig'][star_index]]  # Pb
    # surface parameters
    logg = table_in_question['logg'][star_index]
    e_logg = table_in_question['e_logg'][star_index]
    Teff = table_in_question['Teff'][star_index]
    e_Teff = table_in_question['e_Teff'][star_index]
    log_Teff = np.log10(Teff); log_e_Teff = (e_Teff**2/(Teff*np.log10(e_Teff))**2)**(1/2)
    FeH = table_in_question['FeH'][star_index]
    eFeH = table_in_question['FeH_sig'][star_index]
# -------------------------------
    # add a flag for classification purposes
    flag = 'empty'
    # identify elemental groups for classification purposes
    ls = bn.nanmean([table_in_question['Sr'][star_index],table_in_question['Y'][star_index],
                     table_in_question['Zr'][star_index]])#, table_in_question['Nb'][star_index]
                     #table_in_question['Mo'][star_index]])#,table_in_question['Ru'][star_index]])
    hs = bn.nanmean([table_in_question['Ba'][star_index],table_in_question['La'][star_index],
                     table_in_question['Ce'][star_index],#table_in_question['Pr'][star_index],
                     table_in_question['Nd'][star_index]])    

    C_enhanced = table_in_question['C'][star_index] > 0.50 # or 0.70? # or 0.50?
    Metal_Poor = table_in_question['FeH'][star_index] < -1.00
    Eu = table_in_question['Eu'][star_index]
    
    dash_s = (hs - Eu > 0.50) and hs > 0.90 ## Beers + Christlieb 2005 / Jorissen 2016
    #dash_s = (hs > 1.00) and (hs - Eu > 0.50) ## Sivarani 2006
    #dash_s = (hs > 1.00) and (hs - Eu > 0.00) and (Eu < 1.00) ## Jonsell 2006
    #dash_s = (hs - Eu > 0.00) and hs > 0.90 ## Abate 2016
    
    dash_rs = (hs - Eu < 0.50) and (hs - Eu > 0.10) ## Beers + Christlieb 2005 / Jorissen 2016
    #dash_rs = (hs > 0.0) and (hs < 0.50) ## Sivarani 2006
    #dash_rs = (Eu > 1.00) and (hs > 1.00) and (hs - Eu > 0.0) ## Abate 2016
    #dash_rs = (Eu > 1.00) and (hs - Eu > 0.0) and (hs - Eu < 1.0) ## Hansen 2019
    
    #dash_r = table_in_question['Eu'][star_index] > 1.00 ## Beers + Christlieb 2005
    dash_r = Eu > 1.00 and hs < 0.0 ## Abate 2016
    
    ## CEMP: [C/Fe] ≥ 0.7
    ## CEMP-r/s: [Ba/Fe] ≥ 1.0, [Eu/Fe] ≥ 1.0
    ## i) 0.0 ≤ [Ba/Eu] ≤ 1.0 and/or 0.0 ≤ [La/Eu] ≤ 0.7;
    ## CEMP-s: [Ba/Fe] ≥ 1.0
    ## i.) [Eu/Fe] < 1.0, [Ba/Eu] > 0.0 and/or [La/Eu] > 0.5;
    ## ii.) [Eu/Fe] ≥ 1.0, [Ba/Eu] > 1.0 and/or [La/Eu] > 0.7.

    ## CAMILLA'S CRITERION BASED ON SR AND BA -- LS AND HS
    #CEMP-no [Sr/Ba] > 0.75 New classification
    #if C_enhanced and Metal_Poor and (ls - hs > 0.75): # Hansen 2019
    #    flag = 'CEMP-no'
    #if C_enhanced and Metal_Poor and hs < 0.0: # Beers + Christlieb 2005 / Jorissen 2016
    #    flag = 'CEMP-no'
    ## THE ORDER OF THESE MATTERS
    #if C_enhanced and Metal_Poor and (ls < -1.5): # Hansen 2019
    #    flag = 'CEMP-r'
    #if C_enhanced and Metal_Poor and dash_r: 
    #    flag = 'CEMP-r'
    if C_enhanced and Metal_Poor and (ls - hs > -0.60) and (ls - hs < 0.60): # Hansen 2019
        flag = 'CEMP-s'
    #elif C_enhanced and Metal_Poor and (ls - hs > -1.5) and (ls - hs < -0.5): # Hansen 2019
    #    flag = 'CEMP-r/s'
    elif C_enhanced and Metal_Poor and dash_rs: 
        flag = 'CEMP-r/s'
    elif C_enhanced and Metal_Poor and dash_s: 
        flag = 'CEMP-s'
    ## add flag for CH stars as those at higher metallicities but share same characteristics
    elif Metal_Poor and C_enhanced: # ...? These stars are metal poor, but not SO carbon enriched... this is tough, some could be r/s?
        flag = 'CH'
    # Karinkuzhi's strong / weak Ba star criterion:
    elif np.isfinite(FeH) and not Metal_Poor and (ls > 0.2 or (hs > 0.2 and not C_enhanced)):
        if ls > 0.8 or hs > 0.8:
            flag = 'SBa'
        elif (ls > 0.2 and ls < 0.8) or (hs > 0.2 and hs < 0.8):
            flag = 'WBa'
# -------------------------------
    ## assign masses based on observations
    ## or from previous population studies
    for col_name in table_in_question.columns:
        if col_name == 'vis':   
            m_star = table_in_question['vis'][star_index]
            e_m_star = table_in_question['e_vis'][star_index]
        # for tagged Barium stars, avg mass is ~2.50
        # -- doing this for these stars almost guarantees a fit. we don't want to start with a mass constraint
        elif flag == 'WBa' or flag == 'SBa':
            m_star = np.nan # 2.50
            e_m_star = np.nan # 1.00
        # CEMP stars, avg mass is ~0.80
        elif flag == 'CEMP-s' or flag == 'CEMP-r/s' or flag == 'CH':
            m_star = np.nan # 0.80
            e_m_star = np.nan # 1.00
        # if not, give it a nan
        else:
            m_star = np.nan #1.50
            e_m_star = np.nan #1.50
# -------------------------------
    # element names (skip errors in names list)
    obs_names_I_ = obs_names[0:-1:2]
    obs_elems_nums = [6,38,39,40,41,42,44,56,57,58,59,60,62,63,66,82]    
    # observed abundances and errors go into obs_data array
    obs_elems = obs_data[0:-1:2]
    obs_errrs = obs_data[1::2]
    # collect observational data and uncertanties in arrays
    # skip Fe (index 1) in these lists...
    obs_names_II = []
    obs_elems_II = []
    obs_errrs_II = []
    for i in range(len(obs_elems)): 
        if i != 1:
            obs_names_II.append(obs_names_I_[i])
            obs_elems_II.append(obs_elems[i])
            obs_errrs_II.append(obs_errrs[i])
    #print('Collect observational data for the star in an array')
    X_obs = np.concatenate([[FeH,log_Teff,logg,m_star],obs_elems_II])
    X_sig = np.concatenate([[eFeH,log_e_Teff,e_logg,e_m_star],obs_errrs_II])
            
    return star_name, obs_names_II, obs_elems_nums, obs_elems_II, obs_errrs_II, X_obs, X_sig, flag

# Function to calculate statistics for each parameter
def get_stats(values, weights):
    # Normalize weights
    weights = weights / np.sum(weights)
    # Calculate mean
    mean = np.sum(values * weights)
    # Calculate median (50th percentile)
    cumsum = np.cumsum(weights[np.argsort(values)])
    median = values[np.argsort(values)][np.searchsorted(cumsum, 0.5)]
    # Calculate 16th and 84th percentiles (68% confidence interval)
    p16 = values[np.argsort(values)][np.searchsorted(cumsum, 0.16)]
    p84 = values[np.argsort(values)][np.searchsorted(cumsum, 0.84)]
    
    return mean, median, p16, p84


def write_parameter_stats(star_name, metal_Z, agb_masses, initial_masses, final_masses, 
                         prob_Z, prob_magb, prob_mi, prob_mf,
                         metal_stats, agb_stats, mi_stats, mf_stats,
                         best_model_params=None, stats_dir=None):
    
    if stats_dir is None:
        stats_dir = os.path.join('./statistics_numba_FULL_GRID')
    os.makedirs(stats_dir, exist_ok=True)

    # Create output filename in statistics directory
    outfile = os.path.join(stats_dir, f'parameter_stats_{star_name}.txt')
    # do the writing
    with open(outfile, 'w') as f:
        f.write(f'Parameter Statistics for {star_name}\n')
        f.write('=' * 50 + '\n\n')
        # Write metallicity stats
        f.write('Metallicity [Fe/H]\n')
        f.write('-' * 20 + '\n')
        f.write(f'Mean: {metal_stats[0]:.3f}\n')
        f.write(f'Median: {metal_stats[1]:.3f}\n')
        f.write(f'68% confidence interval: [{metal_stats[2]:.3f}, {metal_stats[3]:.3f}]\n')
        f.write('Probability distribution:\n')
        for z, p in zip(metal_Z, prob_Z):
            f.write(f'{z:.3f}: {p:.3e}\n')
        f.write('\n')
        # Write AGB mass stats  
        f.write('AGB Mass (M⊙)\n')
        f.write('-' * 20 + '\n')
        f.write(f'Mean: {agb_stats[0]:.3f}\n')
        f.write(f'Median: {agb_stats[1]:.3f}\n')
        f.write(f'68% confidence interval: [{agb_stats[2]:.3f}, {agb_stats[3]:.3f}]\n')
        f.write('Probability distribution:\n')
        for m, p in zip(agb_masses, prob_magb):
            f.write(f'{m:.3f}: {p:.3e}\n')
        f.write('\n')
        # Write initial mass stats
        f.write('Initial Mass (M⊙)\n') 
        f.write('-' * 20 + '\n')
        f.write(f'Mean: {mi_stats[0]:.3f}\n')
        f.write(f'Median: {mi_stats[1]:.3f}\n')
        f.write(f'68% confidence interval: [{mi_stats[2]:.3f}, {mi_stats[3]:.3f}]\n')
        f.write('Probability distribution:\n')
        for m, p in zip(initial_masses, prob_mi):
            f.write(f'{m:.3f}: {p:.3e}\n')
        f.write('\n')
        # Write final mass stats
        f.write('Final Mass (M⊙)\n')
        f.write('-' * 20 + '\n') 
        f.write(f'Mean: {mf_stats[0]:.3f}\n')
        f.write(f'Median: {mf_stats[1]:.3f}\n')
        f.write(f'68% confidence interval: [{mf_stats[2]:.3f}, {mf_stats[3]:.3f}]\n')
        f.write('Probability distribution:\n')
        for m, p in zip(final_masses, prob_mf):
            f.write(f'{m:.3f}: {p:.3e}\n')
        f.write('\n')
        # Write mass ratio and accreted mass stats from individual accepted models
        if best_model_params is not None:
            metallicity_vals = best_model_params['metallicity']
            initial_m_vals = best_model_params['initial_mass']
            agb_m_vals = best_model_params['agb_mass']
            final_m_vals = best_model_params['final_mass']
            probs_vals = best_model_params['probabilities']
            # Compute mass ratio for each model
            mass_ratios = initial_m_vals / agb_m_vals  # Element-wise division
            f.write('Mass Ratio (M_initial / M_AGB)\n')
            f.write('-' * 20 + '\n')
            f.write(f'Mean: {np.average(mass_ratios, weights=probs_vals):.3f}\n')
            f.write(f'Median: {np.median(mass_ratios):.3f}\n')
            ratios_16 = np.percentile(mass_ratios, 16)
            ratios_84 = np.percentile(mass_ratios, 84)
            f.write(f'68% confidence interval: [{ratios_16:.3f}, {ratios_84:.3f}]\n')
            f.write('Probability distribution:\n')
            for ratio, p in zip(mass_ratios, probs_vals):
                f.write(f'{ratio:.3f}: {p:.3e}\n')
            f.write('\n')
            # Compute accreted mass for each model
            accreted_m = final_m_vals - initial_m_vals
            f.write('Accreted Mass (M_final - M_initial) (M⊙)\n')
            f.write('-' * 20 + '\n')
            f.write(f'Mean: {np.average(accreted_m, weights=probs_vals):.3f}\n')
            f.write(f'Median: {np.median(accreted_m):.3f}\n')
            accr_16 = np.percentile(accreted_m, 16)
            accr_84 = np.percentile(accreted_m, 84)
            f.write(f'68% confidence interval: [{accr_16:.3f}, {accr_84:.3f}]\n')
            f.write('Probability distribution:\n')
            for acc_mass, p in zip(accreted_m, probs_vals):
                f.write(f'{acc_mass:.3f}: {p:.3e}\n')


## 4. Implement Numba for Just-in-Time Compilation    
@nb.njit(parallel=True)
def compute_residuals_and_sum_numba(model_data, obs_data, sig_weights, valid_mask):
    """
    Compute squared residuals AND sum them in one pass using Numba
    This avoids creating the large intermediate residuals array
    """
    shape = model_data.shape[:-1]  # All dimensions except last
    result = np.zeros(shape, dtype=np.float32)
    
    # Use parallel loops for better performance
    for i in nb.prange(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                for l in range(shape[3]):
                    for m in range(shape[4]):
                        if not valid_mask[i, j, k, l, m]:
                            result[i, j, k, l, m] = np.inf
                            continue
                            
                        chi_sum = 0.0
                        valid_count = 0
                        
                        for n in range(model_data.shape[-1]):
                            model_val = model_data[i, j, k, l, m, n]
                            obs_val = obs_data[n]
                            sig_weight = sig_weights[n]
                            
                            # Skip NaN values
                            if (not np.isnan(model_val) and 
                                not np.isnan(obs_val) and 
                                not np.isnan(sig_weight) and
                                sig_weight != 0.0):
                                
                                diff = model_val - obs_val
                                residual_sq = (diff / sig_weight) ** 2
                                chi_sum += residual_sq
                                valid_count += 1
                        
                        # Set result based on whether we have valid data
                        if valid_count > 0:
                            result[i, j, k, l, m] = chi_sum
                        else:
                            result[i, j, k, l, m] = np.inf
                            
    return result

@nb.njit(parallel=True)
def compute_residuals_numba(model_data, obs_data, sig_weights):
    """
    Compute squared residuals using Numba for acceleration
    
    Parameters:
    -----------
    model_data : numpy.ndarray
        Model data array
    obs_data : numpy.ndarray
        Observed data array
    sig_weights : numpy.ndarray
        Sigma * weights array
        
    Returns:
    --------
    numpy.ndarray
        Squared residuals
    """
    # Get the shape of the model data
    shape = model_data.shape
    result = np.empty(shape, dtype=np.float32)
    
    # Use parallel loops for better performance
    for i in nb.prange(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                for l in range(shape[3]):
                    for m in range(shape[4]):
                        for n in range(shape[5]):
                            # Handle NaN values
                            if np.isnan(model_data[i,j,k,l,m,n]) or np.isnan(obs_data[n]) or np.isnan(sig_weights[n]):
                                result[i,j,k,l,m,n] = np.nan
                            else:
                                # Compute squared residual
                                diff = model_data[i,j,k,l,m,n] - obs_data[n]
                                result[i,j,k,l,m,n] = (diff / sig_weights[n]) ** 2
                                
    return result
    

# Add this after defining your Numba functions
def warmup_numba_functions():
    """Pre-compile Numba functions with representative data"""
    print("Warming up Numba functions...")
    
    # Create dummy arrays with the same shape/dtype as your real data
    dummy_model = np.random.random((6, 4, 4, 4, 100, 20)).astype(np.float32)
    dummy_obs = np.random.random(20).astype(np.float32)
    dummy_weights = np.random.random(20).astype(np.float32)
    dummy_mask = np.random.choice(a=[False, True], size=(6, 4, 4, 4, 100))
    # Force compilation
    _ = compute_residuals_numba(dummy_model, dummy_obs, dummy_weights)
    print("Numba warmup complete.")


def grid_blocks(shape):
    for metal in range(shape[0]):
        for start in range(0, shape[4], TIME_BLOCK_SIZE):
            yield metal, (slice(metal, metal + 1), slice(None), slice(None),
                          slice(None), slice(start, min(start + TIME_BLOCK_SIZE, shape[4])))


def best_chi_indices(chis, flat_indices, limit=5000):
    """Keep the smallest chi values, breaking ties by grid index."""
    if len(chis) > limit:
        cutoff = np.partition(chis, limit - 1)[limit - 1]
        below = np.flatnonzero(chis < cutoff)
        tied = np.flatnonzero(chis == cutoff)
        tie_order = np.argsort(flat_indices[tied])[:limit - len(below)]
        selected = np.concatenate((below, tied[tie_order]))
    else:
        selected = np.arange(len(chis))
    return selected[np.lexsort((flat_indices[selected], chis[selected]))]


def stream_chi_statistics(chi_sq, valid, factors, prior_total, timings=None):
    """Calculate likelihoods, marginals and selected models in bounded blocks."""
    started = time.perf_counter()
    chi_min = np.inf
    for _, index in grid_blocks(chi_sq.shape):
        chi_min = min(chi_min, np.nanmin(chi_sq[index]))
    if timings is not None:
        timings["Find minimum chi-squared"] = time.perf_counter() - started
    if not np.isfinite(chi_min):
        return None

    started = time.perf_counter()
    like_sum = 0.0
    marginal_sums = [np.zeros(n, dtype=np.float64) for n in chi_sq.shape[:4]]
    for metal, index in grid_blocks(chi_sq.shape):
        like = np.exp(-0.5 * (chi_sq[index] - chi_min))
        like_sum += np.nansum(like, dtype=np.float64)
        marginal_sums[0][metal] += np.sum(like, dtype=np.float64)
        for axis in range(1, 4):
            axes = tuple(i for i in range(5) if i != axis)
            marginal_sums[axis] += np.sum(like, axis=axes, dtype=np.float64)

    # The original full-grid likelihood and its normalization use float32.
    like_sum = np.float32(like_sum)
    if not np.isfinite(like_sum) or like_sum <= 0:
        raise ValueError("Likelihood normalization is not positive and finite")
    if timings is not None:
        timings["Likelihood and marginals"] = time.perf_counter() - started

    started = time.perf_counter()
    best_flat = np.empty(0, dtype=np.int64)
    best_chis = np.empty(0, dtype=np.float32)
    best_probs = np.empty(0, dtype=np.float64)
    threshold_count = 0
    log_prior_total = np.log(prior_total)
    for metal, index in grid_blocks(chi_sq.shape):
        block = chi_sq[index]
        like_norm = np.exp(-0.5 * (block - chi_min)) / like_sum
        theta = prior_block(valid[index], metal, factors)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.log(theta, out=theta)
        theta -= log_prior_total
        np.exp(theta, out=theta)
        theta *= like_norm
        threshold_count += np.count_nonzero(
            np.isfinite(block) & np.isfinite(theta) & (theta > 1e-20) & valid[index])

        candidates = np.flatnonzero((theta > 1e-20) & (block < np.inf))
        if not len(candidates):
            continue
        block_chis = block.reshape(-1)[candidates]
        selected = best_chi_indices(block_chis, candidates)
        candidates = candidates[selected]
        block_chis = block_chis[selected]
        coords = list(np.unravel_index(candidates, block.shape))
        coords[0] += metal
        coords[4] += index[4].start
        flat = np.ravel_multi_index(tuple(coords), chi_sq.shape)
        probs = theta.reshape(-1)[candidates]
        best_flat = np.concatenate((best_flat, flat))
        best_chis = np.concatenate((best_chis, block_chis))
        best_probs = np.concatenate((best_probs, probs))
        selected = best_chi_indices(best_chis, best_flat)
        best_flat, best_chis, best_probs = best_flat[selected], best_chis[selected], best_probs[selected]

    count = min(5000, threshold_count)
    if timings is not None:
        timings["Probability and selection"] = time.perf_counter() - started
    if count == 0:
        return None
    best_flat, best_chis, best_probs = best_flat[:count], best_chis[:count], best_probs[:count]
    coords = np.array(np.unravel_index(best_flat, chi_sq.shape)).T
    order = np.argsort(-best_probs)
    marginals = tuple(marginal_sums[i] * factors[0][i] / factors[1][i] for i in range(4))
    return coords[order, 4], coords[order, :4], best_chis[order], best_probs[order], marginals


def process_grid_blocks(model, valid, metal_mask, obs, sig_weights, factors, prior_total, output_path=None):
    """Store chi-squared on disk and process one bounded block at a time."""
    total_start = time.perf_counter()
    timings = {"Model block reads and copies": 0.0, "Chi-squared calculation": 0.0}
    directory = os.path.dirname(os.path.abspath(output_path)) if output_path else os.getcwd()
    os.makedirs(directory, exist_ok=True)
    check_disk_budget(directory, int(np.prod(valid.shape)) * np.dtype(np.float32).itemsize + 64_000_000)
    with tempfile.TemporaryDirectory(prefix=".chi-grid-", dir=directory) as temp_dir:
        started = time.perf_counter()
        chi_sq = np.lib.format.open_memmap(
            os.path.join(temp_dir, "chis.npy"), mode="w+", dtype=np.float32, shape=valid.shape)
        chi_sq.fill(np.inf)
        timings["Initialize chi-squared file"] = time.perf_counter() - started
        for metal in range(valid.shape[0]):
            if not metal_mask[metal]:
                continue
            for agb in range(valid.shape[1]):
                for initial in range(valid.shape[2]):
                    started = time.perf_counter()
                    track_valid = valid[metal, agb, initial]
                    active_tracks = np.flatnonzero(np.any(track_valid, axis=1))
                    timings["Model block reads and copies"] += time.perf_counter() - started
                    for start in range(0, len(active_tracks), TRACKS_PER_BLOCK):
                        started = time.perf_counter()
                        tracks = active_tracks[start:start + TRACKS_PER_BLOCK]
                        model_block = np.empty(
                            (len(tracks), 1, 1, 1, valid.shape[4], model.shape[-1]), dtype=np.float32)
                        valid_block = np.ascontiguousarray(track_valid[tracks]).reshape(
                            len(tracks), 1, 1, 1, valid.shape[4])
                        for position, final in enumerate(tracks):
                            model_block[position, 0, 0, 0] = model[metal, agb, initial, final]
                        timings["Model block reads and copies"] += time.perf_counter() - started
                        started = time.perf_counter()
                        block_chis = compute_residuals_and_sum_numba(model_block, obs, sig_weights, valid_block)
                        for position, final in enumerate(tracks):
                            chi_sq[metal, agb, initial, final] = block_chis[position, 0, 0, 0]
                        timings["Chi-squared calculation"] += time.perf_counter() - started
        started = time.perf_counter()
        chi_sq.flush()
        timings["Flush chi-squared file"] = time.perf_counter() - started
        if output_path:
            save_sparse_chi_sq(chi_sq, output_path, timings=timings)
        results = stream_chi_statistics(chi_sq, valid, factors, prior_total, timings=timings)
        del chi_sq
    print("Per-star processing timings (seconds):")
    for label, seconds in timings.items():
        print(f"  {label}: {seconds:.2f}")
    print(f"  Total grid processing: {time.perf_counter() - total_start:.2f}")
    return results


def compute_chi_sq_numba(star_index, save_chis=False, save_models=True, save_stats=True,
                         histogram_path=None):
    """Complete Numba-optimized version that computes chi-squared directly"""
    start_time = time.perf_counter()
    
    # Get star parameters
    star_name, obs_names_II, obs_elems_nums, obs_elems_II, obs_errrs_II, X_obs, X_sig, type_flag = get_star_params(master_table, star_index)
    print(star_name)
    # Efficient NaN handling
    nan_mask = np.isnan(X_obs)
    len_nans = np.sum(nan_mask)
    non_nan_obs_length = len(X_obs) - len_nans
    
    # Handle NaN uncertainties
    nan_sig_mask = np.isnan(X_sig) & ~np.isnan(X_obs)
    X_sig = X_sig.copy()
    X_obs = X_obs.copy()
    X_sig[nan_sig_mask] = X_obs[nan_sig_mask] / 2
    X_obs[nan_sig_mask] = 0.00
    
    # Metallicity constraint
    arr_metal = np.array([-2.1522884, -1.6751671, -1.1522883, -0.6751671, -0.3741371, -0.15228835])
    if X_obs[0] < arr_metal[0]:
        metal_VALID = np.array([True, True, True, False, False, False])
    else:
        metal_VALID = (np.abs(arr_metal - X_obs[0]) < 4.0 * X_sig[0])
    
    # Create weights array
    weights = np.ones(len(X_obs))
    weights[:3] = 3./non_nan_obs_length
    
    for i, w in enumerate([1.5, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]):
        if 4+i < len(weights):
            weights[4+i] = w
    
    #print('Computing chi-squared directly using optimized Numba...')
    
    # Prepare arrays for Numba
    X_obs_array = np.ascontiguousarray(X_obs, dtype=np.float32)
    X_sig_weights = np.ascontiguousarray(X_sig * weights, dtype=np.float32)
    
    output_path = os.path.join('./ENTER_CHIS_DIRECTORY', f'{star_name}_chis.npz') if save_chis else None
    result = process_grid_blocks(MODEL, VALID, metal_VALID, X_obs_array, X_sig_weights,
                                 prior_factors, prior_sum, output_path)
    if result is None:
        print(f"No valid models found for {star_name}")
        return np.array([]), np.array([]), np.array([]), np.array([])
    models, tracks, chis, probs, marginals = result
    prob_Z, prob_magb, prob_mi, prob_mf = marginals
    
    # Check if we have any models before writing
    if len(models) == 0:
        print(f'No valid models found for {star_name} - skipping model/stats output')
        return models, tracks, chis, probs
    
    # write out best tracks and model numbers to a file
    tracks_and_mods = np.zeros((len(models),5),dtype=int)
    tracks_and_mods[:,0:4] = tracks
    tracks_and_mods[:,4] = models

    if save_models == True:
        #print('saving models')
        models_dir = os.path.join('./ENTER_MODELS_DIRECTORY')
        os.makedirs(models_dir, exist_ok=True)
        np.savetxt(os.path.join(models_dir, f'best_tracks_and_models_{star_name}_numba.dat'), tracks_and_mods, fmt='%i')

    # always write out histogram data to a file
    #print('Writing out best models for plotting histograms')
    lines = []
    for model_idx in range(min(3, len(tracks))):
        z_idx, agb_idx, init_idx, final_idx = tracks[model_idx]
        lines.append(
            f'{star_name}  0.{unique[0][z_idx]} {unique[1][agb_idx][0]}.{unique[1][agb_idx][-1]} '
            f'{unique[2][init_idx]} {unique[3][final_idx]} {X_obs[0]:.3f} {type_flag}\n')
    if histogram_path is None:
        hist_dir = os.path.join('./ENTER_HISTOGRAMS_DIRECTORY')
        os.makedirs(hist_dir, exist_ok=True)
        histogram_path = os.path.join(hist_dir, '?????.dat')
        with tempfile.TemporaryDirectory(prefix='.hist-star-', dir=hist_dir) as temp_dir:
            temp_path = os.path.join(temp_dir, 'histogram.dat')
            with open(temp_path, 'w') as hist_file:
                hist_file.writelines(lines)
            os.replace(temp_path, histogram_path)
    else:
        with open(histogram_path, 'a') as hist_file:
            hist_file.writelines(lines)

    # Calculate statistics
    metal_stats = get_stats(metal_Z, prob_Z)
    agb_stats = get_stats(agb_masses, prob_magb)
    mi_stats = get_stats(initial_masses, prob_mi)
    mf_stats = get_stats(final_masses, prob_mf)
    
    # Save parameter statistics
    if save_stats:
        try:
            # Build best_model_params dictionary from accepted models for derived quantities
            # tracks shape: (n_accepted, 4) where each row is (z_idx, agb_idx, track_idx, final_idx)
            # models shape: (n_accepted,) with initial mass grid indices
            best_model_params = {
                'metallicity': np.array([metal_Z[tracks[i, 0]] for i in range(len(tracks))]),
                'agb_mass': np.array([agb_masses[tracks[i, 1]] for i in range(len(tracks))]),
                'initial_mass': np.array([initial_masses[tracks[i, 2]] for i in range(len(tracks))]),
                'final_mass': np.array([final_masses[tracks[i, 3]] for i in range(len(tracks))]),
                'probabilities': probs
            }
        
            stats_dir = os.path.join('./ENTER_STATISTICS_DIRECTORY')
            write_parameter_stats(star_name, metal_Z, agb_masses, initial_masses, final_masses,
                             prob_Z, prob_magb, prob_mi, prob_mf,
                             metal_stats, agb_stats, mi_stats, mf_stats,
                             best_model_params=best_model_params,
                             stats_dir=stats_dir)
            #print(f'Saved statistics for {star_name} to {stats_dir}')
        except Exception as e:
            print(f'Error saving statistics for {star_name}: {e}')
    
    end_time = time.perf_counter()
    print(f"Numba function completed in {end_time - start_time:.2f} seconds")
    
    return models, tracks, chis, probs


def process_star_with_progress(args):
    """Star processing with explicit progress reporting"""
    star_index, warmup_done, progress_queue, *histogram_paths = args
    histogram_path = histogram_paths[0] if histogram_paths else None
    
    if not warmup_done:
        warmup_numba_functions()
    
    start_time = time.perf_counter()
    star_name = master_table['stars'][star_index]
    
    try:
        # Send progress update at start
        if progress_queue:
            progress_queue.put(f"Starting {star_name}")
        
        models, tracks, chis, probs = compute_chi_sq_numba(
            star_index, save_chis=True, save_models=True, save_stats=True, histogram_path=histogram_path)
        
        processing_time = time.perf_counter() - start_time
        
        result = {
            'star_name': star_name,
            'star_index': star_index,
            'processing_time': processing_time,
            'status': 'success',
            'num_models': len(models),
            'best_chi': chis[0] if len(chis) > 0 else None
        }
        
        # Send completion update
        if progress_queue:
            progress_queue.put(f"Completed {star_name} in {processing_time:.1f}s")
        
        return result
        
    except Exception as e:
        processing_time = time.perf_counter() - start_time
        
        result = {
            'star_name': star_name,
            'star_index': star_index,
            'processing_time': processing_time,
            'status': 'failed',
            'error': str(e)
        }
        
        if progress_queue:
            progress_queue.put(f"Failed {star_name}: {str(e)}")
        
        return result


def process_all_stars_parallel_with_progress(num_processes=None):
    """Process stars sequentially while keeping the existing progress reporting."""
    #if num_processes is None:
    #    num_processes = 1
    #if num_processes != 1:
    #    raise ValueError("Use one worker until peak RAM and disk usage have been validated")

    if len(master_table) == 0:
        raise ValueError("The observation table contains no stars")
    block_cells = int(np.prod(VALID.shape[1:4])) * min(TIME_BLOCK_SIZE, VALID.shape[4])
    block_bytes = block_cells * MODEL.shape[-1] * MODEL.dtype.itemsize
    per_star_bytes = VALID.nbytes + 4 * block_bytes + 128 * block_cells + 512_000_000
    safe = max_safe_processes(per_star_bytes)
    if safe < 1:
        raise MemoryError(
            f"Estimated working buffers need {per_star_bytes / 1e9:.2f} GB; "
            "not enough available RAM to process even one star. "
            "Close other applications or reduce TIME_BLOCK_SIZE.")
    print(f"[memory] Estimated working buffers: {per_star_bytes/1e9:.2f} GB (not a hard limit)")
    print("[memory] Memory-mapped file pages can increase process RSS substantially beyond this estimate.")
    if num_processes not in (None, 1):
        print(f"Requested {num_processes} workers, but processing is currently sequential.")
    print(f"Processing {len(master_table)} stars sequentially")

    all_results = []
    hist_dir = './hist_numba_FULL_GRID_TEST_OUT'
    os.makedirs(hist_dir, exist_ok=True)
    hist_out_file = os.path.join(hist_dir, '?????.dat')
    with tempfile.TemporaryDirectory(prefix='.hist-run-', dir=hist_dir) as temp_dir:
        histogram_path = os.path.join(temp_dir, 'histogram.dat')
        with open(histogram_path, 'w'):
            pass
        for star_index in tqdm(range(len(master_table)), desc="Overall Progress"):
            result = process_star_with_progress((star_index, True, None, histogram_path))
            all_results.append(result)
            if result["status"] == "failed":
                print(f"Failed {result['star_name']}: {result['error']}")
        if all(result["status"] == "success" for result in all_results):
            os.replace(histogram_path, hist_out_file)
            print(f"Replaced histogram file: {hist_out_file}")
        else:
            print(f"Histogram was not replaced because one or more stars failed: {hist_out_file}")
    
    # Summarize results
    successful = [r for r in all_results if r['status'] == 'success']
    failed = [r for r in all_results if r['status'] == 'failed']
    
    print(f"\n\nProcessing Summary:")
    print(f"- Successfully processed: {len(successful)} stars")
    print(f"- Failed: {len(failed)} stars")
    
    if successful:
        avg_time = sum(r['processing_time'] for r in successful) / len(successful)
        print(f"- Average processing time per star: {avg_time:.2f} seconds")
        print(f"- Total processing time: {sum(r['processing_time'] for r in successful):.2f} seconds")
    return all_results

# how many CPU cores does this machine have?
import multiprocessing
num_cores = multiprocessing.cpu_count()
print(f"Number of CPU cores available: {num_cores}")

if __name__ == '__main__':
    ### run the parallelized process on the full master_table sample
    all_results = process_all_stars_parallel_with_progress(num_processes=1)
    #print(process_all_stars_parallel_with_progress(num_processes=2))

