from functools import partial
import multiprocessing
import os
from pathlib import Path
from tqdm import tqdm

from omegaconf import OmegaConf
import pandas as pd

import tools as T

# %%
'''
Common analysis functions to get list of subdir, and their cfg
'''
def walkdir(walk_dir):
    '''
    Tree walk through all subdirectories and returns directories with ".hydra/".

    Good when glob.glob() doesn't work due to unstructured directories.
    '''
    l_subdir = T.os.listdir(walk_dir, join=True, isdir=True)
    l_subdir = sorted([subdir for subdir in l_subdir if os.path.basename(subdir)[0]!='.']) # Exclude hidden directory

    l_dir = []
    for subdir in l_subdir:
        if os.path.exists(os.path.join(subdir, '.hydra')):
            l_dir.append(subdir)
        else:
            l_dir.extend(walkdir(subdir))
    return l_dir

def overrides_to_dict(listconfig):
    d = {}
    for cfg in listconfig:
        key, value = cfg.split('=')
        d[key]=value
    return d

def load_cfg(subdir):
    subdir = Path(subdir)
    assert (subdir/'.hydra').exists(), f'the subdir ({subdir}) of cfg.sweep_dir does not have ".hydra" directory'

    # Load full configuration
    cfg = OmegaConf.load(subdir/'.hydra/config.yaml')
    cfg = OmegaConf.to_container(cfg, resolve=False)
    cfg = T.unnest_dict(cfg)

    # Load overrides
    cfg_overrides = OmegaConf.load(Path(subdir)/'.hydra/overrides.yaml')
    cfg_overrides = overrides_to_dict(cfg_overrides)

    return cfg, cfg_overrides

def filter_independent_variables(df):
    unique_var = {}
    for column in df.columns:
        try:  # Unhashable values raise Error
            cfg_list = df[column].unique().tolist()
        except:
            cfg_list = df[column].astype(str).unique().tolist()

        if len(cfg_list) > 1:
            unique_var[column] = cfg_list
        
    # If subdir is included from get_sweep_cfg(include_subdir=True), remove it
    if 'subdir' in unique_var.keys():
        del unique_var['subdir']

    return unique_var

def get_sweep_cfg(dir_list, include_subdir=False, multiprocess=False):
    if multiprocess:
        with multiprocessing.Pool() as p:
            l_cfg = p.map(load_cfg, tqdm(dir_list))
    else:
        l_cfg = [load_cfg(d) for d in tqdm(dir_list)]
    l_cfg, l_overrides = zip(*l_cfg)

    df_cfg = pd.DataFrame(l_cfg)
    df_overrides = pd.DataFrame(l_overrides)

    if include_subdir:
        l_subdir = [os.path.basename(d) for d in dir_list]
        df_overrides['subdir'] = l_subdir

    return df_cfg, df_overrides

# %%
'''
File load functions over sweep
'''
def load_magic_file(filepath, load_f):
    if os.path.exists(filepath):
        return load_f(filepath)
    else:
        print(f'missing: {filepath}')
        return {}

def get_sweep_files(dir_list, filename, load_f=partial(load_magic_file, load_f=T.load_pickle), multiprocess=False):
    """
    Load pickles in each directory and return a dataframe

    Parameters
    ----------
    dir_list : list of str, indicating sweep subdirectories. 
    filename: str, indicating the filename to load. e.g. 'scores.p', 'result.p'.
        Can be a "directory/filename"
    multiprocess: bool, if True, use multiprocessing to load files.

    Returns
    -------
    df : pd.DataFrame of shape (n_subdirs, ...)
    """
    dir_list = [Path(subdir)/filename for subdir in dir_list]
    if multiprocess:
        with multiprocessing.Pool() as p:
            l_files = p.map(load_f, tqdm(dir_list))
    else:
        l_files = [load_f(d) for d in tqdm(dir_list)]

    return l_files

