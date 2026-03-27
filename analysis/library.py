import numpy as np
import sys
import matplotlib.pyplot as plt
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import subprocess
import re
import pathlib
import pickle
import json
import logging
from analysis.barcode_utils import merge_standard_and_image_barcodes

import time

USE_ALTERNATIVE_SOFTWARE = False

def create_delete_data_folder():
    folder_path = pathlib.Path('./data')
    
    # Check if the folder exists and delete it if it does
    if folder_path.exists():
        for child in folder_path.iterdir(): 
            if child.is_file():
                child.unlink()
        folder_path.rmdir()
    
    # Create the folder
    folder_path.mkdir()

    # Create empty files in the folder
    filenames = ["A_dim0.txt", "im_A_AuB_dim0.txt", "A_barcode_pairs.txt", "im_A_AuB_dim1.txt"]
    for filename in filenames:
        file_path = folder_path / filename
        file_path.touch()

def get_Mixup_stats(stats_tuple, path, filename):
    # Combine the path and filename to create the full file path
    full_path = os.path.join(path, filename)

    # Prepare the data as a dictionary
    stats_data = {
        "Total Mixup": stats_tuple.total_mixup,
        "Total Persistence in A": stats_tuple.total_pers,
        "Mixup Percentage": stats_tuple.total_mixup_perc,
        "Mean Mixup Percentage": stats_tuple.mean_mixup_perc
    }

    try:
        # Create and open the file in write mode
        with open(full_path, 'w') as file:
            # Write data in JSON format
            json.dump(stats_data, file, indent=4)
        logging.info(f"File '{filename}' created successfully at '{path}'")        
    except IOError as e:
        logging.warning(f"An error occurred while creating the file: {e}")       


# Adjusting the function to handle the varying spacing between values in different dimensions

def extract_pairs(file_name, max_dim=1):
    with open(file_name, 'r') as file:
        text = file.read()
    # Define regex patterns for different dimensions
    dim_patterns = [
        r"persistence intervals in dim 0:\s+([\s\S]*?)(?=\npersistence intervals in dim 1:|$)",
        r"persistence intervals in dim 1:\s+([\s\S]*?)(?=\npersistence intervals in dim 2:|$)"
    ]

    if max_dim == 2:
        dim_patterns.append(r"persistence intervals in dim 2:\s+([\s\S]*?)(?=\npersistence intervals in dim 3:|$)")

    # Extract and process dimensions
    results = []
    for i, pattern in enumerate(dim_patterns):
        match = re.search(pattern, text)
        if match:
            # Adjusted regex pattern to correctly handle varying spacing
            intervals = re.findall(r"\[\-?\d*\.?\d+\s*,\s*\-?\d*\.?\d+\)", match.group(1))
            # Extract individual numbers from each pair and convert them to numpy array
            dim_array = np.array([tuple(map(float, pair[1:-1].split(','))) for pair in intervals])
            dim_array /= 2
            results.append(dim_array)

            # Saving files
            base_name = file_name.replace("_pairs", "").replace(".txt", f"_dim{i}.txt")
            #np.savetxt(base_name, dim_array, fmt="%f")
            np.savetxt(base_name, dim_array)

    return results

def extract_radii(A_barcode_pairs,im_A_AuB_barcode_pairs):
    reshaped_arr = A_barcode_pairs.reshape(-1, 2)
    first_elements = reshaped_arr[:, 0]
    A_radii = np.unique(first_elements)
    reshaped_arr = im_A_AuB_barcode_pairs.reshape(-1, 2)
    first_elements = reshaped_arr[:, 0]
    im_radii = np.unique(first_elements)
    radii = np.unique(np.concatenate((A_radii,im_radii)))

    return A_radii,radii

def run_subprocess(command, save_file, label):
    try:
        with open(save_file, 'w') as save:
            print('running:', command)
            result = subprocess.run(command, stdout=save, stderr=subprocess.PIPE, text=True, check=True)
    except subprocess.CalledProcessError as e:
        logging.error(f"Execution for {label} failed with error code {e.returncode}.")
        logging.error(f"Execution for {label} failed with error code {e.returncode}.")            
        logging.error(f"Error message: {e.stderr}")
        sys.exit()

def execute_files(save_file1, save_file2, A, AuB, num_A, num_B, dimension=1, threshold=2):
    """
    Executes ripser-image commands with given parameters and saves outputs to specified files.
    
    :param save_file1: Path to save the first output file.
    :param save_file2: Path to save the second output file.
    :param A: Path to the first input file.
    :param AuB: Path to the second input file.
    :param dimension: Dimension parameter for ripser-image.
    :param threshold: Threshold parameter for ripser-image.
    """    

    # Command for A
    command_A = ['./bin/ripser_hacked', A, '--threshold', str(threshold), '--dim', str(dimension), '--format', 'ripser']
    
    TIME_BEGIN = time.time()
    run_subprocess(command_A, save_file1, "A")
    print("std ripser time:", time.time() - TIME_BEGIN)

    # Command for im A -> AuB    
    command_AuB = ['./bin/ripser_hacked', AuB, '--threshold', str(threshold), '--subfiltration', A, '--dim', str(dimension), '--format', 'ripser']

    TIME_BEGIN = time.time()
    run_subprocess(command_AuB, save_file2, "im A -> AuB")
    print("img ripser time:", time.time() - TIME_BEGIN)

    if not USE_ALTERNATIVE_SOFTWARE:
        return
    else:
        alternate_execute_files(num_A, num_B, dimension)

def alternate_execute_files(num_A, num_B, dimension=1):
    path_soft_NEW = 'C:/Users/hwagner/source/repos/mixup/x64/Release/mixup.exe'
    path_data_NEW = 'C:/work/tst_matrix.raw'
    
    command_NEW = [path_soft_NEW, path_data_NEW, str(num_A+num_B), str(num_A), str(10**6), str(10**6)]

    TIME_BEGIN = time.time()
    run_subprocess(command_NEW, "c:/work/mixer.log", "mixer")
    print("mixer time:", time.time() - TIME_BEGIN)

    mixup_barcodes = np.loadtxt('c:/work/mixup_diag.txt')

    dim = dimension

    results_A = extract_pairs('./data/A_pairs.txt', max_dim=dim)
    results_im_A_AuB = extract_pairs('./data/im_A_AuB_pairs.txt', max_dim=dim)

   
    for d in range(dim+1):
        mine = mixup_barcodes[mixup_barcodes[:, 0]==d]
        mine = mine[:, 1:]
        mine = mine[np.argsort(mine[:, -1])]
        
        theirs = merge_standard_and_image_barcodes(results_A[d], results_im_A_AuB[d], d)
        
        theirs = theirs[:, [0,2,1]]
        theirs = theirs[np.argsort(theirs[:, -1])]        

        print(mine, '\n', theirs)

        assert np.array_equal(mine.round(6), theirs.round(6))

def create_folder(folder_name):
    """
    Creates a folder with the given name in the current working directory.
    
    :param folder_name: Name of the folder to be created.
    :return: The path to the created folder or None if an error occurred.
    """
    try:
        current_directory = os.getcwd()
        folder_path = os.path.join(current_directory, folder_name)
        os.makedirs(folder_path, exist_ok=True)
        logging.info(f"Folder '{folder_name}' created successfully in '{current_directory}'.")        
        return folder_path
    except OSError as e:
        logging.warning(f"Error creating folder '{folder_name}': {e}")        
        return None
    
def execute_extract(num_A, num_B, thresholder=1, dim=1):
    # Execute only once as the data doesn't vary across dimensions
    execute_files("./data/A_pairs.txt", "./data/im_A_AuB_pairs.txt", 
                  './data/A_dist_mat.txt', './data/im_A_AuB_dist_mat.txt', 
                  dimension=dim, threshold=thresholder, num_A=num_A, num_B=num_B)

    # Extract data for dim 0
    results_A = extract_pairs('./data/A_pairs.txt', max_dim=dim)
    results_im_A_AuB = extract_pairs('./data/im_A_AuB_pairs.txt', max_dim=dim)

    return results_A, results_im_A_AuB
    

def get_coordinates_for_barcode_pairs(total,A,is_A = True,len_A =-1,dimension=0):
    '''
    takes in birth death pairs and converts to (b,y),(d,y) and shifts down if mixup or image
    '''
    n=len(A)
    if len_A != -1:
        n = len_A
    
    dist_btw_bars = n/total
    dist_btw_bars = max(dist_btw_bars, 0.1)
    birth_idx = 0
    death_idx = 1

    if dimension == 0:
        A = A[np.argsort(A[:,death_idx]-A[:,birth_idx])]
    
    if is_A:
        y_val = [(i+1)*dist_btw_bars for i in range(len(A))]
        A_pairs = [((x[0],y_val[i]), (x[1],y_val[i])) for i,x in enumerate(A)]
    else:
        down_shift = [(i+1)*dist_btw_bars-dist_btw_bars/5 for i in range(len(A))]
        A_pairs = [((x[0],down_shift[i]), (x[1],down_shift[i])) for i,x in enumerate(A)]
    A_pairs = np.asarray(A_pairs)

    return A_pairs

def calculate_mixup_persistence(A_barcodes,im_AuB_barcodes):
    birth_x = im_AuB_barcodes[:,1,0]
    barocde_y = im_AuB_barcodes[:,0,1]
    death_x = A_barcodes[:,1,0]
    mixup = [((x,y),(z,y)) for x,y,z in zip(birth_x,barocde_y,death_x)]
    mixup = np.asarray(mixup)

    return mixup

def mixup_triples_into_pairs(persistence_triples):
    '''
    takes triples and turns them into (b,d) for A and im_A_AuB
    '''
    if not persistence_triples.size:
        return persistence_triples, persistence_triples
    A_pairs = persistence_triples[:,[0,1]]
    AuB_pairs = persistence_triples[:,[0,2]]
    return A_pairs, AuB_pairs

def reduced_mixup_barcodes(A_barcode, im_AuB_barcode,dimension):    
    combined = merge_standard_and_image_barcodes(A_barcode,im_AuB_barcode,dimension)
    reduced_A,reduced_im = mixup_triples_into_pairs(combined)
    A_barcodes = get_coordinates_for_barcode_pairs(len(reduced_A)+1,reduced_A,True,dimension=dimension)
    im_AuB_barcodes = get_coordinates_for_barcode_pairs(len(reduced_im)+1,reduced_im,False,dimension=dimension)
    kernal_barcode = calculate_mixup_persistence(A_barcodes,im_AuB_barcodes)
    #A_barcodes = A_barcodes / 2
    #im_AuB_barcodes = im_AuB_barcodes/2
    #kernal_barcode = kernal_barcode/2
    
    return A_barcodes, im_AuB_barcodes, kernal_barcode

def load_pickle_files_to_array(directory_path):
    """
    Takes a folder of pickle files and puts the values into a large array
    """
    # Initialize a list to store the contents of the pickle files
    contents_list = []
    
    # List all files in the directory
    files = os.listdir(directory_path)
    
    # Iterate through all files
    for file in files:
        # Check if the file is a pickle file
        if file.endswith('.pickle'):
            # Construct the full file path
            file_path = os.path.join(directory_path, file)
            
            # Open the pickle file and load its contents
            with open(file_path, 'rb') as f:
                contents = pickle.load(f)
                # Append the contents to the list
                contents_list.append(contents)
    
    # Convert the list to a NumPy array
    return contents_list


def create_subfolder(path, folder_name):    
    """    
    Creates a folder with the specified name at the given path.

    Parameters:
    path (str): The path where the folder will be created.
    folder_name (str): The name of the folder to create.

    Returns:
    str: the path to the new folder
    """
    
    # Combine the path and folder name
    full_path = os.path.join(path, folder_name)

    # Check if the folder already exists
    if not os.path.exists(full_path):
        os.makedirs(full_path)  # Create the folder
    return full_path


def sort_filenames_by_label_then_time(filename):
    """
    Sorts the files in a folder by layer, label, then time
    """
    match = re.search(r'label_(\d+).*time_(\d+).*layer_(\d+)', filename)
    if match:
        
        layer_num = int(match.group(3))
        time_num = int(match.group(2))
        label_num = int(match.group(1))
        return (layer_num, label_num, time_num)
    else:
        return (0, 0, 0)  # Default value if the pattern is not found

def ensure_index(lst, index):
    """ Ensure that the list has enough elements to accommodate the given index. """
    while len(lst) <= index:
        lst.append([])

def combine_arrays_from_folder(folder_path):
    """
    Gets the mixup barcodes from the files in their folder, sorts,
    and stores in an array corresponding to their
    layer, label, and time step
    """


    organized_arrays = []  # A list to organize layers, labels, and times

    # Get a list of files in the directory and sort them
    files = os.listdir(folder_path)
    files.sort(key=sort_filenames_by_label_then_time)

    for file in files:
        if file.endswith('.txt'):
            match = re.search(r'label_(\d+).*time_(\d+).*layer_(\d+)', file)
            if match:
                label_num, time_num, layer_num = map(int, match.groups())

                file_path = os.path.join(folder_path, file)

                # Read the file and convert to a numpy array
                with open(file_path, 'r') as f:
                    array_data = f.read()
                    array = np.fromstring(array_data, sep=' ')

                # Resize lists if necessary
                ensure_index(organized_arrays, layer_num)
                ensure_index(organized_arrays[layer_num], label_num)
                ensure_index(organized_arrays[layer_num][label_num], time_num)

                # Organize the array in the structured format
                organized_arrays[layer_num][label_num][time_num] = array

    return organized_arrays

def scale_power_mixup_barcode(mixup_barcode, power, scale):
    """Scales the barcode depending on the power and dimension
    of the layer it is from"""

    mixup_barcode **= power    
    mixup_barcode /= scale
    
    return mixup_barcode

def seconds_to_hours_mins_secs(elapsed_time):
    hours = elapsed_time // 3600
    minutes = (elapsed_time % 3600) // 60
    seconds = elapsed_time % 60

    elapsed_readable = f"{int(hours)} hours, {int(minutes)} minutes, {seconds:.2f} seconds"

    return elapsed_readable

def list_tsv_files(folder_path):
    # List all files in the given folder
    files = os.listdir(folder_path)
    
    # Filter out files that end with .tsv
    tsv_files = [file for file in files if file.endswith('.tsv')]
    
    return tsv_files
