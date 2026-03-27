import os
import sys

# Get the direblue_redctory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from plot_code import plotting, mixup_barcode_plots
from analysis import library
import time
from datagen import generate_data
import matplotlib.pyplot as plt
from datagen import subsampling
from analysis import pipeline_stats as pp
from analysis import pipeline

import numpy as np


# library.create_delete_data_folder()
# DIM = 1
# A = generate_data.load_coordinates_from_txt('extra_data/blue.txt')
# B = generate_data.load_coordinates_from_txt('extra_data/red.txt')
# data_name = 'blue-blue_red'

# pipeline.pipeline_3d_exp(A, B, data_name, dimension = DIM)

# data_name = 'red-red_blue'

# B = generate_data.load_coordinates_from_txt('extra_data/blue.txt')
# A = generate_data.load_coordinates_from_txt('extra_data/red.txt')
# pipeline.pipeline_3d_exp(A, B, data_name,  dimension = DIM)

deg0 = np.loadtxt("blue-blue_red/matched_deg0.txt")
deg1 = np.loadtxt("blue-blue_red/matched_deg1.txt")
with open("mixup_blue_to_red.txt", "r") as file:
    data = file.readlines()

# Remove parentheses and write to a temporary cleaned file
with open("cleaned_data.txt", "w") as cleaned_file:
    for line in data:
        cleaned_file.write(line.replace("(", "").replace(")", ""))

# Load the cleaned file into a NumPy array
deg2 = np.loadtxt("cleaned_data.txt", delimiter=",", dtype=float)
deg2[:, [1,2]] = deg2[:, [2,1]]
path = "blue-blue_red/barcode_3d_blue-blue_red.pdf"
mixup_barcode_plots.plot_mixup_barcode_3d(path, deg0, deg1, deg2/2)

print("hi")
deg0 = np.loadtxt("red-red_blue/matched_deg0.txt")
deg1 = np.loadtxt("red-red_blue/matched_deg1.txt")
with open("mixup_red_blue.txt", "r") as file:
    data = file.readlines()

# Remove parentheses and write to a temporary cleaned file
with open("cleaned_data2.txt", "w") as cleaned_file:
    for line in data:
        cleaned_file.write(line.replace("(", "").replace(")", ""))

# Load the cleaned file into a NumPy array
deg2 = np.loadtxt("cleaned_data2.txt", delimiter=",", dtype=float)
deg2[:, [1,2]] = deg2[:, [2,1]]
path = "red-red_blue/barcode_3d_red-red_blue.pdf"
mixup_barcode_plots.plot_mixup_barcode_3d(path, deg0, deg1, deg2/2)
print('hi2')
