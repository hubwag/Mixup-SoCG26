import os
import sys

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from analysis import library
import numpy as np
import plotting


CURVES = False
TOTAL_LAYERS = 5
ALL_LABELS = [0,1,2]
LAYER_DIMENSIONS = [512,256,128,10,3]   
DEGREE = 1

if DEGREE == 0:
    folderpath = "emb_mixup_all_layers_3_labels\\unsampled_deg{}".format(DEGREE)
if DEGREE == 1:
    folderpath = "emb_mixup_all_layers_3_labels\\deg{}".format(DEGREE)

if CURVES:
    path = library.create_folder("cifar10_deg{}_emb_figures".format(DEGREE))
    for LAYER in range(TOTAL_LAYERS):
            layer_path = library.create_subfolder(path,"layer_{}".format(LAYER))
            for mixup_version in ['mean_mixup_perc','total_mixup_perc','total_mixup']:
                mixup_version_path = library.create_subfolder(layer_path,mixup_version)
                for power in [1,2]:
                    power_path = library.create_subfolder(mixup_version_path,"power_{}".format(power))
                    for scaling in [1,LAYER_DIMENSIONS[LAYER]]:
                        library.create_subfolder(power_path,"scale_{}".format(scaling))

    plotting.create_emb_mixup_lines(TOTAL_LAYERS, LAYER_DIMENSIONS, folderpath, ALL_LABELS, DEGREE)


else:
    #plotting.all_combos_mixup_surface_plots(folderpath, DEGREE)
    plotting.create_paper_surfaces()

