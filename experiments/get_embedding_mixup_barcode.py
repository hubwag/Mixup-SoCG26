from ..analysis import pipeline
from ..analysis import library
import numpy as np
import matplotlib.pyplot as plt
from ..datagen import subsampling
import time


NUM_LABELS = 3
TOTAL_CLASSES = 3
NUM_CLUSTERS = 100
DIMENSION = 0
ALL_LABELS = np.array([0,1,2])
TOTAL_LAYERS = 5

start = time.time()
path = library.create_folder("experiments/cifar10_emb_mixup_all_layers_3_labels")
_ = library.create_subfolder(path, "unsampled_deg0")
if DIMENSION == 1:
    _ = library.create_subfolder(path, "deg1")
ALL_E = library.load_pickle_files_to_array("experiments/cifar10_embeddings/content/embeddings/")

for i in range(len(ALL_LABELS)):
    LABELS = np.roll(ALL_LABELS,i)
    for layer in range(TOTAL_LAYERS):
        if DIMENSION == 1:
            A_ind, B_ind, C_ind = subsampling.get_subsample_index(ALL_E,LABELS,len(ALL_E)-10,layer,NUM_CLUSTERS)

        for t in range(len(ALL_E)):
            iter_start = time.time()
            A,B,C = subsampling.collect_embedding_of_selected_labels_by_time_and_layer(ALL_E,LABELS,t,layer)
            BuC = np.vstack((B, C))
            if DIMENSION == 1:
                A_filtered, B_filtered, C_filtered = subsampling.points_from_subsampled_indecies(A, A_ind, B, B_ind, C, C_ind)
                BuC = np.vstack((B_filtered,C_filtered))
                A = A_filtered
            pipeline.embeddings_pipeline(A, BuC, path, LABELS, t, layer,DIMENSION)
            end = time.time()
            iter_elapsed_time = end-iter_start
            total_elapsed_time = end-start
            print("layer: {}, label {}, timestep {}".format(layer,LABELS[0],t))
            print("Time Elapsed in this iteration: {}".format(library.seconds_to_hours_mins_secs(iter_elapsed_time)))
            print("Total time elapsed: {}".format(library.seconds_to_hours_mins_secs(total_elapsed_time)))   

