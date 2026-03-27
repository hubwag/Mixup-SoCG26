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
ALL_LABELS = np.array([1,2,0])
TOTAL_LAYERS = 5


path = library.create_folder("emb_mixup_all_layers_3_labels")
_ = library.create_subfolder(path, "deg0")
if DIMENSION == 1:
    _ = library.create_subfolder(path, "deg1")
ALL_E = library.load_pickle_files_to_array("emb/content/embeddings/")


t = 3
layer = 4


start = time.time()
A,B,C = subsampling.collect_embedding_of_selected_labels_by_time_and_layer(ALL_E,ALL_LABELS,t,layer)
#A_filtered, B_filtered, C_filtered = subsampling.points_from_subsampled_indecies(A, A_ind, B, B_ind, C, C_ind)
BuC = np.vstack((B, C))
pipeline.embeddings_pipeline(A, BuC, path, ALL_LABELS, t, layer,DIMENSION)
elapsed_time = time.time() - start
print("layer: {}, label {}, timestep {}, time elapsed {}".format(layer,ALL_LABELS[0],t,elapsed_time))