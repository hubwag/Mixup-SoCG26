from ..plot_code import plotting
from ..analysis import library
from ..datagen import generate_data
import matplotlib.pyplot as plt
from ..analysis import pipeline_stats as pp
from ..analysis import pipeline

import numpy as np

import logging

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO)

library.create_delete_data_folder()

A = np.loadtxt('two_tori_data/blue_torus.txt')
B = np.loadtxt('two_tori_data/red_torus.txt')

A = A[np.random.permutation(len(A))]
B = B[np.random.permutation(len(B))]

A = np.array(A)[::]
B = np.array(B)[::]


r, bs = pp.pipeline_stats(A, B, max_dim=1)

for i in [0,1]:
    print(i)
    np.savetxt(f'two_tori_data/double_torus_mixup_barcode_500_500_{i}.txt', bs[i])

B = np.zeros((0,3)) # !

r, bs = pp.pipeline_stats(A, B, max_dim=1)

for i in [0,1]:
    print(i)
    np.savetxt(f'two_tori_data/double_torus_UNION_barcode_500_500_{i}.txt', bs[i])
