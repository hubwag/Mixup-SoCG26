import plotting
from ..analysis import library
from ..datagen import generate_data
import matplotlib.pyplot as plt
from ..analysis import pipeline_stats as pp
from ..analysis import pipeline
from mixup_barcode_plots import plot_mixup_barcode

import numpy as np
import logging
import pickle

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO)

library.create_delete_data_folder()


def load_from_file(filename):
  with open(filename, 'rb') as file:
      return pickle.load(file)


A,B = load_from_file('c:/work/mnist01.pickle')

A = A[:1000]
B = B[:100]

r, bs = pp.pipeline_stats(A, B, max_dim=1)

for i, x in enumerate(bs):
    if x.size == 0:
        continue
    mean_perc_1 = pp.get_persistence_stats(x).mean_mixup_perc
    
    x**=2
    plot_mixup_barcode(x)
    mean_perc_2 = pp.get_persistence_stats(x).mean_mixup_perc
    print(mean_perc_1, mean_perc_2)
    plt.savefig('mnist_01_deg{i}.pdf')
    plt.show()

#B = np.zeros((0,3)) # !

#r, bs = pp.pipeline_stats(A, B, max_dim=1)

