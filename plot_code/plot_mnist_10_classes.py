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


ds = 'mnist'
#ds = 'cifar10'

SZ = 32*32*3 if '10' in ds else 28*28

X = load_from_file(f'c:/work/{ds}_test.pickle')
Y = load_from_file(f'c:/work/{ds}_test_labels.pickle').ravel()

L = 10

X = X.reshape(-1, SZ)

M1 = np.zeros((L, L))
M2 = np.zeros((L, L))

import time

for i in range(L):
    for j in range(L):

      start = time.time()

      #i = 1
      #j = 4

      plt.clf()
      
      A = X[Y==i]
      B = X[Y==j]
      

      r, bs = pp.pipeline_stats(A, B, max_dim=0)      
      x = bs[0]        
      mean_perc_1 = pp.get_persistence_stats(x).mean_mixup_perc
      
      x**=2
      plot_mixup_barcode(x)
      mean_perc_2 = pp.get_persistence_stats(x).mean_mixup_perc

      M1[i,j] = mean_perc_1
      M2[i,j] = mean_perc_2

      print('took', time.time()-start)
      print(i,j, mean_perc_1, mean_perc_2)
      #plt.show()
      #plt.savefig()

      #raise 1
      plt.tight_layout()
      plt.savefig(f'{ds}_barcode_0_deg_labels_{i}_{j}.pdf')
      #raise 0
      #plt.show()

#np.savetxt('_mnist_10x10_1.txt', M1)
#np.savetxt('_mnist_10x10_2.txt', M2)

np.savetxt(f'{ds}_10x10_deg_0_L1.txt', M1)
np.savetxt(f'{ds}_10x10_deg_0_L2.txt', M2)

#B = np.zeros((0,3)) # !

#r, bs = pp.pipeline_stats(A, B, max_dim=1)

