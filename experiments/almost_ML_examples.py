from tensorflow import keras
from tensorflow.keras.utils import to_categorical # it's red but okay
import numpy as np
from keras.datasets import mnist, cifar100
import matplotlib.pyplot as plt
import library
import plotting
import generate_data
import pipeline

library.create_delete_data_folder()
A,B = generate_data.load_ML_data("mnist")
pipeline.ML_pipeline(A,B,"MNIST",1)

"""
library.create_delete_data_folder()

A,B = generate_data.load_ML_data("mnist")
threshold = 10
print("ehi")

library.


library.execute_files("./data/A_pairs_dim0.txt","./data/im_A_AuB_pairs_dim0.txt",'./data/A_dist_mat_dim0.txt','./data/im_A_AuB_dist_mat_dim0.txt',threshold)
print("after dim 0")
library.execute_files("./data/A_pairs_dim1.txt","./data/im_A_AuB_pairs_dim1.txt",'./data/A_dist_mat_dim1.txt','./data/im_A_AuB_dist_mat_dim1.txt',threshold)
print("after dim 1")
A_dim0,_,= library.extract_dims('./data/A_pairs_dim0.txt')
AuB_dim0,_, = library.extract_dims("./data/im_A_AuB_pairs_dim0.txt")
_,A_dim1 = library.extract_dims('./data/A_pairs_dim1.txt')
_,AuB_dim1 = library.extract_dims('./data/A_pairs_dim1.txt')


fig2, axes2 = plt.subplots(2,2,figsize = (18,9))
#plotting.plot_3d_subplot(axes2,A,B)

plotting.barcode_3d(axes2,A_dim0,AuB_dim0,0)
plotting.barcode_3d(axes2,A_dim1,AuB_dim1,1)
fig2.savefig("MNIST_mixup.pdf")
plt.show()
"""