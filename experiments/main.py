import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
from scipy.spatial import distance_matrix
from plot_code import plotting
from analysis import library
num_A = 15
num_B = 4
library.create_delete_data_folder()
A,B = library.generate_points(num_A,num_B,0,"circle",2,scaler=1)
#plotting.scatter(A,B)


#for dim 0
library.execute_files("./data/A_pairs_dim0.txt","./data/AuB_pairs_dim0.txt",'./data/A_dist_mat_dim0.txt','./data/AuB_dist_mat_dim0.txt',threshold)

#for dim 1
library.execute_files("./data/A_pairs_dim1.txt","./data/im_A_AuB_pairs_dim1.txt",'./data/A_dist_mat_dim1.txt','./data/im_A_AuB_dist_mat_dim1.txt')

A_dim0,_= library.extract_dims('./data/A_pairs_dim0.txt')

AuB_dim0,_ = library.extract_dims('./data/AuB_pairs_dim0.txt')

_,A_dim1 = library.extract_dims('./data/A_pairs_dim1.txt')

_,AuB_dim1 = library.extract_dims("./data/im_A_AuB_pairs_dim1.txt")


#diff = library.comput_diff(A_dim1,AuB_dim1)

radii = library.extract_radii(A_dim1,AuB_dim1)

#A = np.loadtxt('./data/A.txt')
#B = np.loadtxt('./data/B.txt')

plotting.plot_board_images(radii, A_dim1,AuB_dim1,A,B)
#library.plot_dim0_per(A_dim0,AuB_dim0)

#library.single_barcodeDiagram(1+num_A,A_dim0,AuB_dim0)