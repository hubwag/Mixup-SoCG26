import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
from scipy.spatial import distance_matrix
from ..analysis import library
from ..plot_code import plotting

library.create_delete_data_folder()

num_A = 10
num_B = 4
iterations = 5
shift = 'horizontal_shift'
threshold = 2+1
max_dim = 1

"""
fig, axes = plt.subplots(2,iterations,figsize =(18,9))
new_vals = np.linspace(-3.5,0,iterations)

for idx,i in enumerate(new_vals):
    A,B = library.linepoints(num_A,num_B,1.5,i,shift)
    library.execute_files("./data/A_pairs_dim0_{}.txt".format(i),"./data/im_A_AuB_pairs_dim0_{}.txt".format(i),'./data/A_dist_mat_dim0.txt','./data/im_A_AuB_dist_mat_dim0.txt',threshold,max_dim)
    A_dim0,_= library.extract_dims('./data/A_pairs_dim0_{}.txt'.format(i))
    AuB_dim0,_ = library.extract_dims("./data/im_A_AuB_pairs_dim0_{}.txt".format(i))
    plotting.scatter_and_barcode(axes,idx,num_A+1,A_dim0,AuB_dim0,A,B,iterations-1,shift)
    #library.multi_scatter(axes,idx,A,B,iterations,shift)

plt.savefig("horizontal_shift.pdf")
plt.show()
"""
A,B = library.generate_points(num_A,num_B,0.2)
#plotting.scatter(A,B)
library.execute_files("./data/A_pairs_dim0.txt","./data/im_A_AuB_pairs_dim0.txt",'./data/A_dist_mat_dim0.txt','./data/im_A_AuB_dist_mat_dim0.txt',threshold,max_dim)
library.execute_files("./data/A_pairs_dim1.txt","./data/im_A_AuB_pairs_dim1.txt",'./data/A_dist_mat_dim0.txt','./data/im_A_AuB_dist_mat_dim0.txt',threshold,max_dim)

A_dim0,_= library.extract_dims('./data/A_pairs_dim0.txt')
AuB_dim0,_ = library.extract_dims("./data/im_A_AuB_pairs_dim0.txt")
_,A_dim1= library.extract_dims('./data/A_pairs_dim1.txt')
_,AuB_dim1 = library.extract_dims("./data/im_A_AuB_pairs_dim1.txt")

plotting.single_barcode_scatter(num_A+1,A_dim0,AuB_dim0,A_dim1,AuB_dim1,A,B)
