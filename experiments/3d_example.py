import library
import plotting
import matplotlib.pyplot as plt

library.create_delete_data_folder()

num_A = 50
num_B = 10
noise_lvl = 0
threshold = 3





A,B = library.make_bottle(num_A, num_B)

plotting.plot_3d(A,B)

library.execute_files("./data/A_pairs_dim0.txt","./data/im_A_AuB_pairs_dim0.txt",'./data/A_dist_mat_dim0.txt','./data/im_A_AuB_dist_mat_dim0.txt',threshold)
print("after dim 0")
library.execute_files("./data/A_pairs_dim1.txt","./data/im_A_AuB_pairs_dim1.txt",'./data/A_dist_mat_dim2.txt','./data/im_A_AuB_dist_mat_dim2.txt',threshold)
print("after dim 1")
A_dim0,_,_= library.extract_dims('./data/A_pairs_dim0.txt',2)
AuB_dim0,_,_ = library.extract_dims("./data/im_A_AuB_pairs_dim0.txt",2)
_,A_dim1,A_dim2 = library.extract_dims('./data/A_pairs_dim1.txt',2)
_,AuB_dim1,AuB_dim2 = library.extract_dims('./data/A_pairs_dim1.txt',2)


fig2, axes2 = plt.subplots(2,2,figsize = (18,9))
#plotting.plot_3d_subplot(axes2,A,B)

plotting.barcode_3d(axes2,A_dim0,AuB_dim0,0)
plotting.barcode_3d(axes2,A_dim1,AuB_dim1,1)
plotting.barcode_3d(axes2,A_dim2,AuB_dim2,2)
fig2.savefig("bottle_mixup.pdf")
plt.show()

