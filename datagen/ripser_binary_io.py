import numpy as np
import os
import sys



def save_my_distance_matrix(D):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    filename = os.path.join(parent_dir, 'tst_matrix.raw')
    
    print('saved test matrix for my software!')

    D = D.copy()
    np.fill_diagonal(D, 0)
    
    F = D.flatten()    

    if len(F) < 50:
        print(D)        
        
    fp = np.memmap(filename, dtype=F.dtype, mode='w+', shape = F.shape)
    fp[:] = F[:]
    fp.flush()   
    
    

def save_ripser_distance_matrix(D, filename):
    n = len(D)
    if len(np.unique(D)) >= n*(n+1)/2:
        save_my_distance_matrix(D/2) # only save the full matrix
    
    inds = np.tril_indices_from(D)
    F = D[inds].flatten()
    #print(f'saving {F.size} elements to {filename}')

    if len(F) < 20:
        print(D)
        print(F)
        
    fp = np.memmap(filename, dtype=F.dtype, mode='w+', shape = F.shape)
    fp[:] = F[:]
    fp.flush()   
    


    
