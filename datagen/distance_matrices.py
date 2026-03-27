import numpy as np
##from scipy.spatial import distance_matrix

import logging

from datagen import euclidean_distance_matrix 
from datagen import ripser_binary_io

MAT_DTYPE = np.float64
PERT_EPS = 1e-8

def distance_matrix_A(D, num_A, num_B):    
    D_new = D.copy()
    assert (np.diag(D) < 0).all()

    max_dist = D.max()
    eps = 1.0
    new_Dist_to_B = max_dist + eps

    D_new[num_A:, :] = new_Dist_to_B
    D_new[:, num_A:] = new_Dist_to_B

    modify_existing_diagonal(D_new)
    return D_new

def all_unique_in_sym_matrix__(D):
  N = len(D)  
  desired = N*(N+1)//2
  actual = len(np.unique(D))
  print(desired, actual, desired-actual)
  return actual == desired

def all_unique_in_sym_matrix(D):
  N = len(D)

  T = np.triu(D, 1)   
  desired = N*(N-1)//2
  actual = len(np.unique(T))-1
  print(desired, actual, desired-actual)
  return actual == desired

def perturb_matrix_to_ensure_uniqueness(D):
    '''
    We carefully perturb the matrix.

    Note that in our case it's enough to perturb the full matrix for AuB,
    since the other is derived from it.
    '''    

    N = len(D)  
    if not all_unique_in_sym_matrix(D):
        eps = PERT_EPS
        print(f'perturbing matrix of size {N}')
        logging.info(f'perturbing matrix with eps = {eps}')        
        P = np.random.rand(N, N).astype(MAT_DTYPE) * eps      
        P = (P+P.T)/2
        P[np.eye(N)==1] = 0
        assert (P==P.T).all()
        D2 = D + P        
        D[:] = D2        
    


def create_distance_matrix(A,B):    
    num_A = np.shape(A)[0]
    num_B = np.shape(B)[0]
    P = np.vstack((A, B))
    #D = distance_matrix(P, P).astype(MAT_DTYPE)

    print('mat')
    D = euclidean_distance_matrix.pairwise_euclidan_distance_matrix(P).astype(MAT_DTYPE)
    print('mat done')

    modify_existing_diagonal(D)
    print('pert')
    perturb_matrix_to_ensure_uniqueness(D)
    print('pert done')

    modify_existing_diagonal(D)
    print('to disk 1')
    #np.savetxt('./data/im_A_AuB_dist_mat.txt', D)
    import os
    print(os.getcwd())
    ripser_binary_io.save_ripser_distance_matrix(D, './data/im_A_AuB_dist_mat.txt')
    
    print('to disk 1 done')

    A_distance_matrix = distance_matrix_A(D, num_A, num_B)

    print('dist_amt_A_done')
    
    assert np.all(A_distance_matrix >= D)
    assert np.all(A_distance_matrix == A_distance_matrix.T)
    assert np.all(D == D.T)
    print('to disk')
    #np.savetxt('./data/A_dist_mat.txt', A_distance_matrix)
    ripser_binary_io.save_ripser_distance_matrix(
        A_distance_matrix, './data/A_dist_mat.txt', )
    print('to disk done')
    return D, A_distance_matrix

def modify_existing_diagonal(arr):
    n = arr.shape[0]
    diagonal_values = np.arange(-(n + 1), 0, 1)
    np.fill_diagonal(arr, diagonal_values)   