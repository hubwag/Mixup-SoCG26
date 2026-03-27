import numpy as np

from scipy.spatial import distance_matrix

def pairwise_euclidan_distance_matrix(X):
    '''
    A hastily hacked pairwise Euclidean distance matrix computation.

    It's still better than scipy.spatial.distance_matrix which is terribly slow.

    There may be some slight numerical issues, but I don't think we care.
    ''' 
    D = np.sum(X**2, axis=1, keepdims=True)
    R = -2*X@X.T + D + D.T
    R = np.sqrt(np.maximum(0.0, R))
    np.fill_diagonal(R, 0)
    R = (R+R.T)/2
    assert (R==R.T).all()
    return R

def pairwise_euclidan_distance_matrix__(X):
    D = pairwise_euclidan_distance_matrix__(X)
    E = distance_matrix(X, X)
    print(np.abs(D-E).max())

    return D
    
