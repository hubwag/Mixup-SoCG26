from sklearn_extra.cluster import KMedoids
import numpy as np

def filter_data_with_kmedoids(data, n_clusters):
    """
    Applies KMedoids clustering to the data and returns the cluster centers
    """
    kmedoids = KMedoids(n_clusters=n_clusters, random_state=2024)
    kmedoids.fit(data)
    return kmedoids.cluster_centers_

def subsample_embeddings(A, B, C, n_clusters):
    """
    subsamples A, B, C using kmedoids
    """
    A_filtered = filter_data_with_kmedoids(A, 500)
    B_filtered = filter_data_with_kmedoids(B, 50)
    C_filtered = filter_data_with_kmedoids(C, 50)

    A_filtered = np.array(A_filtered)
    B_filtered = np.array(B_filtered)
    C_filtered = np.array(C_filtered)

    return A_filtered, B_filtered, C_filtered


def collect_embedding_of_selected_labels_by_time_and_layer(all_embeddings,
                                                           labels_we_want, time, layer):
  """
  returns the points for A, B, C at a given layer, label, and time
  """

  return [all_embeddings[time][label][layer] for label in labels_we_want]


def get_subsample_index(all_embeddings, labels_we_want, time, layer, n_clusters):
    """
    returns the indecies for A, B, C where the medoids are
    """


    A, B, C = collect_embedding_of_selected_labels_by_time_and_layer(all_embeddings,
                                                                     labels_we_want, time, layer)
    A_filtered, B_filtered, C_filtered = subsample_embeddings(A, B, C, n_clusters)
    A_index = convert_to_struct_array_find_index(A, A_filtered)
    B_index = convert_to_struct_array_find_index(B ,B_filtered)
    C_index = convert_to_struct_array_find_index(C, C_filtered)

    return A_index,B_index,C_index


def convert_to_struct_array_find_index(A, B):
    """
    Finds the indices of array A where rows are present in array B using structured arrays.
    Assumes B is a proper subset of A.

    :param A: A numpy array of shape (m, n)
    :param B: A numpy array of shape (k, n), where k <= m and each row of B is in A
    :return: An array of indices in A where rows match those in B
    """
    # Number of columns in A and B
    n = B.shape[1]

    # Create a dynamic dtype for the structured array
    dtype = [('col' + str(i), A.dtype) for i in range(n)]

    # Convert A and B to structured arrays
    A_struct = np.array([tuple(row) for row in A], dtype=dtype)
    B_struct = np.array([tuple(row) for row in B], dtype=dtype)

    # Find indices in A where elements are in B
    indices = np.where(np.in1d(A_struct, B_struct))[0]
    return indices

def points_from_subsampled_indecies(A, A_ind, B, B_ind, C, C_ind):
    
    """
    Takes A and the indecies for the kmedoids and returns the subsampled versions of 
    A, B, C
    """
    A_filtered = A[A_ind]
    B_filtered = B[B_ind]
    C_filtered = C[C_ind]

    return A_filtered, B_filtered, C_filtered


def kmediods_2_subsampling(A, B, A_clusters = 100, B_Clusters = 100):
    """
    subsamples A and B using kmedoids
    """
    A_filtered = filter_data_with_kmedoids(A, A_clusters)
    B_filtered = filter_data_with_kmedoids(B, B_Clusters)

    A_filtered = np.array(A_filtered)
    B_filtered = np.array(B_filtered)

    return A_filtered, B_filtered

def random_subsampling(A, B, A_clusters=100, B_clusters=100):
    
    np.random.seed(3092024)
    # Randomly choose A_clusters elements from A

    A_subsampled = A[np.random.choice(len(A), A_clusters, replace=False)]

    # Randomly choose B_clusters elements from B
    B_subsampled = B[np.random.choice(len(B), B_clusters, replace=False)]

    return A_subsampled, B_subsampled

