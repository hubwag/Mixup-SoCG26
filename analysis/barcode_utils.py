import numpy as np

def decimate_matched_barcode(triple_barcode, rough_desired_size = 10, group_size = None):
    births = triple_barcode[:, 0]
    assert (np.diff(births)>=0).all()    
    n = len(triple_barcode)

    if group_size is None:
        group_size = n // rough_desired_size
    
    k = group_size
    
    decimated = [triple_barcode[i:i+k].mean(axis=0) for i in range(0, n, k)]
    
    return np.array(decimated)


def merge_standard_and_image_barcodes(birth_death_A, birth_death_AuB, dim):
    '''
    Merges two corresponding barcodes by birth times.
    Output format (bth_in_A, dth_in_A, dth_in_AuB).

    Birth times are asserted to be unique.
    '''    
    if not birth_death_A.size:
      return np.array([])

    if not birth_death_AuB.size:
        return birth_death_A[:, [0,1,0]]

    # Ensure unique birth times
    assert len(np.unique(birth_death_A[:, 0])) == len(birth_death_A), len(np.unique(birth_death_A[:, 0])) - len(birth_death_A)    
    assert len(np.unique(birth_death_AuB[:, 0])) == len(birth_death_AuB), len(np.unique(birth_death_AuB[:, 0])) - len(birth_death_AuB)

    if dim > 0:
        assert set(birth_death_A[:, 0]).issuperset(set(birth_death_AuB[:, 0])), [set(birth_death_A[:, 0]), set(birth_death_AuB[:, 0]) ]

    # Find common and unique birth times
    common_births = np.intersect1d(birth_death_A[:, 0], birth_death_AuB[:, 0])
    unique_births = np.setdiff1d(birth_death_A[:, 0], birth_death_AuB[:, 0])

    # Extract rows from A and AuB for common births
    common_in_A = birth_death_A[np.isin(birth_death_A[:, 0], common_births)]
    common_in_AuB = birth_death_AuB[np.isin(birth_death_AuB[:, 0], common_births)]

    # Merge common births
    merged_common = np.hstack((common_in_A, common_in_AuB[:, [1]]))

    # Handle unique births in A
    unique_in_A = birth_death_A[np.isin(birth_death_A[:, 0], unique_births)]
    unique_births_extended = np.hstack((unique_in_A, unique_in_A[:, [0]]))

    # Combine and sort the results
    final_matching = np.vstack((merged_common, unique_births_extended))
    final_matching = final_matching[final_matching[:, 0].argsort()]

    if dim == 0:
        final_matching[:,0] = 0
        final_matching = final_matching[(-final_matching[:, 1]).argsort()]

    assert (final_matching[:, 0] <= final_matching[:, 1]).all() # b <= d_A
    assert (final_matching[:, 0] <= final_matching[:, 2]).all() # b < d_AuB
    assert (final_matching[:, 1] >= final_matching[:, 2]).all() # d_A >= d_AuB

    return final_matching
