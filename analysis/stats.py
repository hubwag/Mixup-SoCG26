import numpy as np
from analysis import library

def total_mixup(A_barcode, im_A_AuB_barcode):    
    A_total = total_A_persistence(A_barcode)
    AuB_total = total_A_persistence(im_A_AuB_barcode)
    total = np.sum(A_total-AuB_total)
    return total

def total_A_persistence(A_barcode):    
    A_per_arr = A_barcode[:,1]-A_barcode[:,0]
    total = np.sum(A_per_arr)

    return total

