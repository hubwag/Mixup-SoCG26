# Copyright: Hubert Wagner, UF, 2023
import numpy as np
from collections import namedtuple
from analysis import library
from datagen import distance_matrices 

'''
A structure for storing statistics about persistence.

You can access its fields like: stats.total_pers

'''
BarcodeStats = namedtuple('BarcodeStats', ['total_pers', 'total_mixup', 'total_mixup_perc', 'mean_mixup_perc'])

EMPTY_STATS = BarcodeStats(-1, -1, -1, -1)

def compute_barcodes_from_ripser(A, B, max_dim):
    '''
    Gets the standard and image barcodes using ripser.
    '''
    MK, ML = distance_matrices.create_distance_matrix(A,B)
    mx = MK.max()
    eps = 1.
    thr = mx + eps/2
    num_A = len(A)
    num_B = len(B)

    return library.execute_extract(num_A=num_A, num_B=num_B, thresholder=thr, dim=max_dim)


def get_persistence_stats(matched_barcode):
    '''
    Gets persistence stats from already matched barcodes of some dimension.

    The format is assumed to be bth dth_std(A), dth_im(AuB).

    The result is the pers_stats
    '''
    if matched_barcode.size == 0:
        return EMPTY_STATS
        
    bth, dth_std, dth_im = matched_barcode.T

    mixups = dth_std - dth_im
    perss =  dth_std - bth
    
    total_pers = perss.sum()        
    total_mixup = mixups.sum()
    mixup_percs = mixups/perss
    total_mixup_perc = mixup_percs.sum()
                       
    mean_mixup_perc = mixup_percs.mean()

    return BarcodeStats(total_pers, total_mixup, total_mixup_perc, mean_mixup_perc)


def get_stats_from_ripser_barcodes(all_barcodes_std, all_barcodes_im):
    '''
    Gets the stats in all dimensions given the standard barcode and
    image barcode, as returned by ripser.
    '''
    all_stats = []
    barcodes = []    

    max_dim = len(all_barcodes_std)

    for d in range(max_dim):        
        barcode_std = all_barcodes_std[d]
        barcode_im = all_barcodes_im[d]
        matched_barcode = library.merge_standard_and_image_barcodes(
            barcode_std, barcode_im, d)

        barcodes.append(matched_barcode)

        stats = get_persistence_stats(matched_barcode)
        all_stats.append(stats)
    
    return all_stats, barcodes


def pipeline_stats(A, B, max_dim=1):
    '''
    The full pipeline. Takes two pointclouds in the same dimension and the
    maximum dimension (degree) of computed persistence.
    '''
    library.create_delete_data_folder()
    return get_stats_from_ripser_barcodes(*compute_barcodes_from_ripser(A, B, max_dim))

def get_mixup_from_mixup_barcodes(folderpath, layers, labels, type_of_stat, power, scale, use_arr = False):
    mixup_barcodes = library.combine_arrays_from_folder(folderpath)
    LAYER_DIMENSIONS = [512,256,128,10,3]
    mixup_over_time = []

    for layer in range(layers):
        layer_mixup = []
        
        for label in labels:
            label_mixup = []
            for t in range(len(mixup_barcodes[0][0])):
                mixup_barcode_arr = np.array(mixup_barcodes[layer][label][t]).reshape(-1,3)
                if use_arr:
                    
                    scaled_power_mixup_barcode = library.scale_power_mixup_barcode(mixup_barcode_arr,power,LAYER_DIMENSIONS[layer])
                else:
                    scaled_power_mixup_barcode = library.scale_power_mixup_barcode(mixup_barcode_arr,power,scale)

                all_stats = get_persistence_stats(scaled_power_mixup_barcode)
                if type_of_stat == 'total_mixup':
                    label_mixup.append(all_stats.total_mixup)
                elif type_of_stat == 'total_mixup_perc':
                    label_mixup.append(all_stats.total_mixup_perc)
                elif type_of_stat == 'mean_mixup_perc':
                    label_mixup.append(all_stats.mean_mixup_perc)
            layer_mixup.append(label_mixup)
        mixup_over_time.append(layer_mixup)
                

    return mixup_over_time
