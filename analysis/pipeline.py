from analysis import library
from plot_code import plotting
from analysis import stats
from analysis import pipeline_stats
import matplotlib.pyplot as plt
import time
from datagen import distance_matrices
import numpy as np
from datagen import subsampling
from plot_code import mixup_barcode_plots
from datagen import generate_data


descs = 'birth\nat r={}', 'death\nat r={}', 'death\nat r={}'

def get_interisting_radii(matched_barcodes, types = [0,1,2], n=2):
    _, b1 = matched_barcodes
    n = min(2, len(b1), n)
    res = [(b1[i, tp], tp)  for i in range(n) for tp in types]
    res.sort()    
    radii, types = zip(*res)
    title_dict = {(i, t>1) : descs[t] for i,t in enumerate(types)}
    
    return radii, title_dict

def pipeline(A,B,data_style,dimension = 1):
    library.create_delete_data_folder()
    im_A_AuB_dist_mat, _ = distance_matrices.create_distance_matrix(A, B)
    path = library.create_folder(data_style)
    plotting.plot_point_cloud(A,B,path,data_style)

    #im_A_AuB_dist_mat = np.loadtxt('./data/im_A_AuB_dist_mat.txt')
    mx = np.max(im_A_AuB_dist_mat)
    eps = 1
    thr = mx + eps/2

    num_A = len(A)
    num_B = len(B)

    A_pairs, im_A_AuB_pairs = library.execute_extract(thresholder=thr,dim=dimension,
                                                      num_A=num_A, num_B=num_B) 

    A_deg0_full = A_pairs[0]
    
    im_A_AuB_deg0_full = im_A_AuB_pairs[0]
    A_deg0,im_A_AuB_deg0,mixup_deg0 = library.reduced_mixup_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)
    
    if dimension > 0:
        A_deg1_full = A_pairs[1]
        im_A_AuB_deg1_full = im_A_AuB_pairs[1]
        A_deg1,im_A_AuB_deg1,mixup_deg1 = library.reduced_mixup_barcodes(A_deg1_full,im_A_AuB_deg1_full,1)

        # depricated?
        #A_radii, _ = library.extract_radii(A_deg1,im_A_AuB_deg1)        

        matched_deg0 = library.merge_standard_and_image_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)
        matched_deg1 = library.merge_standard_and_image_barcodes(A_deg1_full,im_A_AuB_deg1_full,1)      

        # let's add some deg 0 info        
        radii_mixup, titles_mixup = get_interisting_radii([matched_deg0, matched_deg1])

        radii_pers, titles_pers = get_interisting_radii(
            [matched_deg0, matched_deg1], [0,1]) # filters out the deaths in AuB
 
        plotting.plot_growing_balls(radii_mixup, A_deg1, im_A_AuB_deg1,
                                    A, B, path, titles=titles_mixup)
        plotting.only_A_growing_balls(radii_pers, A_deg1,
                                      A, path, titles=titles_pers)        
        
        stats_deg0 = pipeline_stats.get_persistence_stats(matched_deg0)
        stats_deg1 = pipeline_stats.get_persistence_stats(matched_deg1)

        save_path = path + "/"+"only_A_{}_stacked_Barcode.pdf".format(data_style)
        plotting.only_A_barcode_combined(A_deg0,A_deg1,stats_deg0,stats_deg1,save_path)

        save_path = path + "/"+"{}_stacked_Barcode.pdf".format(data_style)
        plotting.barcode_combined(A_deg0,A_deg1,im_A_AuB_deg0,im_A_AuB_deg1,mixup_deg0,mixup_deg1,stats_deg0,stats_deg1,save_path)

        library.get_Mixup_stats(stats_deg1,path,"Stats for {} in Dimension 1.json".format(data_style))

    library.get_Mixup_stats(stats_deg0,path,"Stats for {} in Dimension 0.json".format(data_style))


def ML_pipeline__(A,B,data_style,dimension = 1):
    library.create_delete_data_folder()
    im_A_AuB_dist_mat, _ = distance_matrices.create_distance_matrix(A, B)
    path = library.create_folder(data_style)

    # im_A_AuB_dist_mat = np.loadtxt('./data/im_A_AuB_dist_mat.txt')
    mx = np.max(im_A_AuB_dist_mat)
    eps = 1
    thr = mx + eps/2

    A_pairs, im_A_AuB_pairs = library.execute_extract(thresholder=thr,dim=dimension)
    A_deg0_full = A_pairs[0]
    im_A_AuB_deg0_full = im_A_AuB_pairs[0]
    A_deg0,im_A_AuB_deg0,mixup_deg0 = library.reduced_mixup_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)

    if dimension > 0:
        A_deg1_full = A_pairs[1]
        im_A_AuB_deg1_full = im_A_AuB_pairs[1]
        A_deg1,im_A_AuB_deg1,mixup_deg1 = library.reduced_mixup_barcodes(A_deg1_full,im_A_AuB_deg1_full,1)

        library.get_Mixup_stats(A_deg1,im_A_AuB_deg1,path,"Stats for {} in Dimension 1.txt".format(data_style))

    library.get_Mixup_stats(A_deg0,im_A_AuB_deg0,path,"Stats for {} in Dimension 0.txt".format(data_style))
    
    fig, axes = plt.subplots(1,2, figsize=(16, 8))
    save_path = path + "/"+"{}_only_A_barcode".format(data_style)
    plotting.only_A_barcode_2d(axes,A_deg1,1)
    plotting.only_A_barcode_2d(axes,A_deg0,0)
    fig.savefig(save_path)
    fig, axes = plt.subplots(1,2, figsize=(16, 8))
    save_path = path + "/"+"{}_2D_barcode".format(data_style)
    plotting.barcode_2d(axes,A_deg1,im_A_AuB_deg1,mixup_deg1,1)
    plotting.barcode_2d(axes,A_deg0,im_A_AuB_deg0,mixup_deg0,0)
    fig.savefig(save_path)


    """    
    fig2, axes2 = plt.subplots(1,2, figsize=(16, 8))
    save_path = path + "/"+"{} 2D Barcode.pdf".format(data_style)
    plotting.barcode_2d(axes2,A_deg1,im_A_AuB_deg1,mixup_deg1,1)
    plotting.barcode_2d(axes2,A_deg0,im_A_AuB_deg0,mixup_deg0,0)
    fig2.savefig(save_path)
    """
    

def embeddings_pipeline(A, B, path, labels, t, layer,dimension = 1):
    
    library.create_delete_data_folder()

    im_A_AuB_dist_mat,_ = distance_matrices.create_distance_matrix(A,B)
    #im_A_AuB_dist_mat = np.loadtxt('./data/im_A_AuB_dist_mat.txt')
    mx = np.max(im_A_AuB_dist_mat)
    eps = 1
    thr = mx + eps/2
    #start = time.time()
    num_A = len(A)
    num_B = len(B)
    A_pairs, im_A_AuB_pairs = library.execute_extract(thresholder=thr,
                                                      dim=dimension,
                                                      num_A=num_A, num_B=num_B) 
    #end = time.time()
    #elapsed_time = end-start
    #print("Ripser took this long: {}".format(elapsed_time))
    A_deg0_full = A_pairs[0]
    im_A_AuB_deg0_full = im_A_AuB_pairs[0]
    matched_deg0 = library.merge_standard_and_image_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)

    filename = path + "/deg0/" + \
        "deg_0_mixup_barcode_label_{}_{}_labels_A{}_B{}_time_{}_layer_{}.txt".format(
        labels[0], len(labels), len(A), len(B),t,layer)
    with open(filename, 'a') as f:
        np.savetxt(f, matched_deg0)
        
    if dimension == 1:
        A_deg1_full = A_pairs[1]
        im_A_AuB_deg1_full = im_A_AuB_pairs[1]
        matched_deg1 = library.merge_standard_and_image_barcodes(A_deg1_full,im_A_AuB_deg1_full,1)
        filename_deg1 = path + \
            "/deg1/" + "deg_1_mixup_barcode_label_{}_{}_labels_A{}_B{}_time_{}_layer_{}.txt".format(
            labels[0], len(labels), len(A), len(B),t, layer)
        with open(filename_deg1, 'a') as f:
            np.savetxt(f, matched_deg1)


def pipeline_3d_exp(A,B,data_style,dimension = 2):
    library.create_delete_data_folder()
    im_A_AuB_dist_mat, _ = distance_matrices.create_distance_matrix(A, B)
    path = library.create_folder(data_style)
    plotting.point_cloud_3d(A, path+"/"+data_style, data_style)

    #im_A_AuB_dist_mat = np.loadtxt('./data/im_A_AuB_dist_mat.txt')
    mx = np.max(im_A_AuB_dist_mat)
    eps = 1
    thr = mx + eps/2

    num_A = len(A)
    num_B = len(B)

    A_pairs, im_A_AuB_pairs = library.execute_extract(thresholder=thr,dim=dimension,
                                                      num_A=num_A, num_B=num_B) 

    A_deg0_full = A_pairs[0]
    im_A_AuB_deg0_full = im_A_AuB_pairs[0]
    A_deg0,im_A_AuB_deg0,mixup_deg0 = library.reduced_mixup_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)
    
    A_deg1_full = A_pairs[1]
    im_A_AuB_deg1_full = im_A_AuB_pairs[1]
    A_deg1,im_A_AuB_deg1,mixup_deg1 = library.reduced_mixup_barcodes(A_deg1_full,im_A_AuB_deg1_full,1)

    matched_deg0 = library.merge_standard_and_image_barcodes(A_deg0_full,im_A_AuB_deg0_full,0)
    matched_deg1 = library.merge_standard_and_image_barcodes(A_deg1_full,im_A_AuB_deg1_full,1) 
    np.savetxt(path+"/matched_deg0.txt", matched_deg0)
    np.savetxt(path+"/matched_deg1.txt", matched_deg1)

    stats_deg0 = pipeline_stats.get_persistence_stats(matched_deg0)
    stats_deg1 = pipeline_stats.get_persistence_stats(matched_deg1)

    library.get_Mixup_stats(stats_deg0,path,"Stats for {} in Dimension 0.json".format(data_style))
    library.get_Mixup_stats(stats_deg1,path,"Stats for {} in Dimension 1.json".format(data_style))

    if dimension == 2:
        A_deg2_full = A_pairs[2]
        im_A_AuB_deg2_full = im_A_AuB_pairs[2]
        A_deg2,im_A_AuB_deg2,mixup_deg2 = library.reduced_mixup_barcodes(A_deg2_full,im_A_AuB_deg2_full,2)
    
        matched_deg2 = library.merge_standard_and_image_barcodes(A_deg2_full,im_A_AuB_deg2_full,2)    
        np.savetxt(path+"/matched_deg2.txt", matched_deg2)
        stats_deg2 = pipeline_stats.get_persistence_stats(matched_deg2)

        A_info = [A_deg0, A_deg1, A_deg2]
        AuB_info = [im_A_AuB_deg0, im_A_AuB_deg1, im_A_AuB_deg2]
        mixup_info = [mixup_deg0, mixup_deg1, mixup_deg2]
        stats_info =  [stats_deg0, stats_deg1, stats_deg2]
        save_path = path + "/"+"only_A_{}_stacked_Barcode.pdf".format(data_style)
        plotting.only_A_barcode_combined_3d(A_info, stats_info, save_path)

        save_path = path + "/"+"{}_stacked_Barcode.pdf".format(data_style)
        plotting.barcode_combined_3d(A_info, AuB_info, mixup_info, stats_info, save_path)

        library.get_Mixup_stats(stats_deg2,path,"Stats for {} in Dimension 2.json".format(data_style))
    else: 
        A_info = [A_deg0, A_deg1]
        AuB_info = [im_A_AuB_deg0, im_A_AuB_deg1]
        mixup_info = [mixup_deg0, mixup_deg1]
        stats_info =  [stats_deg0, stats_deg1]
        save_path = path + "/"+"only_A_{}_stacked_Barcode.pdf".format(data_style)
        plotting.only_A_barcode_combined(A_deg0,A_deg1,stats_deg0,stats_deg1,save_path)

        save_path = path + "/"+"{}_stacked_Barcode.pdf".format(data_style)
        plotting.barcode_combined(A_deg0,A_deg1,im_A_AuB_deg0,im_A_AuB_deg1,mixup_deg0,mixup_deg1,stats_deg0,stats_deg1,save_path)

