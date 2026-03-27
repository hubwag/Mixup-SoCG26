import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
import sys
from mpl_toolkits import mplot3d
import re
from scipy.spatial import distance_matrix
from analysis import library
from analysis import pipeline_stats
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams.update({'font.size': 16})

LABEL_IM = "$im (A \righthookarrow A \cup B)$"
LABEL_A = "$A$"
LABEL_B = "$B$"
LABEL_X_BARCODE = "$r$"
LABEL_MIXUP = "mixup"
COLOR_A = "b"
COLOR_B = "r"
COLOR_IM_BARCODE = "lightsteelblue" 
COLOR_MIXUP = "black"
COLOR_CIRCLE = "lightblue"
COLOR_LINE = "gray"
COLOR_LINE_BARCODE_DIVISOR = "gray"
COLOR_MAP_SURFACE = 'viridis'
BALL_ALPHA = 0.7
POINT_SIZE = 18
NUM_DIGITS = 2
SCATTER_ZORDER = 5
SURFACE_ELEV = 25
SURFACE_AZIM = 45


def draw_barcode_divisor_line(height, ax):
    ax.axhline(y=height-0.05, linestyle='--',
               color=COLOR_LINE_BARCODE_DIVISOR, linewidth=0.5)

def plot_A(X, radii, axes, titles=None):
    for i in range(len(radii)):
        for x,y in X:
            circle = plt.Circle((x, y), radii[i], fill=True,
                                color=COLOR_CIRCLE, alpha=BALL_ALPHA)
            axes[0,i].add_artist(circle)

        #plot points
        axes[0,i].scatter(*X.T, c=COLOR_A, zorder=SCATTER_ZORDER, s=POINT_SIZE)

        #sets titles
        #axes[0,i].set_title('r = {}'.format(radii[i]))
        if titles and (i,0) in titles:
            axes[0,i].set_title(titles[(i,0)].format(radii[i]), size = POINT_SIZE)
            
            
def plot_AuB(X,X2,radii,axes,titles=None):
    #row2titles = [" ", "Birth in A", "Death in AuB ","Death in A",  " "]
    for i in range(len(radii)):
        for x,y in X:
            #plots circles
            circle = plt.Circle((x, y), radii[i],
                                fill=True, color=COLOR_CIRCLE, alpha=BALL_ALPHA)
            axes[1,i].add_artist(circle)
        for x,y in X2:
            #plots circles
            circle = plt.Circle((x, y), radii[i],
                                fill=True, color=COLOR_CIRCLE, alpha=BALL_ALPHA)
            axes[1,i].add_artist(circle)

            #plots points
        axes[1,i].scatter(*X.T, c=COLOR_A, zorder=SCATTER_ZORDER, s=POINT_SIZE)
        axes[1,i].scatter(*X2.T, facecolors = 'none',
                          edgecolors= COLOR_B, zorder=SCATTER_ZORDER, s=POINT_SIZE)
            #sets titles

        if titles and (i,0) in titles:
            axes[0,i].set_title(titles[(i,0)].format(radii[i]), size = POINT_SIZE)
            
        if titles and (i,1) in titles:
            axes[1,i].set_title(titles[(i,1)].format(radii[i]), size = POINT_SIZE)
            
        #axes[1,i].set_title('{}'.format(row2titles[i]))

def plot_growing_balls(radii,A,Aub,X,X2,path,titles=None):
    #A /= 2
    #Aub /= 2
    rows = 2

    cols = len(radii)
    fig, axes = plt.subplots(rows,cols, figsize=(14, 7))
    
    bound = np.max(radii)*4
    radii = np.round(radii,NUM_DIGITS)

    plot_A(X,radii,axes, titles=titles)
    plot_AuB(X,X2,radii, axes,titles=titles)

    A_max = np.max(X[:,0])
    AuB_max = np.max(X2[:,0])
    A_min = np.min(X[:,0])
    AuB_min = np.min(X2[:,0])
    max_radius = np.max(radii)

    max_x = max(A_max,AuB_max)
    min_x = min(A_min,AuB_min)

    eps = 0.1 

    for i in range(rows):   
        for j in range(cols):
            axes[i,j].set_xlim((min_x-max_radius-eps,max_x+max_radius+eps))
            axes[i,j].set_ylim((min_x-max_radius-eps,max_x+max_radius+eps))
            axes[i,j].set_aspect('equal',adjustable='box')
            if j>=1:
                axes[i,j].yaxis.set_visible(False)
            axes[i,j].xaxis.set_visible(False)


    fig.tight_layout()
    plot_title = "growing_balls"
    #plt.suptitle(plot_title)
    save_path = path+"/"+plot_title+".pdf"
    plt.savefig(save_path)
    save_path = path+"/"+plot_title+".png"
    plt.savefig(save_path)
    #plt.show()

def multi_barcode_diagram(axes,idx,total,A,AuB,iterations):
    A_pairs = library.get_coordinates_for_barcode_pairs(total,A)
    AuB_pairs = library.get_coordinates_for_barcode_pairs(total,AuB,False)
    mixup_barcode = library.calculate_mixup_persistence(A_pairs,AuB_pairs)

    barcode_helper(axes[1,idx],A_pairs,AuB_pairs,mixup_barcode,0)

    if idx == iterations-1:
        legend_without_duplicate_labels(axes[1,idx])
    
    for i in range(idx):
        x_min,x_max = axes[1,idx].get_xlim()
        axes[1,idx].set_xlim(-0.1,x_max)
    #axes[1,idx].set_xlim(-0.1,3)
    y_min,y_max = axes[1,idx].get_ylim()
    if y_max-y_min < 0.2:
        axes[1,idx].set_ylim((y_min-2*y_min,y_max+0.1))
    axes[1,idx].yaxis.set_visible(False)   

def multi_scatter(axes,idx, A,B,iterations,shift):
    axes[0,idx].scatter(*A.T,color = COLOR_A)
    axes[0,idx].axis('equal')
    axes[0,idx].scatter(*B.T,facecolors = 'none',
                        edgecolors= COLOR_B, zorder=SCATTER_ZORDER)
    if shift == "vertical_shift":
        axes[0,idx].set_ylim(-1.125,0.125)
        axes[0,idx].set_xlim(-2.25,2.25)
    elif shift == "horizontal_shift":        
        axes[0,idx].set_ylim(-0.25,0.25)
        axes[0,idx].set_xlim(-6,2.75)
    #elif shift == "double_circle":
        #axes[0,idx].set_xlim(-1,8)
    if idx == iterations-1:
        axes[0,idx].scatter(*A.T,color = COLOR_A ,label = LABEL_A, zorder=SCATTER_ZORDER)
        axes[0,idx].scatter(*B.T,facecolors = 'none', edgecolors=COLOR_B ,label = LABEL_B, zorder=SCATTER_ZORDER)
        legend_without_duplicate_labels(axes[0,idx])

def scatter_and_barcode(axes,idx,num_A,A_dim0,AuB_dim0,A,B,iterations,shift):
    multi_scatter(axes,idx,A,B,iterations,shift)
    multi_barcode_diagram(axes,idx,1+num_A,A_dim0,AuB_dim0,iterations)
    
def legend_without_duplicate_labels(ax):
    handles, labels = ax.get_legend_handles_labels()
    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    ax.legend(*zip(*unique),bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)

def plot_point_cloud(A,B,path, title):
    plt.scatter(*A.T,facecolors = COLOR_A, edgecolors=COLOR_A,label = LABEL_A, zorder=SCATTER_ZORDER)
    plt.scatter(*B.T,edgecolors=COLOR_B, label = LABEL_B, facecolors='none', zorder=SCATTER_ZORDER)
    plt.legend()

    plot_title = "{}_point_cloud".format(title)
    plt.title(plot_title)

    xlims = plt.xlim()
    plt.ylim(xlims)
    plt.axis('equal')
    plt.tight_layout()
    save_path = path+"/"+plot_title+".pdf"
    plt.savefig(save_path)
    save_path = path+"/"+plot_title+".png"
    plt.savefig(save_path)
    plt.close()

def point_cloud_3d(A, path, title):
    fig1 = plt.figure("Scatter Plot")
    ax = fig1.add_subplot(projection='3d')
    ax.scatter(A[:,0],A[:,1],A[:,2],label = LABEL_A)
    #ax.scatter(B[:,0],B[:,1],B[:,2],label = LABEL_B)
    ax.set_title(title)
    ax.legend()
    fig1.savefig("{}.pdf".format(path))
    fig1.savefig("{}.png".format(path))
    #plt.show()

def barcode_3d(axes, A_barcodes, im_AuB_barcodes,kernal_barcode, dimension):
    #A_barcodes,im_AuB_barcodes,kernal_barcode = library.final_reduced_barcodes(A_barcode, im_AuB_barcode, dimension)

    if dimension == 0:
        barcode_helper(axes[0],A_barcodes,im_AuB_barcodes,kernal_barcode,0)
    if dimension == 1:
        barcode_helper(axes[1],A_barcodes,im_AuB_barcodes,kernal_barcode,1)
    if dimension == 2:
        barcode_helper(axes[2],A_barcodes,im_AuB_barcodes,kernal_barcode,2)
    
    get_set_max_x(axes,3)
    legend_without_duplicate_labels(axes[2])

def barcode_helper(axes,A_barcode,im_AuB_barcode,mixup_barcode,dimension):
        #axes[dimension].plot(*A_barcode.T, linestyle='-',color=COLOR_A,label = LABEL_A)
        axes[dimension].plot(*im_AuB_barcode.T, linestyle='-',color=COLOR_IM_BARCODE,label = LABEL_IM,alpha = 0.8)
        axes[dimension].plot(*mixup_barcode.T, linestyle='-',color=COLOR_MIXUP,label = LABEL_MIXUP)
        axes[dimension].set_xlabel(LABEL_X_BARCODE, fontsize = POINT_SIZE)

        #title = round(stats.total_mixup(A_barcode,im_AuB_barcode),NUM_DIGITS)
        #axes[dimension].set_title("Degree {}, Total Mixup: {}".format(dimension,title))

def get_set_max_x(axes,total):
    max_x = -1
    min_x = 1
    for i in range(total):
        x_min,x_max=axes[i].get_xlim()
        max_x = max(x_max,max_x)
        min_x = min(x_min,min_x)
    
    for i in range(total):
        axes[i].set_xlim((min_x,max_x+0.1))
    
def barcode_2d(axes, A_barcodes, im_AuB_barcodes,kernal_barcode, dimension):
    #A_barcodes,im_AuB_barcodes,kernal_barcode = library.final_reduced_barcodes(A_barcode, im_AuB_barcode, dimension)
    if dimension == 0:
        barcode_helper(axes,A_barcodes,im_AuB_barcodes,kernal_barcode,0)
        
    if dimension == 1:
        barcode_helper(axes,A_barcodes,im_AuB_barcodes,kernal_barcode,0)

    get_set_max_x(axes,2)
    axes[0].yaxis.set_visible(False)
    axes[1].yaxis.set_visible(False)
    
    legend_without_duplicate_labels(axes[1])

def single_barcode_and_scatter(axes,A,A_deg1):    
    axes[0].scatter(*A.T,c=COLOR_A, zorder=SCATTER_ZORDER)
    axes[0].set_title("Point Cloud")
    only_A_barcode_helper(axes,A_deg1,1)
    axes[1].yaxis.set_visible(False)
    axes[1].set_xlim(left = -0.1)
    axes[0].set_xlim((-3,3))
    axes[0].set_ylim((-3,3)) 

def only_A_barcode_helper(axes,A_barcode,dimension):
        axes[dimension].plot(*A_barcode.T, linestyle='-',color=COLOR_A,label = LABEL_A)
        axes[dimension].set_xlabel(LABEL_X_BARCODE, fontsize = POINT_SIZE)
        #title = round(stats.total_A_persistence(A_barcode),NUM_DIGITS)
        #axes[dimension].set_title("Degree {}, Total Persistence in A: {}".format(dimension,title))

def plot_only_A(X,radii,axes, titles=None):
    for i in range(len(radii)):
        for x,y in X:
            circle = plt.Circle((x, y), radii[i],
                                fill=True, color=COLOR_CIRCLE, alpha=BALL_ALPHA)
            axes[i].add_artist(circle)

        #plot points
        axes[i].scatter(*X.T, c=COLOR_A, zorder=SCATTER_ZORDER, s=POINT_SIZE)

        #sets titles
        if titles and (i,0) in titles:
            axes[i].set_title(titles[(i,0)].format(radii[i]), fontsize = POINT_SIZE)
            
        else:
            axes[i].set_title('r = {}'.format(radii[i]))

def only_A_growing_balls(radii,A,X,path, titles=None):
    rows = 1
    cols = len(radii)
    fig, axes = plt.subplots(rows,cols, figsize=(12, 6))
    bound = np.max(radii)*4
    radii = np.round(radii,NUM_DIGITS)
    
    A_max = np.max(X[:,0])
    A_min = np.min(X[:,0])
    max_radius = np.max(radii)

    eps = 0.1 
 
    for j in range(cols):
        axes[j].set_xlim((A_min-max_radius-eps,A_max+max_radius+eps))
        axes[j].set_ylim((A_min-max_radius-eps,A_max+max_radius+eps))
        axes[j].set_aspect('equal',adjustable='box')
        axes[j].xaxis.set_visible(False)
        if j > 0:
            axes[j].yaxis.set_visible(False)

    plot_only_A(X,radii,axes, titles=titles)
    get_set_max_x(axes,len(radii))
    plt.tight_layout()
    plot_title = "only_A_growing_balls"
    #plt.suptitle(plot_title)
    save_path = path+"/"+plot_title+".pdf"
    plt.savefig(save_path)
    save_path = path+"/"+plot_title+".png"
    plt.savefig(save_path)
    #plt.show()

def combined_barcode_helper(ax, A_barcode, im_AuB_barcode, mixup_barcode, dimension, y_offset=0):
    # Adjust the y values by adding the y_offset
    A_barcode_offset = A_barcode + [0, y_offset]
    im_AuB_barcode_offset = im_AuB_barcode + [0, y_offset]
    mixup_barcode_offset = mixup_barcode + [0, y_offset]

    #ax.plot(*A_barcode_offset.T, linestyle='-', color=COLOR_A, label=LABEL_A)
    ax.plot(*im_AuB_barcode_offset.T, linestyle='-',  color=COLOR_IM_BARCODE, label=LABEL_IM,alpha = 0.8)
    ax.plot(*mixup_barcode_offset.T, linestyle='-', color=COLOR_MIXUP, label=LABEL_MIXUP)
    ax.set_xlabel(LABEL_X_BARCODE, fontsize = POINT_SIZE, labelpad = -1)

def combined_get_set_max_x(ax):
    _, x_max = ax.get_xlim()
    ax.set_xlim((-0.05, x_max + 0.1))

def combined_get_max_y(ax):
    _, y_max = ax.get_ylim()
    return y_max+0.1

def barcode_combined(A_deg0,A_deg1,im_A_AuB_deg0,im_A_AuB_deg1,mixup_deg0,mixup_deg1,stats_deg0,stats_deg1,save_path):
    fig, ax = plt.subplots(figsize=(8, 4))  # Create a single subplot

    # Plot the barcodes for dimension 0 with no offset
    combined_barcode_helper(ax, A_deg0, im_A_AuB_deg0, mixup_deg0, 0)

    offset = combined_get_max_y(ax)

    # Plot the barcodes for dimension 1 with an offset
    combined_barcode_helper(ax, A_deg1, im_A_AuB_deg1, mixup_deg1, 1, y_offset=offset)

    # Set the maximum x-axis limits
    combined_get_set_max_x(ax)

    # Set y-axis visibility off
    ax.yaxis.set_visible(False)
    ax.text(-0.045, offset-0.625, '$H_0$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H0 label
    ax.text(-0.045, offset/(offset+0.625), '$H_1$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H1 label
    total_mixup_deg0 = round(stats_deg0.total_mixup, NUM_DIGITS)
    total_mixup_deg1 = round(stats_deg1.total_mixup, NUM_DIGITS)
    ax.set_title("total mixups: {} (deg 0), {} (deg 1) ".format(total_mixup_deg0, total_mixup_deg1))

    # Draw a horizontal line between the barcodes for visual separation
    draw_barcode_divisor_line(offset, ax)

    # Display the combined plot
    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf",".png"))

def only_A_barcode_combined(A_deg0,A_deg1,stats_deg0,stats_deg1,save_path):
    fig, ax = plt.subplots(figsize=(8, 4))  # Create a single subplot

    # Plot the barcodes for dimension 0 with no offset
    only_A_combined_barcode_helper(ax, A_deg0,y_offset= 0)

    offset = combined_get_max_y(ax)

    # Plot the barcodes for dimension 1 with an offset
    only_A_combined_barcode_helper(ax, A_deg1, y_offset=offset)

    # Set the maximum x-axis limits
    combined_get_set_max_x(ax)

    # Set y-axis visibility off
    ax.yaxis.set_visible(False)
    ax.text(-0.045, offset - 0.625, '$H_0$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H0 label
    ax.text(-0.045, offset/(offset+0.625), '$H_1$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H1 label
    #total_per_deg0 = round(stats.total_A_persistence(A_deg0), NUM_DIGITS)
    #total_per_deg1 = round(stats.total_A_persistence(A_deg1), NUM_DIGITS)
    #ax.set_title("Total Persistence: {} (Deg 0), {} (Deg 1) ".format(total_per_deg0, total_per_deg1))

    # Draw a horizontal line between the barcodes for visual separation
    draw_barcode_divisor_line(offset, ax)
    total_A_pers_deg0 = round(stats_deg0.total_pers, NUM_DIGITS)
    total_A_pers_deg1 = round(stats_deg1.total_pers, NUM_DIGITS)
    ax.set_title("Total Persistence: {} (deg 0), {} (deg 1) ".format(total_A_pers_deg0, total_A_pers_deg1))
    # Display the combined plot
    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf",".png"))

def only_A_combined_barcode_helper(ax, A_barcode, y_offset=0):

    # Adjust the y values by adding the y_offset
    A_barcode_offset = A_barcode + [0, y_offset]

    ax.plot(*A_barcode_offset.T, linestyle='-', color=COLOR_A, label=LABEL_A)
    ax.set_xlabel(LABEL_X_BARCODE, fontsize = POINT_SIZE, labelpad=-1)

def only_A_barcode_2d(axes,A_barcode,dimension):
    if dimension == 0:
        only_A_barcode_helper(axes,A_barcode,0)
    if dimension == 1:
        only_A_barcode_helper(axes,A_barcode,1)


    get_set_max_x(axes,2)

def only_A_barcode_helper(axes,A_barcode,dimension):
    axes[dimension].plot(*A_barcode.T, linestyle='-',color=COLOR_A,label = LABEL_A)
    axes[dimension].set_xlabel(LABEL_X_BARCODE, fontsize = POINT_SIZE)
    #title = round(stats.total_A_persistence(A_barcode),NUM_DIGITS)
    #axes[dimension].set_title("Degree {}, Total Persistence: {}".format(dimension,title))

def mixup_over_time_lines(mixup_over_time, layer, labels, title, mixup_version, degree,power,scale):

    for label in range(len(labels)):
        mixup_for_current_label = mixup_over_time[layer][label]
        plt.plot(mixup_for_current_label, c = 'rgb'[label], label = labels[label])
    
    plt.title(title.replace("_"," "))
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)
    plt.tight_layout()
    save_path = "cifar10_deg{}_emb_figures/layer_{}/{}/power_{}/scale_{}".format(
        degree,layer,mixup_version,power,scale
    )
   
    plt.savefig(save_path+"/"+title+'.pdf')
    plt.savefig(save_path+"/"+title+'.png')
    plt.clf()

def surface_plotting(mixup_line_arr, type_of_mixup, degree, reg_stat, path, dataset):
    fig = plt.figure(figsize =(12, 6))
    ax = plt.axes(projection ='3d')
    n = mixup_line_arr.shape[1]
    x = list(range(1,6))
    y = list(range(n))
    X,Y = np.meshgrid(x,y)
    
    ax.set_xticks([1,2,3,4,5])
    ax.xaxis.set_tick_params(labelsize = POINT_SIZE-8)
    ax.yaxis.set_tick_params(labelsize = POINT_SIZE-8)
    ax.zaxis.set_tick_params(labelsize = POINT_SIZE-8)
    ax.set_xlabel('Layer index', fontsize = POINT_SIZE)
    ax.set_ylabel('Training Step', fontsize = POINT_SIZE)
    z_label2 = "in degree {} \n{} for 3 labels\n".format(degree, reg_stat)
    
    z_label2 = z_label2.replace("_", " ")
    ax.zaxis.set_rotate_label(False)  
    ax.set_zlabel("\n\ntotal mixup$_\%$ " + z_label2, rotation = 92, fontsize = POINT_SIZE, labelpad = 13)
    #ax.set_title("Degree {} {} {} azim: {} elev {}".format(degree, reg_stat, type_of_mixup, azim, elev).replace("_", " "))

    ax.plot_surface(X, Y, mixup_line_arr.T, cmap = COLOR_MAP_SURFACE)
    ax.axes.set_xlim3d(left=1, right=5) 
    ax.axes.set_ylim3d(bottom=0, top=n) 
    ax.axes.set_zlim3d(bottom=0) 
    ax.view_init(elev = SURFACE_ELEV, azim = SURFACE_AZIM)
    fig.tight_layout()
    if dataset == "mnist_":
        plot_title = path + "/" + "mnist_deg_{}_{}_{}_surface_plot.png".format(degree, reg_stat, type_of_mixup)
    else:
        plot_title = path + "/" + "cifar10_deg_{}_{}_{}_surface_plot.png".format(degree, reg_stat, type_of_mixup)

    plt.savefig(plot_title)
    plt.savefig(plot_title.replace(".png", ".pdf"))
    plt.clf()

def create_emb_mixup_lines(TOTAL_LAYERS, LAYER_DIMENSIONS, folderpath, ALL_LABELS, DEGREE):
    for LAYER in range(TOTAL_LAYERS):
        for mixup_version in ['mean_mixup_perc','total_mixup_perc','total_mixup']:
            for power in [1,2]:
                for scaling in [1,LAYER_DIMENSIONS[LAYER]]:
                    mixup_over_time = pipeline_stats.get_mixup_from_mixup_barcodes(
                        folderpath,TOTAL_LAYERS,
                        ALL_LABELS,mixup_version,power,scaling)
                    
                    mixup_over_time_lines(mixup_over_time,LAYER,ALL_LABELS,
                                                   "deg_{}_layer{}_{}_power_{}_scale_{}"
                                                .format(DEGREE, LAYER, mixup_version, power, scaling),
                                                mixup_version,DEGREE,power,scaling)
                    
def mixup_surface_plots(folderpath, type_of_mixup, degree):
    
    mixup_arr = pipeline_stats.get_mixup_from_mixup_barcodes(folderpath,
                                        5, [0,1,2], type_of_mixup, 2, 1)
    max_mixup_arr = np.max(mixup_arr, axis = 1)
    surface_plotting(max_mixup_arr, type_of_mixup, degree)

def regular_stat_from_mixup_arr(mixup_arr, stat_type):
    if stat_type == "min":
        return np.min(mixup_arr, axis = 1)
    if stat_type == "max":
        return np.max(mixup_arr, axis = 1)
    if stat_type == "mean":
        return np.mean(mixup_arr, axis = 1)
    if stat_type == "median":
        return np.median(mixup_arr, axis = 1)
    
def all_combos_mixup_surface_plots(folderpath, degree):
    path = library.create_folder("mixup_surface_plots")
    subpath = library.create_subfolder(path, "deg{}".format(degree))
    types_of_mixups = ["total_mixup", "total_mixup_perc", "mean_mixup_perc"]
    types_of_stats = ["min", "max", "mean", "median"]
    for mixup_type in types_of_mixups:
        for stat_type in types_of_stats:
            mixup_arr = pipeline_stats.get_mixup_from_mixup_barcodes(folderpath,
                            5, [0,1,2], mixup_type, 2, 1, True)
            mixup_arr_with_stat = regular_stat_from_mixup_arr(mixup_arr, stat_type)
            
            surface_plotting(mixup_arr_with_stat,mixup_type, degree, stat_type, subpath)

def create_paper_surfaces():

    path = library.create_folder("PAPER SURFACES")
    for degree in [0,1]:
        for dataset in ["mnist_", "cifar10_"]:
            if degree == 0:
                folderpath = \
                "old_plots/{}emb_mixup_all_layers_3_labels\\unsampled_deg0".format(dataset)
            else:
                folderpath = "old_plots/{}emb_mixup_all_layers_3_labels\\deg1".format(dataset)

            subpath = library.create_subfolder(path, "{}".format(dataset))

            mixup_arr = pipeline_stats.get_mixup_from_mixup_barcodes(folderpath,
                    5, [0,1,2], "total_mixup_perc", 2, 1, True)
            mixup_arr_with_stat = regular_stat_from_mixup_arr(mixup_arr, "max")
            
            surface_plotting(mixup_arr_with_stat,"total_mixup_perc", degree, "max", subpath, dataset)




def mixup_growing_balls(A, B, mixup, main_title, save_path):
    # First, calculate the differences
    diff1 = mixup[:, 1] - mixup[:, 0]
    diff2 = mixup[:, 2] - mixup[:, 0]

    # Filter out zero values
    non_zero_diff1 = diff1[diff1 != 0]
    non_zero_diff2 = diff2[diff2 != 0]

    # Now compute the radii, ensuring no value is zero
    radii = [
        np.min(non_zero_diff1) if non_zero_diff1.size >0 else None,  # Min non-zero of first set
        np.median(non_zero_diff1) if non_zero_diff1.size >0 else None,  # Median non-zero of first set
        np.median(non_zero_diff2) if non_zero_diff2.size >0 else None,  # Median non-zero of second set
        np.max(non_zero_diff2) if non_zero_diff2.size > 0 else None  # Max non-zero of second set
    ]
    # Determine global x limits and y limits based on data points and radii
    all_points = np.concatenate((A, B), axis=0)  # Combine A and B for overall limits
    min_x, max_x = np.min(all_points[:, 0]), np.max(all_points[:, 0])
    max_radius = max(radii)

    # Set up the subplot grid
    fig, axs = plt.subplots(2, 4, figsize=(20, 10))  # Adjust figsize as needed

    # Loop over each subplot to plot the data and circles
    for row in range(2):
        for col in range(4):
            ax = axs[row, col]
            
            # Set the subplot to have square dimensions
            ax.set_aspect('equal', adjustable='box')

            # Set title with radius
            ax.set_title(f"r = {radii[col]:.4f}")

            # Determine which dataset(s) to plot based on the row
            if row == 0:
                # Plot A in the first row with circles
                for point in A:
                    ax.scatter(point[0], point[1], c=COLOR_A)  # Adjust color and other properties as needed
                    circle = plt.Circle((point[0], point[1]), radius=radii[col], color=COLOR_CIRCLE, alpha=BALL_ALPHA)  # Adjust color as needed
                    ax.add_patch(circle)
            else:
                # Plot A and B in the second row with circles
                for dataset, color in [(A, COLOR_A), (B, COLOR_B)]:
                    for point in dataset:
                        ax.scatter(point[0], point[1], c = color)  # Plot points

                        circle = plt.Circle((point[0], point[1]), radius=radii[col], color=COLOR_CIRCLE, alpha=BALL_ALPHA)  # Draw circle at each point
                        ax.add_patch(circle)

            # Hide the y-axis
            ax.get_yaxis().set_visible(False)

            eps = 0.2
            # Set x and y limits based on max and min coordinates and radii
            ax.set_xlim([min_x - max_radius - eps, max_x + max_radius + eps])
            ax.set_ylim([min_x - max_radius - eps, max_x + max_radius + eps])  # Keeping square aspect ratio

    # Set the main title for the whole figure
    fig.suptitle(main_title.replace("_"," "), fontsize=16)

    # Improve spacing between subplots and the main title
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save the plot to a file
    plt.savefig(save_path + "/" + main_title + ".png")
    plt.savefig(save_path + "/" + main_title + ".pdf")
    plt.close()


def barcode_combined_3d(A, AuB, mixup, stats, save_path):
    A_deg0, A_deg1, A_deg2  = A
    im_A_AuB_deg0, im_A_AuB_deg1, im_A_AuB_deg2 = AuB
    mixup_deg0, mixup_deg1, mixup_deg2 = mixup
    stats_deg0, stats_deg1, stats_deg2 = stats
    fig, ax = plt.subplots(figsize=(8, 4))  # Create a single subplot

    # Plot the barcodes for dimension 0 with no offset
    combined_barcode_helper(ax, A_deg0, im_A_AuB_deg0, mixup_deg0, 0)

    offset = combined_get_max_y(ax)

    # Plot the barcodes for dimension 1 with an offset
    combined_barcode_helper(ax, A_deg1, im_A_AuB_deg1, mixup_deg1, 1, y_offset=offset)

    combined_barcode_helper(ax, A_deg2, im_A_AuB_deg2, mixup_deg2, 2, y_offset=offset*2)

    # Set the maximum x-axis limits
    combined_get_set_max_x(ax)

    # Set y-axis visibility off
    ax.yaxis.set_visible(False)
    ax.text(-0.045, offset/(offset+12), '$H_0$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H0 label
    ax.text(-0.045, offset/(offset+0.625), '$H_1$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H1 label
    ax.text(-0.045, offset/(offset-0.625), '$H_2$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H1 label
    total_mixup_deg0 = round(stats_deg0.total_mixup, NUM_DIGITS)
    total_mixup_deg1 = round(stats_deg1.total_mixup, NUM_DIGITS)
    total_mixup_deg2 = round(stats_deg2.total_mixup, NUM_DIGITS)
    ax.set_title("total mixups: {} (deg 0), {} (deg 1), {} (deg 2) ".format(total_mixup_deg0, total_mixup_deg1, total_mixup_deg2))

    # Draw a horizontal line between the barcodes for visual separation
    draw_barcode_divisor_line(offset, ax)

    # Display the combined plot
    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf",".png"))

def only_A_barcode_combined_3d(A_info, stats_info, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))  # Create a single subplot
    A_deg0 ,A_deg1, A_deg2 = A_info
    stats_deg0, stats_deg1, stats_deg2= stats_info
    # Plot the barcodes for dimension 0 with no offset
    only_A_combined_barcode_helper(ax, A_deg0,y_offset= 0)

    offset = combined_get_max_y(ax)

    # Plot the barcodes for dimension 1 with an offset
    only_A_combined_barcode_helper(ax, A_deg1, y_offset=offset)
    only_A_combined_barcode_helper(ax, A_deg2, y_offset=offset(2))
    # Set the maximum x-axis limits
    combined_get_set_max_x(ax)

    # Set y-axis visibility off
    ax.yaxis.set_visible(False)
    ax.text(-0.045, offset/(offset+12), '$H_0$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H0 label
    ax.text(-0.045, offset/(offset+0.625), '$H_1$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H1 label
    ax.text(-0.045, offset/(offset-0.625), '$H_2$', transform=ax.transAxes, fontsize=POINT_SIZE)  # H2 label
    #total_per_deg0 = round(stats.total_A_persistence(A_deg0), NUM_DIGITS)
    #total_per_deg1 = round(stats.total_A_persistence(A_deg1), NUM_DIGITS)
    #ax.set_title("Total Persistence: {} (Deg 0), {} (Deg 1) ".format(total_per_deg0, total_per_deg1))

    # Draw a horizontal line between the barcodes for visual separation
    draw_barcode_divisor_line(offset, ax)
    total_A_pers_deg0 = round(stats_deg0.total_pers, NUM_DIGITS)
    total_A_pers_deg1 = round(stats_deg1.total_pers, NUM_DIGITS)
    total_A_pers_deg2 = round(stats_deg2.total_pers, NUM_DIGITS)
    ax.set_title("Total Persistence: {} (deg 0), {} (deg 1), {} (deg 2) ".format(total_A_pers_deg0, total_A_pers_deg1, total_A_pers_deg2))
    # Display the combined plot
    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf",".png"))