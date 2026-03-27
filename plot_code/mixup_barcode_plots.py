import numpy as np
import matplotlib.pyplot as plt
from analysis import pipeline_stats

IMAGE_BAR_COLOR = 'lightsteelblue'


def plot_mixup_barcode(barcode, sort_by_death=True, marker=None, lw=1):
    if sort_by_death:
        death = barcode[:, 1]
        barcode = barcode[np.lexsort([death])] # from the right!    
    
    for h, (b, dA, dU) in enumerate(barcode):
        plt.plot([b, dA], [h, h], c=IMAGE_BAR_COLOR, linewidth=lw, marker=marker)

        if dA > dU:
            plt.plot([dU, dA], [h, h], c='k', linewidth=lw, marker=marker) 
    

def plot_mixup_barcode_subplot(ax, barcode, sort_by_lifetime=True, marker=None, lw=1, title="", mixup = True):
    if sort_by_lifetime:
        lifetime = barcode[:, 1]-barcode[:, 2]
        barcode = barcode[np.lexsort([lifetime])] 
    else:
        death = barcode[:, 1]
        barcode = barcode[np.lexsort([death])]
    
    if mixup:
        total_mixup = str(round(sum(barcode[:,1]-barcode[:,2]),2))
        total_mixup = " total mixup: " + total_mixup
    else:
        total_mixup = " "

    for h, (b, dA, dU) in enumerate(barcode):
        ax.plot([b, dA], [h, h], c=IMAGE_BAR_COLOR, linewidth=lw, marker=marker) 

        if dA > dU:
            if total_mixup != " ":
                ax.plot([dU, dA], [h, h], c='black', linewidth=lw, marker=marker)

    # Set the title if provided
    if title:
        plot_title = title + total_mixup
        ax.set_title(plot_title)
    ax.get_yaxis().set_visible(False)



def two_D_mixup_barcode(barcode_deg0, barcode_deg1, main_title, save_path, mixup = True, sort = True):
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))  # Adjust figure size as needed
    plot_mixup_barcode_subplot(axs[0], barcode_deg0, title = "Deg 0", mixup = mixup, sort_by_lifetime= False)
    plot_mixup_barcode_subplot(axs[1], barcode_deg1, title = "Deg 1", mixup = mixup, sort_by_lifetime= False)

    xlims = [
        axs[0].get_xlim(),
        axs[1].get_xlim()
    ]
    
    # Find the global min and max x-limits
    min_xlim = min(xlim[0] for xlim in xlims)
    max_xlim = max(xlim[1] for xlim in xlims)
    
    # Set the unified x-limits for both subplots
    axs[0].set_xlim(min_xlim, max_xlim)
    axs[1].set_xlim(min_xlim, max_xlim)


    plt.tight_layout()
    fig.suptitle(main_title.replace("_", " -> "))
    plt.savefig(save_path+"/"+main_title+"_barcode.png")
    plt.savefig(save_path+"/"+main_title+"_barcode.pdf")
    plt.close()

def plot_AuB_barcode(mixup_barcode, save_path):
    # plots the AuB standard persistence barcode
    marker = None
    lw = 1
    for h, (b, dA, _) in enumerate(mixup_barcode):
        plt.plot([b, dA], [h, h], c='blue', linewidth=lw, marker=marker) 


    plt.tight_layout()
    main_title = "AuB Std Persistence"
    plt.title(main_title)
    plt.savefig(save_path+"/"+main_title+"_barcode")
    plt.savefig(save_path+"/"+main_title+"_barcode"+".pdf")
    plt.close()


def plot_mixup_barcode_3d(path, barcode0, barcode1, barcode2, sort_by_death=True, marker=None, lw=1):
    maxh = 0
    hs = []
    plt.figure(figsize=(6, 6))
    scale_factor = 1

    for i, barcode in enumerate([barcode0, barcode1, barcode2]):
        if sort_by_death:
            death = barcode[:, 1]
            barcode = barcode[np.lexsort([death])]  # Sort by death times

        for h, (b, dA, dU) in enumerate(barcode):
            code_amt = len(barcode)
            y_pos = 0
            if code_amt - h <= 10:  # Spread out the last 10 lines
                y_pos = maxh + scale_factor * h + (h - (code_amt - 10)) * 5 # Extra spacing for the last 10
            else:  # Compress earlier lines
                y_pos = maxh + scale_factor * h

            plt.plot([b, dA], [y_pos, y_pos], c=IMAGE_BAR_COLOR, linewidth=lw, marker=marker)
            if dA > dU:
                plt.plot([dU, dA], [y_pos, y_pos], c='k', linewidth=lw, marker=marker)

            if h == code_amt-1:
                maxh = y_pos
 
        maxh += 25  # Add spacing between sections
        hs.append(maxh)

    # Add y-axis labels outside the plot
    
    y_positions = [hs[0]//2, (hs[1]-hs[0])//2+hs[0],(hs[2]-hs[1])//2+hs[1]]

    plt.text(-2, y_positions[0], r'$H_0$', fontsize=18, ha='right')
    plt.text(-2, y_positions[1], r'$H_1$', fontsize=18, ha='right')
    plt.text(-2, y_positions[2], r'$H_2$', fontsize=18, ha='right')

    plt.tight_layout()  # Ensures proper spacing
    plt.gca().axes.get_yaxis().set_visible(False)

    plt.xlabel('r')
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
