import plotting
from ..analysis import library
from ..datagen import generate_data
import matplotlib.pyplot as plt
from ..analysis import pipeline_stats as pp
from ..analysis import pipeline
import numpy as np

from mixup_barcode_plots import plot_mixup_barcode

plt.rcParams.update({'font.size': 12})


bs = [0,0]
bsU = [0,0]
bs[0] = np.loadtxt('c:/work/double_torus_matched_barcode_500_500_0.txt')
bs[1] = np.loadtxt('c:/work/double_torus_matched_barcode_500_500_1.txt')

bsU[0] = np.loadtxt('c:/work/double_torus_UNION_barcode_500_500_0.txt')
bsU[1] = np.loadtxt('c:/work/double_torus_UNION_barcode_500_500_1.txt')

X = [bs[0].copy(), bs[1].copy(), bs[1].copy(), bsU[0], bsU[1], bsU[1], bs[0], bs[1], bs[1]]

for x in X:
    death=x[:, 1]
    x[:] = x[death.argsort()] # from the right!

k = 5

X[2] = X[2][-k:]
X[5] = X[5][-k:]
X[8] = X[8][-k:]

for i in range(3):
    X[i][:, 2] = X[i][:, 1]

# X = np.array(X)

inc = '$A \hookrightarrow A \cup B$'

labels = [f"$A$, deg 0 ", f"$A$, deg 1", "deg 1 (closeup)",    
          "$A\cup B$, deg 0", "$A\cup B$, deg 1", "deg 1 (closeup)",
          f"mixup $A,B$, deg 0", f"mixup $A,B$, deg 1", "deg 1 (closeup)",
          ]

#labels_sup = "mixup barcodes for $A$", "standard barcode for $A \cup B$", "standard barcode for $A \cup B$"

for i, x in enumerate(X):    
    ax = plt.subplot(3,3, i+1)
    ax.axes.get_yaxis().set_visible(False)
    plt.title(labels[i])
    #plt.suptitle(labels_sup[i//3])
    #m = '|' if i in [2,5] else None
    lw = 2.0 if i in [2,5,8] else 1.0
    plot_mixup_barcode(x, marker=None, lw=lw);


plt.tight_layout()

for ex in '.png .pdf'.split():
    plt.savefig(f'double_tori_barcodes{ex}')


plt.show()
