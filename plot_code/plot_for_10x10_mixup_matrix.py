import numpy as np
import matplotlib.pyplot as plt

import plotting

datasets = ['cifar', 'mnist']

cifar_names = '''
    plane										
    car										
    bird										
    cat										
    deer										
    dog										
    frog										
    horse										
    ship										
    truck'''.split()


for dataset in datasets:
    M = np.loadtxt(f'{dataset}_10x10_2.txt')

    x = list(range(10))

    fig = plt.figure()
    ax = fig.add_subplot(111)
    cax = ax.matshow(M, interpolation='nearest')
    fig.colorbar(cax)

    ax.set_xticks(x)
    ax.set_yticks(x)
    if dataset == 'cifar':
        ax.set_yticklabels([f"({nm}) {i}" for i,nm in enumerate(cifar_names)])
    plt.title('total-mixup$_\%(X_i,X_j) \in [0,1]$')
    plt.tight_layout()
    plt.savefig(f'{dataset}_10x10.pdf')
#plt.show()
