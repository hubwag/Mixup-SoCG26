import os
import sys

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from plot_code import plotting
from analysis import library
from datagen import generate_data
import matplotlib.pyplot as plt
from datagen import subsampling
from analysis import pipeline_stats as pp
from analysis import pipeline

import numpy as np

num_a = 17
num_b = 15
noise_lvl = 0.3
library.create_delete_data_folder()

def circle(N, sh=0):
    ts = np.linspace(sh, sh + 2*np.pi, N, endpoint=False)
    xs = np.sin(ts)
    ys = np.cos(ts)
    return np.array([xs,ys]).T    

def paper_example_0_deg(num):
    num_A = num_B = num    
    sh = 2*np.pi/num_A/2
    A = circle(num_A)
    B = circle(num_B, sh)
    return A, B

def paper_example_0_deg_2(num):
    num_A = num_B = num    
    sh = 2*np.pi/num_A/20
    A = circle(num_A)
    B = circle(num_B, sh)
    return A, B


def paper_example_1_deg(num):
    num_A = num
    num_B = num * 4
    A = circle(num_A)
    B = circle(num_B)
    B = B*1.1
    return A, B

def paper_example_1_deg_smaller(num):
    num_A = num
    num_B = 3
    A = circle(num_A)
    B = circle(num_B, np.pi/4)
    B = B*0.9
    return A, B

def paper_example_split(num):
    num_A = num
    num_B = num_A
    A = circle(num_A)
    A = A[np.abs(A[:, 1])>0.3]
    B = circle(num_B)
    B2 = np.linspace([-1, -0.85],[1,0.85], num//2)
    B = B
    return A, np.concatenate((B, B2))


def simple_example(num):    
    A = circle(4)
    B = circle(4+num, sh=np.pi/4)
    B = B*0.8
    return A, B

def ex_big(a, b):
    A = np.concatenate([circle(np.random.randint(3,5))/3+x for x in np.random.rand(a, 2)])
    B = np.concatenate([circle(np.random.randint(4,6))/3+x for x in np.random.rand(b, 2)])
    
    return np.array(A).reshape(-1, 2), np.array(B).reshape(-1, 2)

np.random.seed(7)

#A,B = paper_example_1_deg(40)
#A, B = ex_big(10, 5)
#A, B = paper_example_1_deg(3)

A, B = simple_example(0)

data_name = "OUTER_CIRCLE"

A,B = generate_data.add_noise(A,B,0.5)
pipeline.pipeline(A, B, data_name, dimension=1)
r = pp.pipeline_stats(A, B, max_dim=1)

barcodes1 = r[1][1]
barcodes1 = barcodes1[:, [0,2,1]]

barcodes0 = r[1][0]
barcodes0 = barcodes0[:, [0,2,1]]

print(barcodes0)
print(barcodes1)



    