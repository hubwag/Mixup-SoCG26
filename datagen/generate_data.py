import numpy as np
import csv

def add_noise(A,B,noise_lvl=1):
    num_A = np.shape(A)[0]
    num_B = np.shape(B)[0]
    np.random.seed(18)
    mean = 0
    std_dev = 0.15
    noise = np.random.normal(mean, std_dev, (num_A, 2))
    A = A + noise_lvl*noise
    noise = np.random.normal(mean, std_dev, (num_B, 2))
    B = B + noise_lvl*noise
    
    return A,B

def circle_inside_circle(num_A,num_B):
    A = [(np.sin(t),np.cos(t)) for t in np.linspace(0, 2*np.pi, num_A, endpoint=False)]
    B = [(np.sin(t),np.cos(t)) for t in np.linspace(0, 2*np.pi, num_B, endpoint=False)]
    A = np.array(A)
    B = np.array(B)
    B = B/4

    return A,B

def double_circle_with_random_points(num_A,num_B,bounds=2):
        scaler = 1
        circle1 = [(scaler*np.sin(t)-0.5,scaler*np.cos(t)) for t in np.linspace(0, 2*np.pi, num_A, endpoint=False)]
        circle2 = [(scaler*np.sin(t)+0.5,scaler*np.cos(t)) for t in np.linspace(0, 2*np.pi, num_A, endpoint=False)]
        A = circle1+circle2
        
        x_points = np.random.uniform(-bounds, bounds, num_B)
        y_points = np.random.uniform(-bounds, bounds, num_B)

        #Combine x and y coordinates into a single numpy array
        B = np.column_stack((x_points, y_points))
        B /=4
        
        return A,B

def random_points(num_A,num_B,bounds):
    x_points = np.random.uniform(-bounds, bounds, num_A)
    y_points = np.random.uniform(-bounds, bounds, num_A)
    x2_points = np.random.uniform(-bounds, bounds, num_B)
    y2_points = np.random.uniform(-bounds, bounds, num_B)
    A = np.column_stack((x_points, y_points))
    B = np.column_stack((x2_points, y2_points))

    return A,B

def oval_with_line_through(num_A,num_B):
    A = [(2*np.cos(t),1*np.sin(t)) for t in np.linspace(0,2*np.pi,num_A)]
    B = [(-1,b) for b in np.linspace(-1,1,num_B)]
    A = np.asarray(A)
    B = np.asarray(B)
    np.savetxt("./data/A_point_cloud.txt",A)
    np.savetxt("./data/B_point_cloud.txt",B)
    return A,B

def funky_oval(num_A,num_B):
    A_oval = np.array([(2*np.cos(t),1*np.sin(t)) for t in np.linspace(0,2*np.pi,20)])
    B_oval2 = np.array([(2*np.cos(t),1*np.sin(t)) for t in np.linspace(0,2*np.pi,100)])
    #A_oval = A_oval[A_oval[:, 0] < 0]
    B_oval2 = B_oval2[B_oval2[:, 0] < 0]
    B_bar = [(-0,b) for b in np.linspace(-1,1,100)]
    A_bar = [(-0,b) for b in np.linspace(-1,1,4)]
    #B = [(-1.3,0),(1,0)]
    B = list(B_oval2) + list(B_bar)
    A = list(A_oval) + A_bar
    A = np.asarray(A)
    B = np.asarray(B)

    return A,B

def load_ML_data(dataset):
    from tensorflow import keras
    from tensorflow.keras.utils import to_categorical # it's red but okay
    from keras.datasets import mnist, cifar100

    if dataset == "mnist":
        dataset = mnist
        (x_train, y_train), (x_test, y_test) = dataset.load_data()
        x_train = x_train / 255.
        x_test = x_test / 255.

        x_train_A = x_train[y_train == 7]
        x_train_B = x_train[y_train == 3]
  
        x_train_A =x_train_A.reshape((len(x_train_A),-1))
        x_train_B =x_train_B.reshape((len(x_train_B),-1))
        x_train_A = x_train_A[:500]
        x_train_B = x_train_B[:100]

        return x_train_A,x_train_B

def really_simple_data():
     A = [(0,0),(1,1)]
     B = [(1,0)]
     A = np.array(A)
     B = np.array(B)
     return A,B


def two_non_overlapping_circles(num_A,num_B,bounds=2):
    scaler1 = 2
    scaler2 = 1.5

    scaler_small_circle_red = 1.5
    shift = 3
    squish_factor = 0.2
    circle1 = [(scaler1*np.sin(t)-1.5,scaler1*np.cos(t)) for t in np.linspace(0, 2*np.pi, num_A, endpoint=False)]
    circle2 = [(scaler2*np.sin(t)+shift,scaler2*np.cos(t)) for t in np.linspace(0., 2*np.pi, 8, endpoint=False)]
    A = circle1+circle2

    B_in = [(squish_factor*scaler1*np.sin(t)-1.5,squish_factor*scaler1*np.cos(t))
            for t in np.linspace(0, 2*np.pi, 4, endpoint=False)]
    B_on = [(scaler_small_circle_red*np.sin(t)+shift,
             scaler_small_circle_red*np.cos(t))
            for t in np.linspace(0, 2*np.pi, 16, endpoint=False)]
    
    B = B_in+B_on
    A = np.array(A)
    B = np.array(B)
        
    return A,B


def process_tsv(file_name):
    # Initialize empty lists for storing the coordinates
    A_coords = []  # For T_Cells
    B_coords = []  # For Tumor_Cells

    with open(file_name, 'r') as file:
        reader = csv.DictReader(file, delimiter='\t')
        
        # Iterate through each row in the TSV file
        for row in reader:
            x, y = float(row['x']), float(row['y'])
            
            # Check the cell_type and add the coordinates to the appropriate list
            if row['cell_type'] == 'T_Cells':
                A_coords.append([x, y])
            elif row['cell_type'] == 'Tumor_Cells':
                B_coords.append([x, y])
    
    # Convert lists to NumPy arrays
    A = np.array(A_coords)
    B = np.array(B_coords)
    
    
    return A, B

import numpy as np

def load_coordinates_from_txt(file_path):
    """
    Load coordinates from a text file and convert them to a numpy array.
    
    Parameters:
    file_path (str): Path to the text file containing coordinates
    
    Returns:
    numpy.ndarray: A 2D array where each row contains the x, y, z coordinates
    
    Raises:
    ValueError: If the file is empty or contains invalid data
    FileNotFoundError: If the file doesn't exist
    """
    try:
        # Read all lines from the file
        with open(file_path, 'r') as file:
            lines = file.readlines()
            
        if not lines:
            raise ValueError("The file is empty")
            
        # Convert each line to a list of floats
        coordinates = []
        for line_num, line in enumerate(lines, 1):
            try:
                # Split the line and convert to floats
                coords = [float(x) for x in line.strip().split()]
                
                # Check if we have exactly 3 coordinates
                if len(coords) != 3:
                    raise ValueError(f"Line {line_num} does not contain exactly 3 coordinates")
                    
                coordinates.append(coords)
                
            except ValueError as e:
                # If the error is from our check above, raise it as is
                if "exactly 3 coordinates" in str(e):
                    raise
                # Otherwise, it's a parsing error
                raise ValueError(f"Invalid data on line {line_num}: {line.strip()}")
                
        # Convert to numpy array
        return np.array(coordinates)
    
    except FileNotFoundError:
        raise FileNotFoundError(f"The file {file_path} was not found")