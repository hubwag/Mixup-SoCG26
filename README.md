Supplementary code for: "Mixup barcodes: quantifying geometric-topological interactions between point clouds" by H Wagner, N Arustamyan, M Wheeler, P Bubenik

- Synthetic low-dimensional data can be generated using the scripts in datagen folder.
- Intermediate representations of an MLP can be generated using keras_layers_vis.ipynb script. It runs on colab with GPU.

- The mixup barcode pipeline is in the analysis folder. It uses a modified version of the image persistence version of ripser. The algorithm presented in the paper is more general and can be used with any implementation that provides index persistence and index image persistence pairs with consistent indexing.
