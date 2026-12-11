# Galaxy Autoencoders
 
Denoising and reconstruction of galaxy images with a Dense autoencoder and a Convolutional autoencoder, trained on the Galaxy10 DECaLS dataset.
 
*Assignment 3: Autoencoders & Applications*
 
## Overview
 
Galaxy images contain noise that hides faint details. This project trains two autoencoders on 64 × 64 RGB galaxy images and compares them on two applications:
 
1. **Image denoising:** noisy image in, clean image out.
2. **Image reconstruction:** clean image in, reconstructed image out.
 
Both models use the same data split, input pipeline, optimizer (Adam), loss (MSE), batch size (32) and number of epochs (20), so the comparison is fair.
 
## Dataset
 
| Property | Value |
|---|---|
| Name | Galaxy10 DECaLS |
| Source | [Zenodo, record 10845026](https://zenodo.org/records/10845026) |
| Images | 17,675 |
| Original size | 256 × 256 × 3 (RGB, `uint8`) |
| Classes | 10 galaxy shape classes (class 4 is the smallest with 333 images) |
 
The notebook downloads the file (about 2.5 GB) automatically. The dataset is not included in this repository.
 
## Method
 
- **Preprocessing:** resize to 64 × 64, scale pixels to [0, 1], split 70% / 15% / 15% (train / validation / test), augment class 4 in the training set only (flips, rotation, brightness), add Gaussian noise (std 0.1) for denoising.
- **Model 1, Dense autoencoder:** 12,288 → 128 → 32 → 16 → 32 → 128 → 12,288. 3,167,568 parameters.
- **Model 2, Convolutional autoencoder:** Conv(32) → Pool → Conv(16) → Pool → Conv(8) → Up → Conv(16) → Up → Conv(32) → Conv(3). 13,355 parameters.
 
## Results (test set)
 
| Model | Application | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ | Parameters | Training time |
|---|---|---:|---:|---:|---:|---:|
| Dense AE | Denoising | 0.00448 | 23.88 | 0.438 | 3,167,568 | 35.93 s |
| CNN AE | Denoising | 0.00178 | 27.63 | 0.534 | 13,355 | 94.39 s |
| Dense AE | Reconstruction | 0.00444 | 23.92 | 0.439 | 3,167,568 | 35.93 s |
| CNN AE | Reconstruction | 0.00174 | 27.73 | 0.539 | 13,355 | 94.39 s |
 
The convolutional autoencoder is better in both applications. It keeps the galaxy shape and nearby bright stars, while the Dense model outputs a similar blurry blob for every galaxy. Note that the CNN bottleneck (2,048 values) is larger than the Dense one (16 values), so part of the gain comes from the larger code. Training times depend on the hardware used.
 
## Repository contents
 
| File | Description |
|---|---|
| `galaxy_autoencoders.ipynb` | Full notebook: data analysis, preprocessing, both models, training, applications and evaluation |
| `Galaxy_Autoencoders_Report.pdf` | Project report |
| `dense_autoencoder.keras` | Trained Dense autoencoder (created by running the notebook) |
| `cnn_autoencoder.keras` | Trained Convolutional autoencoder (created by running the notebook) |
 
## How to run
 
1. Install the requirements:
 
   ```bash
   pip install tensorflow h5py numpy matplotlib scikit-learn pydot
   ```
 
   Graphviz must also be installed for the architecture diagrams (`plot_model`).
 
2. Open the notebook in Jupyter or Google Colab (a GPU is recommended) and run all cells in order. The first cell downloads the dataset.
 
3. To reuse the trained models:
 
   ```python
   from tensorflow.keras.models import load_model
   cnn_ae = load_model("cnn_autoencoder.keras")
   ```
 
## Limitations
 
- Only Gaussian noise with one noise level was tested.
- Images are reduced to 64 × 64, so fine detail is lost before training.
- Each model was trained once, so run-to-run variation is not reported.
 
## References
 
- Galaxy10 DECaLS dataset, Zenodo: https://zenodo.org/records/10845026
- Hinton, G. E. and Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313, 504-507.
- Vincent, P. et al. (2008). Extracting and composing robust features with denoising autoencoders. *ICML*.
- Wang, Z. et al. (2004). Image quality assessment: from error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600-612.
- Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
 
