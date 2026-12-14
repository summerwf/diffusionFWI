# General information
Code for [Geological and Well prior assisted full waveform inversion using conditional diffusion models](https://academic.oup.com/gji/article/) - **Fu Wang, Xinquan Huang#, Tariq Alkhalifah.**

# Project structure
This repository is organized as follows:

* :open_file_folder: **cdifffwi**: python library containing base code;
* :open_file_folder: **data**: folder containing data and the code used to generate the data;
* :open_file_folder: **scripts**: set of python scripts used to run experiments;


## Getting started :space_invader: :robot:
Simply run:
```
./install_env.sh
```
It will take some time, if at the end you see the word `Done!` on your terminal you are ready to go. 

Remember to always activate the environment by typing:
```
conda activate cdifffwi
```

## Pretraining of diffusion prior
Download the source code from [link](https://zenodo.org/records/15803719), and OpenFWI dataset from [link](https://openfwi-lanl.github.io/docs/data.html). And then simply run 
```
accelerate launch ddpm_cfg_pretrain.py
```
for training and then used for conditional diffusion FWI.

## FWI
The velocity models are stored in `data`. The synthetic observed data are generated using the forward modeling included in the scripts. Run
```
bash cd-diff-fwi.sh
```
for inversion. After finished, the inverted velocity models will be saved in the `results` folder.

**Disclaimer:** All experiments have been carried on a Intel(R) Xeon(R) CPU @ 2.30GHz equipped with a single NVIDIA GEForce A100 GPU. Different environment 
configurations may be required for different combinations of workstation and GPU.


## Acknowledgement
This code is developed based on open-sourced projects [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).