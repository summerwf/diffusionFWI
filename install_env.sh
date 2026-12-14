#!/bin/bash
# 
# Installer for package
# 
# Run: ./install_env.sh
# 

echo 'Creating Package environment'
conda env create -f environment.yml
conda activate cdifffwi
CUDA_HOME=/usr/local/cuda pip install --no-build-isolation deepwave==0.0.9

echo 'Done!'

