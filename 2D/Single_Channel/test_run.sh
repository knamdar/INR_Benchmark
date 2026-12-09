#!/usr/bin/env bash
source /home/ernest/anaconda3/bin/activate base
cd /home/ernest/Desktop/Projects/INR/2D/Single_Channel
export TUNE_TRIALS=2
export TUNE_EPOCHS=1
export EPOCHS=1
export BATCH_SIZE=65536
bash run_compare_models.sh
