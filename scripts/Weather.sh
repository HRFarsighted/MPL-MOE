#!/bin/bash
export PYTHONPATH=/path/to/project_root:$PYTHONPATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

data_path="Weather"
seq_len=96

log_path="./Results/${data_path}/8.27/"
mkdir -p $log_path
for pred_len in 96 192 336 720
do
  for learning_rate in 1e-3 1e-4
  do
    for batch_size in 32 16 8
    do
      for e_layer in 1 6
      do
        for d_layer in 2 
        do
          for dropout_n in 0.1 0.2
          do
            for channel in 32 64 128 256 512 
            do
              for d_ff in 32 64 128 256 512
              do
                python train.py \
                --data_path $data_path \
                --batch_size $batch_size \
                --num_nodes 21 \
                --seq_len $seq_len \
                --pred_len $pred_len \
                --epochs 50 \
                --seed 2022 \
                --channel $channel \
                --learning_rate $learning_rate \
                --dropout_n $dropout_n \
                --e_layer $e_layer \
                --d_ff $d_ff \
                --d_layer $d_layer >"${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_df${d_ff}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
                sleep 1  
              done
            done
          done
        done
      done
    done
  done
done    

# pred_len = 192
# pred_len=192
# learning_rate=1e-4
# channel=256
# e_layer=1
# d_layer=2
# dropout_n=0.1

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 21 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len 336
# pred_len=336
# learning_rate=1e-4
# channel=256
# e_layer=1
# d_layer=2
# dropout_n=0.1

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 21 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --head 8 \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len 720
# pred_len=720
# learning_rate=1e-4
# channel=256
# e_layer=1
# d_layer=1
# dropout_n=0.1

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 21 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &