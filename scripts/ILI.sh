#!/bin/bash
export PYTHONPATH=/path/to/project_root:$PYTHONPATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

data_path="ILI"
seq_len=36

log_path="./Results/${data_path}/8.27/"
mkdir -p $log_path
for pred_len in 24 36 48 60
do
  for learning_rate in 1e-4 1e-3
  do
    for batch_size in 16 32 64 8
    do
      for e_layer in 1 
      do
        for d_layer in 1
        do
          for dropout_n in 0.1 0.2
          do
            for channel in 16 32 64 128 256 
            do
              for d_ff in 16 32 64 128 256
              do
                python train.py \
                --data_path $data_path \
                --batch_size $batch_size \
                --num_nodes 7 \
                --seq_len $seq_len \
                --pred_len $pred_len \
                --epochs 150 \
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


# data_path="ILI"
# seq_len=36
# batch_size=16

# # pred_len = 24
# pred_len=24
# learning_rate=1e-4
# channel=16
# e_layer=1
# d_layer=1
# dropout_n=0.1

# log_path="./Results/${data_path}/"
# mkdir -p $log_path
# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 6666 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer \
#   --model_name $model_name \
#   --num_workers 10 \
#   --d_llm 768 > $log_file &

# # pred_len = 36
# pred_len=36
# learning_rate=1e-4
# channel=16
# e_layer=1
# d_layer=1
# dropout_n=0.1

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 150 \
#   --seed 6666 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len = 48
# pred_len=48
# learning_rate=2.5e-3
# channel=16
# e_layer=1
# d_layer=1
# dropout_n=0.3

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 8888 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len = 60
# pred_len=60
# learning_rate=1e-4
# channel=32
# e_layer=1
# d_layer=1
# dropout_n=0.1

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 8888 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &