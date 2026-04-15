set -e
pip install --upgrade faster-whisper==1.1.1 && pip install --upgrade ctranslate2==4.5.0
if [ ! -d "$HOME/.cache/torch" ]; then
    mkdir -p "$HOME/.cache/torch"
fi
if [ ! -d "$HOME/.cache/torch/hub/checkpoints/" ]; then
    mkdir -p "$HOME/.cache/torch/hub/checkpoints/"
fi
cp -r /inspire/hdd/global_user/niuzhikang-240108120093/pretrain_ckpt/hub ~/.cache/torch
cp /inspire/hdd/global_user/niuzhikang-240108120093/pretrain_ckpt/utmos22_strong_step7459_v1.pt ~/.cache/torch/hub/checkpoints/
cp -r /inspire/hdd/global_user/niuzhikang-240108120093/pretrain_ckpt/s3prl ~/.cache
gpu_nums=1 # default 4
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:`python3 -c 'import os; import torch; print(os.path.dirname(torch.__file__) +"/lib")'`

exp_name=/inspire/hdd/project/multilingualspeechrecognition/niuzhikang-240108120093/F5-TTS/results/F5TTS_v1_Base_
librispeech_test_clean_path=/inspire/dataset/librispeech/v1/test-clean/
infer_setting=seedNone_euler_nfe32_vae_ss-1_cfg2.0_speed1.0

log_dir="$exp_name/logs"
mkdir -p "$log_dir"
rms=0.1
export CUDA_VISIBLE_DEVICES=0
# for weight in 0.75 1.25 ; do
for ckpt in 400000;do
    log_file="${log_dir}/${ckpt}_${rms}_log.txt"
     echo "Task: $task" | tee -a "$log_file"
    gen_wav_dir="$exp_name${ckpt}/ls_pc_test_clean/${infer_setting}/"
    echo $gen_wav_dir | tee -a "$log_file"
    python src/f5_tts/eval/eval_utmos.py --audio_dir $gen_wav_dir  | tee -a "$log_file"
    # for task in wer sim;do    
    #     python src/f5_tts/eval/eval_librispeech_test_clean.py --eval_task $task -g $gen_wav_dir -p $librispeech_test_clean_path -n $gpu_nums --local | tee -a "$log_file"
    # done
done