export CUDA_VISIBLE_DEVICES=4

python genrec/trainers/rqvae_trainer.py config/SID/amazon2018/rqvae.gin --split l_beauty --ot_weight 0.1 --do_dcr 0,1,2,3
