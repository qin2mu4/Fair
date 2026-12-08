export CUDA_VISIBLE_DEVICES=7


python genrec/trainers/rqvae_trainer.py config/SID/amazon2018/rqvae.gin --split industrial --ot_weight 0.5 --do_dcr 0,1,2,3
