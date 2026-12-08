import argparse
import gc
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List

import torch
import transformers
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import TaskType, LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict, PeftModel
from utils import *
from collator import Collator
from HFC_Trainer import HFC_Trainer
from prompt import all_prompt
from collator import TestCollator
from torch.utils.data import DataLoader
import torch.nn.functional as F
from evaluate import get_topk_results

os.environ["WORLD_SIZE"] = "1"



def train(args):
    L = args.L
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device_map = {"": 0}
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    if local_rank == 0:
        print(vars(args))

    if ddp:
        device_map = {"": local_rank}

    config = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)
    if config.tie_word_embeddings:
        lora_modules_to_save = ['model.embed_tokens']
    else:
        lora_modules_to_save = ['model.embed_tokens', 'lm_head']

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, model_max_length=args.model_max_length, padding_side="right", trust_remote_code=True
    )
    tokenizer.pad_token_id = 0

    train_data, valid_data = load_datasets(args)
    add_num = tokenizer.add_tokens(train_data.get_new_tokens())
    config.vocab_size = len(tokenizer)

    if local_rank == 0:
        print("add {} new token.".format(add_num))
        print("data num:", len(train_data))
        tokenizer.save_pretrained(args.output_dir)
        config.save_pretrained(args.output_dir)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules.split(","),
        modules_to_save=lora_modules_to_save,
        lora_dropout=args.lora_dropout,
        bias="none",
        inference_mode=False,
        task_type=TaskType.CAUSAL_LM,
        ensure_weight_tying=False,
    )

    def get_training_args(stage_num, epochs, lr):
        return transformers.TrainingArguments(
            seed=args.seed,
            per_device_train_batch_size=args.per_device_batch_size,
            per_device_eval_batch_size=args.per_device_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_ratio=args.warmup_ratio,
            num_train_epochs=epochs,
            learning_rate=lr,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            fp16=args.fp16,
            bf16=args.bf16,
            logging_steps=100,
            logging_strategy="steps",
            disable_tqdm=False,
            optim="adamw_8bit",
            gradient_checkpointing=True,
            eval_strategy="no",
            save_strategy="no",
            output_dir=os.path.join(args.output_dir, f"stage{stage_num}"),
            load_best_model_at_end=False,
            deepspeed=None,
            ddp_find_unused_parameters=False if ddp else None,
        )

    if 'qwen' in args.base_model.lower():
        model_type = 'qwen'
    elif 'llama' in args.base_model.lower():
        model_type = 'llama'
    if args.test_prompt_ids == "all":
        if args.test_task.lower() == "seqrec":
            prompt_ids = range(len(all_prompt["seqrec"]))
        elif args.test_task.lower() == "itemsearch":
            prompt_ids = range(len(all_prompt["itemsearch"]))
        elif args.test_task.lower() == "fusionseqrec":
            prompt_ids = range(len(all_prompt["fusionseqrec"]))
    else:
        prompt_ids = [int(_) for _ in args.test_prompt_ids.split(",")]
    test_data = load_test_dataset(args)
    collator = TestCollator(args, tokenizer)
    all_items = test_data.get_all_items()
    prefix_allowed_tokens = test_data.get_prefix_allowed_tokens_fn(tokenizer, model_type)

    def test(model, stage):
        test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
                                 shuffle=True, num_workers=4, pin_memory=True)
        print("Test data num:", len(test_data))
        model.eval()

        all_token_logprobs = []
        all_generated_tokens = []
        all_target = []
        all_predictions = []
        with torch.no_grad():
            total = 0
            for step, batch in enumerate(tqdm(test_loader)):
                prompt_id = random.choice(prompt_ids)
                test_loader.dataset.set_prompt(prompt_id)

                inputs = batch[0].to(model.device)
                targets = batch[1]
                total += len(targets)

                output = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=args.L+1,
                    prefix_allowed_tokens_fn=prefix_allowed_tokens,
                    num_beams=args.num_beams,
                    num_return_sequences=args.num_beams,
                    output_scores=True,
                    return_dict_in_generate=True,
                    early_stopping=True,
                )
                output_ids = output["sequences"]
                scores = output["sequences_scores"]

                scores_per_step = output["scores"]  # list of length T
                input_len = inputs["input_ids"].shape[1]
                gen_tokens = output_ids[:, input_len:]  # [B*num_beams, T]
                for t, step_scores in enumerate(scores_per_step):
                    log_probs = F.log_softmax(step_scores, dim=-1)

                    tokens_t = gen_tokens[:, t]  # [B*num_beams]

                    token_logprob = log_probs.gather(
                        1, tokens_t.unsqueeze(-1)
                    ).squeeze(-1)  # [B*num_beams]

                    all_token_logprobs.append(token_logprob.cpu())
                    all_generated_tokens.append(tokens_t.cpu())

                output = tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                topk_res, predictions = get_topk_results(output, scores, targets, args.num_beams,
                                                         all_items=all_items if args.filter_items else None)
                all_target.extend(targets)
                all_predictions.extend(predictions)
        result = {
            "targets": all_target,
            "predictions": all_predictions,
        }
        os.makedirs(f"{args.results_file}", exist_ok=True)
        with open(f"{args.results_file}/gen_predictions_{args.dataset}_stage{stage}.json", "w") as f:
            json.dump(result, f, indent=4)
        del test_loader

    if args.train_stage1:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, config=config, torch_dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map=device_map, trust_remote_code=True, attn_implementation="sdpa",
        )
        model.resize_token_embeddings(len(tokenizer))
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)

        for n, p in model.named_parameters():
            if "original_module" in n and any(module_name in n for module_name in lora_config.modules_to_save):
                p.requires_grad = False

        if not ddp and torch.cuda.device_count() > 1:
            model.is_parallelizable = True
            model.model_parallel = True

        model.config.use_cache = False
        if local_rank == 0:
            model.print_trainable_parameters()

        trainer_stage1 = HFC_Trainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=valid_data,
            args=get_training_args(stage_num=1, epochs=args.epochs, lr=args.learning_rate),
            processing_class=tokenizer,
            data_collator=Collator(args, tokenizer, L),
            lambda_fair=args.lambda_fair,
            use_HFC=False
        )

        trainer_stage1.train()

        # save Stage 1 Adapter
        stage1_adapter_path = os.path.join(args.output_dir, "stage1_adapter")
        os.makedirs(stage1_adapter_path, exist_ok=True)
        if local_rank == 0:
            print(f"Saving Stage 1 adapter to {stage1_adapter_path}")
        trainer_stage1.save_model(stage1_adapter_path)
        trainer_stage1.save_state()

        model.cpu()
        del model, trainer_stage1
        gc.collect()
        torch.cuda.empty_cache()
    else:
        stage1_adapter_path = args.stage1_adapter_path
        if local_rank == 0:
            print(f"Skipping Stage 1 training. Using existing adapter at {stage1_adapter_path}")


    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, config=config, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map=device_map, trust_remote_code=True, attn_implementation="sdpa",
    )
    model.resize_token_embeddings(len(tokenizer))
    model = prepare_model_for_kbit_training(model)

    if local_rank == 0:
        print(f"Loading weights from {stage1_adapter_path}")
    model = PeftModel.from_pretrained(model, stage1_adapter_path, is_trainable=True)

    for n, p in model.named_parameters():
        if "original_module" in n and any(module_name in n for module_name in lora_config.modules_to_save):
            p.requires_grad = False

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    model.config.use_cache = False
    if local_rank == 0:
        model.print_trainable_parameters()

    stage2_epochs = getattr(args, 'stage2_epochs', 2)
    stage2_lr = args.learning_rate * 0.1

    trainer_stage2 = HFC_Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=get_training_args(stage_num=2, epochs=stage2_epochs, lr=stage2_lr),
        processing_class=tokenizer,
        data_collator=Collator(args, tokenizer, L),
        lambda_fair=args.lambda_fair,
        train_tau=args.train_tau,
        use_HFC=True,
        tau_type=args.tau_type
    )

    trainer_stage2.train()



    if local_rank == 0:

        merged_model = model.to(torch.float16)
        merged_model = merged_model.merge_and_unload()
        final_model_dir = os.path.join(args.output_dir, "final_merged_model")
        os.makedirs(final_model_dir, exist_ok=True)
        merged_model.save_pretrained(final_model_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_model_dir)
        print(f"Full merged model saved to {final_model_dir}\n\n\n")

    test(model, stage=2)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LLMRec')
    parser = parse_global_args(parser)
    parser = parse_train_args(parser)
    parser = parse_dataset_args(parser)
    parser = parse_test_args(parser)

    args = parser.parse_args()

    train(args)