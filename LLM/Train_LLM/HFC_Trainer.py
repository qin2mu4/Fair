
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Union, Any
from transformers import Trainer


class HFC_Trainer(Trainer):

    def __init__(
            self,
            tau_type=None,
            train_tau=False,
            lambda_fair=1.0,
            use_HFC=False,
            *args,
            **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.use_HFC = use_HFC
        if use_HFC:
            self.lambda_fair = lambda_fair
            self.train_tau = train_tau
            token_pos = []
            end_pos = len(self.processing_class)
            vocab_sizes = self.train_dataset.get_layer_new_tokens()
            self.sid_layer_num = len(vocab_sizes)
            for i, sizes in enumerate(vocab_sizes[::-1]):
                token_pos.append([end_pos - sizes, end_pos]) 
                end_pos -= sizes
            self.token_pos = token_pos[::-1]

            if self.train_dataset.token_num_dict is None:
                self.train_dataset.get_token_num_dict()
            token_num_dict = self.train_dataset.token_num_dict

            self.log_freq_bias = []
            for i in range(self.sid_layer_num):
                sorted_keys = sorted(token_num_dict[i].keys())
                freqs = torch.tensor([token_num_dict[i][k] for k in sorted_keys], dtype=torch.float32)
                probs = freqs / freqs.sum()
                log_probs = torch.log(probs + 1e-8)
                self.log_freq_bias.append(log_probs)

            if not hasattr(self.model, 'HFC_tau'):
                if self.train_tau:
                    self.model.HFC_tau = nn.ParameterList(
                        [nn.Parameter(torch.tensor(1.0)) for _ in range(self.sid_layer_num)]
                    )
                    self.model.HFC_tau.to(self.model.device)
                else:
                    self.HFC_tau = []
                    for l in range(self.sid_layer_num):
                        if tau_type == 'reverse':
                            tau_val = (self.sid_layer_num - l) / self.sid_layer_num
                        elif 'num' in tau_type:
                            tau_type = tau_type.split('_')[-1]
                            tau_val = float(tau_type)
                        else:
                            tau_val = (l + 1) / self.sid_layer_num
                        self.HFC_tau.append(torch.tensor(tau_val, dtype=torch.float32, device=self.args.device))



    def training_step(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]],
                      num_items_in_batch=None) -> torch.Tensor:
        model.train()
        inputs = self._prepare_inputs(inputs)

        # forward
        outputs = model(**inputs)
        logits = outputs["logits"]  # (batch_size, seq_len, vocab_size)
        labels = inputs["labels"]
        del inputs

        if not self.use_HFC:
            train_loss = outputs["loss"]
        else:
            shift_logits = logits[..., :-1, :].contiguous()  # (B, L-1, V)
            shift_labels = labels[..., 1:].contiguous()  # (B, L-1)

            B, L, V = shift_logits.size()

            sid_mask = torch.zeros_like(shift_labels, dtype=torch.bool)
            layer_indices = torch.zeros_like(shift_labels, dtype=torch.long) - 1

            eos_token_id = self.processing_class.eos_token_id

            for i in range(B):
                label_row = labels[i]
                mask = (label_row == eos_token_id)
                if mask.any():
                    idx = torch.arange(label_row.size(0), device=label_row.device)
                    masked_idx = torch.where(mask, idx, torch.full_like(idx, label_row.size(0)))
                    first_pos = masked_idx.min().item()
                    start_pos = first_pos - self.sid_layer_num - 1
                    end_pos = first_pos - 1
                    if start_pos >= 0:
                        sid_mask[i, start_pos:end_pos] = True
                        layer_indices[i, start_pos:end_pos] = torch.arange(self.sid_layer_num,
                                                                           device=layer_indices.device)

            flat_logits = shift_logits.view(-1, V)
            flat_labels = shift_labels.view(-1)
            flat_sid_mask = sid_mask.view(-1)
            flat_layer_indices = layer_indices.view(-1)

            non_sid_logits = flat_logits[~flat_sid_mask]
            non_sid_labels = flat_labels[~flat_sid_mask]
            loss_non_sid = F.cross_entropy(non_sid_logits, non_sid_labels, ignore_index=-100)

            sid_logits = flat_logits[flat_sid_mask]  # (N_sid, V)
            sid_labels = flat_labels[flat_sid_mask]  # (N_sid,)
            sid_layers = flat_layer_indices[flat_sid_mask]  # (N_sid,)

            loss_sid = 0.0
            valid_sid_count = 0

            for l in range(self.sid_layer_num):
                layer_mask = (sid_layers == l)
                if layer_mask.sum() == 0:
                    continue

                l_logits = sid_logits[layer_mask]  # (N_l, V)
                l_labels = sid_labels[layer_mask]  # (N_l,)

                v_start, v_end = self.token_pos[l]
                l_logits_layer = l_logits[:, v_start:v_end].clone()

                if self.train_tau:
                    tau = F.softplus(self.model.HFC_tau[l])
                else:
                    tau = self.HFC_tau[l]
                bias = self.log_freq_bias[l].to(l_logits_layer.device)

                l_logits_adjusted = l_logits_layer + tau * bias

                l_labels_layer = l_labels - v_start

                loss_sid += F.cross_entropy(l_logits_adjusted, l_labels_layer)
                valid_sid_count += 1

            loss_sid = loss_sid / max(valid_sid_count, 1)

            train_loss = loss_non_sid + self.lambda_fair * loss_sid

        kwargs = {}
        self.accelerator.backward(train_loss, **kwargs)
        return train_loss.detach() / self.args.gradient_accumulation_steps

