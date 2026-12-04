# codebook ecapa의 train.py
# _model.py와 같이 사용

import os
import random
import warnings
import torch
import argparse
import numpy as np
import torch.nn as nn
import torch.optim as opt
import soundfile as sf
import librosa
import torchaudio
import torch.nn.functional as F
import sys
 
from torch.utils.data import DataLoader, Dataset
from transformers import WavLMModel
from ecapa import ECAPA_TDNN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from _model import *
from _dataloader import ALLDataset, KoreanTestDataset, VoxCelebTestDataset
from utils import WarmupExpLR, WeightedSumLayers
from collections import defaultdict
from loss import AAMsoftmax
from eval_tools import ComputeErrorRates, ComputeMinDcf, tuneThresholdfromScore
 

warnings.filterwarnings(action='ignore')

random_seed = 424
np.random.seed(random_seed)
torch.manual_seed(random_seed)
random.seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_args():
    parser = argparse.ArgumentParser()
    
    # Resources
    parser.add_argument('--cpus', default=48, help='num_workers cpus for dataloader') # print(os.cpu_count())
    
    # Dataset
    parser.add_argument('--wav1_path', default=os.path.join('..', '..', '..', 'vol-1','voxceleb1','dev','wav'))
    parser.add_argument('--wav1_test_path', default=os.path.join('..', '..', '..', 'vol-1','voxceleb1','test','wav'))
    parser.add_argument('--annot_path', default=os.path.join('..', '..', '..', 'vol-1','voxceleb1','pair','veri_test_cleaned.txt')) # vox1_O
    parser.add_argument('--musan_path', default=os.path.join('..', '..', '..', 'vol-1','musan','musan'))
    parser.add_argument('--dns_path', default=os.path.join('..', '..', '..', 'vol-1','dns','datasets','noise'))
    parser.add_argument('--rir_path', default=os.path.join('..', '..', '..', 'vol-1','rir','RIRS_NOISES','simulated_rirs'))
    parser.add_argument('--wav2_path', default=os.path.join('..', '..', '..', 'vol-1','voxceleb2','dev','dev','aac'))
    parser.add_argument('--wav2_test_path', default=os.path.join('..', '..', '..', 'vol-1','voxceleb2','test','aac'))
    parser.add_argument('--kor_path', default=os.path.join('..', '..', '..', 'vol-1','aihub','kor_recog','data','val','wav'))
    parser.add_argument('--sampling_rate', default=16000)
    parser.add_argument('--train_segment_len', default=3, help='3s on wavlm, 2s on redimnet')
    parser.add_argument('--extra_train_segment_len', default=1, help='for lft sample len') #################  check this
    parser.add_argument('--augment_prob', default=0.6, help='augmentation probability')
    parser.add_argument('--use_aug', default=True, type=bool)
    parser.add_argument('--dataset_option', default='vox2', type=str, choices=['vox1','vox2','both'])
    parser.add_argument('--train_kor', default=False, type=bool) ############ check this

    # Train Hyperparameter
    parser.add_argument('--train_mode', default='pretrain', type=str, choices=['pretrain', 'finetune', 'extrafinetune']) # train only ecapa, backbone+ecapa, backbone+ecapa with another length
    parser.add_argument('--epochs', default=20, type=int, choices=[20, 5, 2])  # pretrain : 20, finetune : 5, extrafinetune : 2 ########## check this
    # parser.add_argument('--learning_rate', default=1e-4, type=float)
    parser.add_argument('--learning_rate', default=1e-5, type=float) # default = 1e-5
    parser.add_argument('--lr_gamma', default=0.95, type=float)
    parser.add_argument('--lr_step', default=3, type=int) # default = 2
    parser.add_argument('--train_batch_size', default=128, type=int) ########## check this (default = 128)
    parser.add_argument('--aam_margin', default=0.1, type=float) # default = 0.1
    parser.add_argument('--aam_margin_large', default=0.4, type=float) ############# check this on extrafinetune mode
    # parser.add_argument('--aam_scale', default=30, type=float)
    parser.add_argument('--aam_scale', default = 30, type = float) # default = 15
    parser.add_argument('--topk_k', default=5, type=int)
    parser.add_argument('--topk_margin', default=0.1, type=float)
    
    parser.add_argument('--warmup_ratio', default = 0.2, type = float) # default = 0.1
    # parser.add_argument('--lr_max', default = 5e-4, type = float) 
    # parser.add_argument('--lr_min', default = 5e-5, type = float) 
    parser.add_argument('--lr_max', default = 1e-4, type = float) # default = 1e-4
    parser.add_argument('--lr_min', default = 1e-5, type = float) # default = 1e-5
    
    # Model Hyperparameter
    ## Backbone Parameter
    parser.add_argument('--backbone_name', default="microsoft/wavlm-base-plus", type=str)
    ## Model Parameter
    parser.add_argument('--model_name', default='codebook-ecapa', type=str)
    parser.add_argument('--G', default = 4, type = int, help = '# of archives')
    parser.add_argument('--T', default = 1, type = int, choices = [1, 2, 3], help = 'Train segment length (sec)')
    parser.add_argument('--eval_T', default = None, type = int, help = 'Test segment length (sec), default : same as --T')
    ## TVAMSP module (Transformer layer -> Vector Archive Mapping -> ASP)
    parser.add_argument('--archive_len', default = 149, type = int, help = 'l2, # of vectors per archive (149 = 3s of WavLM frames)')
    parser.add_argument('--tf_heads', default = 8, type = int, help = '# of heads of the Transformer layer')
    parser.add_argument('--tf_ffn_dim', default = 2048, type = int, help = 'feed-forward dim of the Transformer layer')
    parser.add_argument('--tf_dropout', default = 0.1, type = float)
    parser.add_argument('--asp_channels', default = 128, type = int)
    ## Ablation (Table 4)
    parser.add_argument('--no_transformer', action = 'store_true', help = 'remove the Transformer layer')
    parser.add_argument('--no_transformer_residual', action = 'store_true', help = 'remove the residual connection around the Transformer layer')
    parser.add_argument('--no_vam', action = 'store_true', help = 'remove Vector Archive Mapping')
    parser.add_argument('--no_asp', action = 'store_true', help = 'remove the attentive statistics augmentation')
    ## Components of the earlier model version (not in the paper)
    parser.add_argument('--use_position_codebook', action = 'store_true', help = 'frame-aligned codebook attention, fixes the input length to --T')
    parser.add_argument('--use_conv', action = 'store_true', help = 'conv block before ECAPA-TDNN')
    # # Loss parameter
    # parser.add_argument('--alpha', default = 0.1, type = float, help = 'Diversity Loss weight hyperparameter')
    # parser.add_argument('--tau', default = 0.1, type = float, help = 'Temperature for contrastive loss')
    # parser.add_argument('--num_negatives', default = 100, type = int, help = 'number of negative samples for contrasitive learning)
    parser.add_argument('--num_chan', default=512, type=int)
    parser.add_argument('--input_dim', default=768, type=int, choices=[512, 768], help='512 is for whisper, 768 is for wavlm/wav2vec2/hubert') ############# change this
    parser.add_argument('--emb_dim', default=192, type=int)
    parser.add_argument('--global_context_att', default=True, type=bool)
    parser.add_argument('--scale', default=8, type=int, choices=[2,4,8])

    # Print Hyperparameter
    parser.add_argument('--print_point', default=5, type=int) # print point per epoch
    
    # Save & Load Weight
    parser.add_argument('--output_dir', default='../codebook_ecapa/model')
    parser.add_argument('--save_ckpt_name', default='codebook-ecapa_seq_1_6code_margin30.pth') ######### change this
    parser.add_argument('--load_ckpt_name', default='codebook-ecapa_seq_1_6code_margin30.pth') ######### change this
    
    return parser.parse_args()


class Trainer(object):
    def __init__(self, args):
        torch.cuda.empty_cache()
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        ### initialize backbone
        self.backbone = WavLMModel.from_pretrained(self.args.backbone_name).to(self.device)
        self.layer_weighting = WeightedSumLayers(12).to(self.device)

        ### Initialize model
        self.model = codebook_ECAPA(
            # backbone = self.backbone,
            layer_weighting = self.layer_weighting,
            G = self.args.G,
            feat_dim = self.args.input_dim,
            channels = self.args.num_chan,
            emb_dim = self.args.emb_dim,
            global_context_att = self.args.global_context_att,
            T = self.args.T,
            use_conv = self.args.use_conv,
            archive_len = self.args.archive_len,
            use_transformer = not self.args.no_transformer,
            transformer_residual = not self.args.no_transformer_residual,
            use_vam = not self.args.no_vam,
            use_asp = not self.args.no_asp,
            num_heads = self.args.tf_heads,
            ffn_dim = self.args.tf_ffn_dim,
            dropout = self.args.tf_dropout,
            asp_channels = self.args.asp_channels,
            use_position_codebook = self.args.use_position_codebook
        ).to(self.device)
        
        # print model size
        backbone_size = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        model_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Backbone Size: {backbone_size / 1e6:.2f}M parameters")
        print(f"SV model Size: {model_size / 1e6:.2f}M parameters")
        
        # ### load model weights
        # if self.args.train_mode in ['finetune', 'extrafinetune']:
        #     self.load_ckpt()
        #     self.args.learning_rate = 5e-5

        ### load model weights for finetuning
        if self.args.train_mode in ['finetune', 'extrafinetune']:
            self.load_ckpt()
            
            # gradual unfreezing for backbone
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in list(self.backbone.parameters())[-4:]:
                param.requires_grad = True
        
        ### Initialize components
        self.trainlen = self.args.extra_train_segment_len if self.args.train_mode == 'extrafinetune' else self.args.train_segment_len
        
        self.train_dataset = ALLDataset(voxceleb1_path=self.args.wav1_path,
                                        voxceleb2_path=self.args.wav2_path,
                                        kor_path=self.args.kor_path,
                                        musan_path=self.args.musan_path,
                                        dns_path=self.args.dns_path,
                                        rir_path=self.args.rir_path,
                                        segment_length=self.trainlen,
                                        sampling_rate=self.args.sampling_rate,
                                        augment_prob=self.args.augment_prob,
                                        use_augmentation=self.args.use_aug,
                                        dataset_option=self.args.dataset_option,
                                        train_kor=self.args.train_kor,
                                        T = self.args.T
                                       )
        self.num_speakers = self.train_dataset.num_speakers

        # Loss
        if self.args.train_mode == 'extrafinetune':
            self.criterion = AAMsoftmax(self.num_speakers, self.args.aam_margin_large, self.args.aam_scale).to(self.device)
        else:
            self.criterion = AAMsoftmax(self.num_speakers, self.args.aam_margin, self.args.aam_scale).to(self.device)
        
        # Optimizer
        trainable_params = []
        # if self.args.train_mode == 'pretrain':
        #     trainable_params.extend([
        #         {'params': self.model.parameters()},
        #         {'params': self.criterion.parameters()}
        #     ])
        
        # else:  # finetune or extrafinetune
        #     trainable_params.extend([
        #         {'params': self.backbone.parameters()},
        #         {'params': self.model.parameters()},
        #         {'params': self.criterion.parameters()}
        #     ])
        
        if self.args.train_mode == 'pretrain':
            trainable_params.extend([
                {'params': self.model.parameters()},
                {'params': self.criterion.parameters()}
            ])
        
        else:  # finetune or extrafinetune
            trainable_params.extend([
                # {'params': self.backbone.parameters()},
                {'params': self.model.wavlm_codebook.codebook_attention.parameters()},
                {'params': self.model.ecapa_tdnn.parameters()},
                {'params': self.criterion.parameters()}
            ])
            
            if hasattr(self, 'layer_weighting'):
                trainable_params.append({'params': self.layer_weighting.parameters()})
        
        self.optimizer = opt.AdamW(trainable_params, lr=1.0 if self.args.train_mode=='pretrain' else self.args.learning_rate)
        
        # # optimizer parameter 확인(for debugging)
        # print("check optimizer parameters:")
        # for group in self.optimizer.param_groups:
        #     for param in group['params']:
        #         print("parameter size:", param.size())
        
        # Scheduler only pretrain mode
        if self.args.train_mode == 'pretrain':
            steps_per_epoch = len(self.train_dataset) // self.args.train_batch_size
            total_steps = steps_per_epoch * self.args.epochs
            warmup_steps = int(total_steps * self.args.warmup_ratio)
            self.scheduler = WarmupExpLR(self.optimizer, warmup_steps, total_steps, self.args.lr_max, self.args.lr_min)
        
        
    def train(self):
        train_dataloader = DataLoader(self.train_dataset, 
                                      batch_size=self.args.train_batch_size,
                                      shuffle=True,
                                      num_workers=self.args.cpus)
        
        total_steps = len(train_dataloader) * self.args.epochs
        print(f'Total Steps : {total_steps}')
        if self.args.train_mode == 'pretrain':
            warmup_steps = int(total_steps * self.args.warmup_ratio)
            print(f'Warmup Steps : {warmup_steps}')
            
        print(f'[Train Language] : {"Kor-Aihub" if self.args.train_kor else "Eng-VoxCeleb"}')
        print(f'[Architecture] : {self.args.backbone_name.split("/")[1].split("-")[0]} + {self.args.model_name}')
        print(f'[Mode] : {self.args.train_mode} with T = {self.args.T}sec and G = {self.args.G}')
        
        best_eer = float('inf')
        no_improve_epochs = 0
        
        
        # Set initial model states based on training mode
        if self.args.train_mode == 'pretrain':
            self.backbone.eval()
            if hasattr(self, 'layer_weighting'):
                self.layer_weighting.eval()
            self.model.train()
        else:  # finetune or extrafinetune
            # self.backbone.train()
            self.backbone.eval()
            if hasattr(self, 'layer_weighting'):
                self.layer_weighting.train()
            self.model.train()

    
          
        for epoch in range(self.args.epochs):
            train_loss = 0.0
            top1 = 0.0
            index = 0
            
            for step, (audio_T, speaker_id) in enumerate(train_dataloader):
                audio_T = audio_T.to(self.device)
                speaker_id = speaker_id.to(self.device)
                
                self.optimizer.zero_grad()
                
    
                # features = self.forward_backbone(audio_T)
                with torch.no_grad():
                    features = self.forward_backbone(audio_T)
                
                # forward pass
                embedding = self.model(features)
                
            
                aam_loss, prec = self.criterion(embedding, speaker_id)
                inter_topk_loss = self.inter_topk_penalty(embedding, 
                                                          speaker_id,
                                                          k = self.args.topk_k,
                                                          margin = self.args.topk_margin)
                
                loss = aam_loss + inter_topk_loss
                
                train_loss += loss.item()
                top1 += prec.item() * speaker_id.size(0)
                index += speaker_id.size(0)
                
                loss.backward()
                
                # gradient clipping
                max_grad_norm = 1.0
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                self.optimizer.step()
                
                if self.args.train_mode == 'pretrain':
                    self.scheduler.step()
                    
    
            avg_loss = train_loss / len(train_dataloader)
            accuracy = top1 / index
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f'[epoch] : {epoch + 1} / {self.args.epochs}   '
                  f'[Average Loss] : {avg_loss:.4f}   '
                  f'[Accuracy] : {accuracy:.4f}%   '
                  f'[LR] : {current_lr:.2e}')
                
                
#             # evaluation on print point
            if (epoch + 1) % self.args.print_point == 0:
                eer, min_dcf = self.evaluate(epoch)
                
                # if self.args.train_mode == 'pretrain':
                #     self.backbone.eval()
                #     if hasattr(self, 'layer_weighting'):
                #         self.layer_weighting.eval()
                #     self.model.train()
                # else: # finetune or extrafinetune
                #     self.backbone.train()
                #     if hasattr(self, 'layer_weighting'):
                #         self.layer_weighting.train()
                #     self.model.train()
                

#                 if eer < best_eer:
#                     best_eer = eer
#                     self.save_model(eer, min_dcf)
#                     no_improve_epochs = 0
#                     print(f"Best model saved EER: {eer:.4f}%, MinDCF: {min_dcf:.4f}")
#                 else:
#                     no_improve_epochs += 1
                    
#                 if no_improve_epochs >= 3:
#                     print("Early stopping triggered")
#                     break
                    
        
        eer, min_dcf = self.evaluate(self.args.epochs)
        
        # save model
        self.save_model(eer, min_dcf)
        print("finish!")
        
        # print(f"Training finshed.. Best EER: {best_eer:.4f}%")
        
        
    def forward_backbone(self, audio):
        # if isinstance(self.backbone, ModifiedWhisperEncoder):
        #     mel_spec = self.audio_to_mel(audio)
        #     outputs = self.backbone(mel_spec, output_hidden_states=True)
        #     all_hidden_states = torch.stack(outputs[1:], dim=1)
        # else:  # wavlm, hubert, wav2vec2
        #     outputs = self.backbone(audio, output_hidden_states=True)
        #     all_hidden_states = torch.stack(outputs.hidden_states[1:], dim=1)
        outputs = self.backbone(audio, output_hidden_states=True)
        all_hidden_states = torch.stack(outputs.hidden_states[1:], dim=1)
            
        features = self.layer_weighting(all_hidden_states)
        return features
            

    def inter_topk_penalty(self, embeddings, labels, k=5, margin=0.1):
        centroids = self.criterion.weight.detach()
        cos_sims = torch.matmul(embeddings, centroids.t())
        
        _, topk_indices = cos_sims.topk(k, dim=1)
        topk_sims = cos_sims.gather(1, topk_indices)
        
        target_sims = cos_sims.gather(1, labels.unsqueeze(1).repeat(1, k))
        mask = topk_indices != labels.unsqueeze(1)
        penalty = torch.relu(topk_sims + margin - target_sims)
        penalty = penalty * mask.float()
    
        return penalty.sum() / (embeddings.size(0) * k)
        
    
    def audio_to_mel(self, audio):
        n_fft = 400
        n_mels = 80
        sample_rate = 16000
        hop_length = 160  # Whisper specific

        mel_spec_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
            ).to(self.device)

        if audio.dim() == 1:
            
            audio = audio.unsqueeze(0)

        mel_spec = mel_spec_transform(audio)
        
        log_mel_spec = torch.clamp(mel_spec, min=1e-10).log()
        log_mel_spec = torch.max(log_mel_spec, log_mel_spec.reshape(log_mel_spec.size(0), -1).mean(1).reshape(-1, 1, 1) - 8.0)

        return log_mel_spec
    

    def evaluate(self, epoch):
        self.backbone.eval()
        self.model.eval()
        
        if hasattr(self, 'layer_weighting'):
            self.layer_weighting.eval()
        
        if self.args.train_kor:
            test_dataset = KoreanTestDataset(base_path=self.args.kor_path,
                                             sr=self.args.sampling_rate,
                                             num_pairs=10)
        else:
            test_dataset = VoxCelebTestDataset(wav_path=self.args.wav1_test_path,
                                               annotation_path=self.args.annot_path,
                                               sampling_rate=self.args.sampling_rate,
                                               T = self.args.eval_T or self.args.T)
            
        test_dataloader = DataLoader(test_dataset, 
                                     batch_size=1,
                                     shuffle=False,
                                     num_workers=self.args.cpus)

        scores = []
        labels = []

        with torch.no_grad():
            for audio1, audio2, label in test_dataloader:
                
                audio1 = audio1.to(self.device)
                audio2 = audio2.to(self.device)
                
                # WavLM의 feature extraction
                features1 = self.forward_backbone(audio1)
                features2 = self.forward_backbone(audio2)
                
                embedding1 = self.model(features1)
                embedding2 = self.model(features2)

                # embedding normalize
                embedding1 = F.normalize(embedding1, p = 2, dim = 1)
                embedding2 = F.normalize(embedding2, p = 2, dim = 1)
                
            
                cos_sim = F.cosine_similarity(embedding1, embedding2)

                scores.extend(cos_sim.cpu().numpy())
                labels.extend(label.numpy())

        scores = np.array(scores)
        labels = np.array(labels)

        _, eer, _, _ = tuneThresholdfromScore(scores, labels, [1, 0.1])
        fnrs, fprs, thresholds = ComputeErrorRates(scores, labels)
        min_dcf, _= ComputeMinDcf(fnrs, fprs, thresholds, p_target=0.05, c_miss=1, c_fa=1)


        print(f'[Evaluation at {epoch} Epochs]  '
              f'[EER] : {eer:.4f}%  '
              f'[Min DCF] : {min_dcf:.4f} ')
        
    
        return eer, min_dcf
            
        
    def load_ckpt(self):
        pretrained_path = os.path.join(self.args.output_dir, self.args.load_ckpt_name)
        checkpoint = torch.load(pretrained_path, map_location=self.device)
        
        # Load model states
        self.backbone.load_state_dict(checkpoint['backbone_state'])
        self.model.load_state_dict(checkpoint['model_state'])
        
        # Load layer_weighting if it exists
        if 'layer_weighting_state' in checkpoint and hasattr(self, 'layer_weighting'):
            self.layer_weighting.load_state_dict(checkpoint['layer_weighting_state'])
            
    def save_model(self, eer, min_dcf):
        save_dict = {
            'backbone_state': self.backbone.state_dict(),
            'model_state': self.model.state_dict(),
            'criterion_state': self.criterion.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'eer': eer,
            'minDCF': min_dcf,
            'hyperparameter': self.args.__dict__
        }
        
        if hasattr(self, 'layer_weighting'):
            save_dict['layer_weighting_state'] = self.layer_weighting.state_dict()
            
        if self.args.train_mode == 'pretrain' and hasattr(self, 'scheduler'):
            save_dict['scheduler_state'] = self.scheduler.state_dict()
        
        save_path = os.path.join(self.args.output_dir, self.args.save_ckpt_name)
        torch.save(save_dict, save_path)
        print(f"Model saved to {save_path}")

if __name__ == '__main__':
    Trainer(get_args()).train()

