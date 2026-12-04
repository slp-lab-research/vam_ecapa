import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchaudio.transforms import Resample
import torchaudio
import sys
from torch.nn.utils.rnn import pad_sequence
import soundfile as sf
import numpy as np
import random
from itertools import combinations
import scipy.signal as signal
from tqdm import tqdm
import itertools
import torch.nn.functional as F


class VoxCelebTestDataset(Dataset):
    def __init__(self, wav_path, annotation_path, sampling_rate=16000, T = 1):
        self.wav_path = wav_path
        self.sampling_rate = sampling_rate
        self.T = T
        self.pairs = self.load_pairs(annotation_path)
        
    def load_pairs(self, annotation_path):
        pairs = []
        with open(annotation_path, 'r') as f:
            for line in f:
                label, wav1, wav2 = line.strip().split()
                pairs.append((int(label), wav1, wav2))
        return pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def load_audio(self, wav_path):
        full_path = os.path.join(self.wav_path, wav_path)
        audio, sr = torchaudio.load(full_path)

        if sr != self.sampling_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sampling_rate)
        
        audio = audio.squeeze(0)  # (C, S) -> (S,)
        
        audio_T = self.extract_segment(audio, self.T)
        
        return self.SigNorm(audio_T)


    
    def extract_segment(self, audio, seconds):
        desired_length = int(seconds * self.sampling_rate)
        
        if len(audio.shape) == 2:
            current_length = audio.shape[1]
        else:
            current_length = audio.shape[0]
            
        if current_length > desired_length:
            start = random.randint(0, current_length - desired_length)
            
            if len(audio.shape) == 2:
                audio_segment = audio[:, start:start + desired_length]
            else:
                audio_segment = audio[start:start + desired_length]
                
        else:
            audio_segment = F.pad(audio, (0, desired_length - current_length))
            
        return audio_segment
    
    @staticmethod
    def SigNorm(signal):
        return signal / (torch.max(torch.abs(signal)) + 1e-4)
    
    
    def __getitem__(self, idx):
        label, wav1, wav2 = self.pairs[idx]
        
        audio1 = self.load_audio(wav1)
        audio2 = self.load_audio(wav2)
        
        return audio1, audio2, label
    
    
    
class VoxCelebTestDataset_EH(Dataset):
    def __init__(self, wav_path1, wav_path2, 
                 annotation_path, sampling_rate = 16000, T = 1):
        self.wav_path1 = wav_path1
        self.wav_path2 = wav_path2
        self.sampling_rate = sampling_rate
        self.T = T
        self.pairs = self.load_pairs(annotation_path)
        
        
    def load_pairs(self, annotation_path):
        pairs = []
        with open(annotation_path, 'r') as f:
            for line in f:
                label, wav1, wav2 = line.strip().split()
                folder1 = 1 if self._check_file_exists(wav1, self.wav_path1, self.wav_path2) else 2
                folder2 = 1 if self._check_file_exists(wav2, self.wav_path2, self.wav_path1) else 2
                pairs.append((int(label), wav1, wav2, folder1, folder2))
        return pairs
    
    # def _check_file_exists(self, wav_file, path):
    #     return os.path.exists(os.path.join(path, wav_file))
    
    def _check_file_exists(self, wav_file, path1, path2 = None):
        if os.path.exists(os.path.join(path1, wav_file)):
            return True
        
        if path2 and os.path.exists(os.path.join(path2, wav_file)):
            return True
        
        return False
    
    
    def __len__(self):
        return len(self.pairs)
    
    
    def load_audio(self, wav_path, folder):
        try:
            base_path = self.wav_path1 if folder == 1 else self.wav_path2
            full_path = os.path.join(base_path, wav_path)
            
            if not os.path.exists(full_path):
                alt_path = self.wav_path2 if folder == 1 else self.wav_path1
                full_path = os.path.join(alt_path, wav_path)
                
                if not os.path.exists(full_path):
                    raise FileNotFoundError(f"File not found in either path : {wav_path}")
                    
            audio, sr = torchaudio.load(full_path)
            if sr != self.sampling_rate:
                audio = torchaudio.functional.resample(audio, sr, self.sampling_rate)
                
            audio = audio.squeeze(0) # (C, S) -> (S, )
            
            audio_T = self.extract_segment(audio, self.T)
            
            return self.SigNorm(audio_T)
        
        except Exception as e:
            print(f"error loading audio file : {wav_path}")
            print(f"Attempted paths : {os.path.join(self.wav_path1, wav_path)}, {os.path.join(self.wav_path2, wav_path)}")
            
            raise
            

    def extract_segment(self, audio, seconds):
        desired_length = int(seconds * self.sampling_rate)
        
        if len(audio.shape) == 2:
            current_length = audio.shape[1]
        else:
            current_length = audio.shape[0]
        
        if current_length > desired_length:
            start = random.randint(0, current_length - desired_length)
            
            if len(audio.shape) == 2:
                audio_segment = audio[:, start:start + desired_length]
            else:
                audio_segment = audio[start:start + desired_length]
        
        else:
            audio_segment = F.pad(audio, (0, desired_length - current_length))
            
        return audio_segment
    
    @staticmethod
    def SigNorm(signal):
        return signal / (torch.max(torch.abs(signal)) + 1e-4)
    
    
#     def __getitem__(self, idx):
#         label, wav1, wav2, folder1, folder2 = self.pairs[idx]
        
#         audio1 = self.load_audio(wav1, folder1)
#         audio2 = self.load_audio(wav2, folder2)
        
#         return audio1, audio2, label

    def __getitem__(self, idx):
        try:
            label, wav1, wav2, folder1, folder2 = self.pairs[idx]
            
            audio1 = self.load_audio(wav1, folder1)
            audio2 = self.load_audio(wav2, folder2)
            
            return audio1, audio2, label
        
        except Exception as e:
            print(f"error in __getitem__ for index {idx} : {str(e)}")
            raise


class KoreanTestDataset(Dataset):
    def __init__(self, base_path, sr=16000, num_pairs=10, min_sec=None, cat_list=['call', 'common', 'continuous', 'random']):
        self.base_path = base_path
        self.sampling_rate = sr
        self.num_pairs_per_speaker = num_pairs
        self.cat_list = cat_list
        self.min_len = min_sec * sr if min_sec else None
        
        self.speaker_files = {}
        for folder in self.cat_list:
            folder_path = os.path.join(base_path, folder)
            for date in os.listdir(folder_path):
                date_path = os.path.join(folder_path, date)
                for speaker in os.listdir(date_path):
                    speaker_path = os.path.join(date_path, speaker)
                    wav_files = [os.path.join(speaker_path, f) for f in os.listdir(speaker_path) if f.endswith('.wav')]
                    
                    if wav_files:
                        if speaker not in self.speaker_files:
                            self.speaker_files[speaker] = []
                        self.speaker_files[speaker].extend(wav_files)
        
        self.speaker_files = {k: v for k, v in self.speaker_files.items() if len(v) >= 2}
        
        # Generate trial pairs
        self.trials = self._generate_trials()

    def _generate_trials(self):
        trials = []
        speakers = list(self.speaker_files.keys())
        
        # Genuine pairs (same speaker)
        for speaker in speakers:
            files = self.speaker_files[speaker]
            pairs = list(itertools.combinations(files, 2))
            selected_pairs = pairs[:self.num_pairs_per_speaker] if len(pairs) > self.num_pairs_per_speaker else pairs
            for pair in selected_pairs:
                trials.append((pair[0], pair[1], 1))  # 1 for same speaker
        
        # Impostor pairs (different speakers)
        num_impostor_pairs = len(trials)
        while len(trials) < 2 * num_impostor_pairs:  # Generate same number of impostor pairs
            speaker1, speaker2 = np.random.choice(speakers, size=2, replace=False)
            file1 = np.random.choice(self.speaker_files[speaker1])
            file2 = np.random.choice(self.speaker_files[speaker2])
            trials.append((file1, file2, 0))  # 0 for different speakers
        
        return trials
    
    def WavExtend(self, wav):
        curr_len = wav.size(-1)
        if curr_len < self.min_len:
            repeats = self.min_len // curr_len + 1
            extended_wav = wav.repeat(1, repeats)
            return extended_wav[..., :self.min_len]
        return wav

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, idx):
        audio_path1, audio_path2, label = self.trials[idx]
        
        waveform1, sr1 = torchaudio.load(audio_path1)
        waveform2, sr2 = torchaudio.load(audio_path2)
        
        # Resample if necessary
        if sr1 != self.sampling_rate:
            waveform1 = torchaudio.transforms.Resample(sr1, self.sampling_rate)(waveform1)
        if sr2 != self.sampling_rate:
            waveform2 = torchaudio.transforms.Resample(sr2, self.sampling_rate)(waveform2)
        
        # Convert to mono if necessary
        if waveform1.shape[0] > 1:
            waveform1 = torch.mean(waveform1, dim=0, keepdim=True)
        if waveform2.shape[0] > 1:
            waveform2 = torch.mean(waveform2, dim=0, keepdim=True)
        
        if self.min_len:
            waveform1 = self.WavExtend(waveform1)
            wavefrom2 = self.WavExtend(waveform2)
        
        return waveform1.squeeze(), waveform2.squeeze(), label
    

class ALLDataset(Dataset):
    def __init__(self, voxceleb1_path, voxceleb2_path, kor_path, musan_path, dns_path, rir_path, 
                 segment_length=2, sampling_rate=16000, augment_prob=0.6, use_augmentation=True, 
                 dataset_option='both', train_kor=False, T = 1):
        self.voxceleb1_path = voxceleb1_path
        self.voxceleb2_path = voxceleb2_path
        self.kor_path = kor_path
        self.musan_path = musan_path
        self.dns_path = dns_path
        self.rir_path = rir_path
        self.segment_length = segment_length
        self.sampling_rate = sampling_rate
        self.augment_prob = augment_prob
        self.use_augmentation = use_augmentation
        self.dataset_option = dataset_option
        self.train_kor = train_kor
        self.T = T # T seconds for shorter sequence
        
        self.utterances, self.num_speakers = self.load_utterances()

        if self.use_augmentation:
            self.load_augmentation_files()

    def load_utterances(self):
        utterances = []
        speaker_ids = {}
        current_id = 0

        # Load VoxCeleb data if specified
        if not self.train_kor and self.dataset_option in ['vox1', 'both']:
            for root, dirs, files in os.walk(self.voxceleb1_path):
                for file in files:
                    if file.endswith('.wav'):
                        rel_path = os.path.relpath(os.path.join(root, file), self.voxceleb1_path)
                        speaker_id = rel_path.split(os.sep)[0]
                        if speaker_id not in speaker_ids:
                            speaker_ids[speaker_id] = current_id
                            current_id += 1
                        utterances.append(('voxceleb1', os.path.join(self.voxceleb1_path, rel_path), speaker_ids[speaker_id]))

        if not self.train_kor and self.dataset_option in ['vox2', 'both']:
            for root, dirs, files in os.walk(self.voxceleb2_path):
                for file in files:
                    if file.endswith('.wav'):
                        rel_path = os.path.relpath(os.path.join(root, file), self.voxceleb2_path)
                        speaker_id = rel_path.split(os.sep)[0]
                        if speaker_id not in speaker_ids:
                            speaker_ids[speaker_id] = current_id
                            current_id += 1
                        utterances.append(('voxceleb2', os.path.join(self.voxceleb2_path, rel_path), speaker_ids[speaker_id]))

        if self.train_kor:
            for folder in ['call', 'common', 'continuous', 'random']:
                folder_path = os.path.join(self.kor_path, folder)
                for date in os.listdir(folder_path):
                    date_path = os.path.join(folder_path, date)
                    for speaker in os.listdir(date_path):
                        speaker_path = os.path.join(date_path, speaker)
                        wav_files = [os.path.join(speaker_path, f) for f in os.listdir(speaker_path) if f.endswith('.wav')]
                        
                        if len(wav_files) >= 2:  # Only include speakers with at least 2 utterances
                            if speaker not in speaker_ids:
                                speaker_ids[speaker] = current_id
                                current_id += 1
                            for file in wav_files:
                                utterances.append(('korean', file, speaker_ids[speaker]))

        return utterances, len(speaker_ids)

    def load_augmentation_files(self):
        self.noisetypes = ['noise', 'speech', 'music', 'dns']
        self.noisesnr = {'noise': [0, 15], 'speech': [13, 20], 'music': [5, 15], 'dns':[-5,20]}
        self.numnoise = {'noise': [1, 1], 'speech': [3, 8], 'music': [1, 1], 'dns': [1, 1]}
        self.noiselist = {}

        for root, dirs, files in os.walk(self.musan_path):
            for file in files:
                if file.endswith('.wav'):
                    category = os.path.basename(os.path.dirname(root))
                    if category not in self.noiselist:
                        self.noiselist[category] = []
                    self.noiselist[category].append(os.path.join(root, file))

        self.noiselist['dns'] = [os.path.join(root, file) 
                                 for root, dirs, files in os.walk(self.dns_path) 
                                 for file in files if file.endswith('.wav')]

        self.rir_files = [os.path.join(root, file) 
                          for root, dirs, files in os.walk(self.rir_path) 
                          for file in files if file.endswith('.wav')]

    def add_rev(self, audio):
        rir_file = random.choice(self.rir_files)
        rir, sr = torchaudio.load(rir_file)
        if sr != self.sampling_rate:
            rir = torchaudio.functional.resample(rir, sr, self.sampling_rate)
        rir = rir.squeeze().numpy()
        rir = rir / np.sqrt(np.sum(rir**2))
    
        audio_np = audio.numpy()
    
        if len(rir.shape) > 1:
            rir = rir[0]  # Take the first channel if stereo
    
        audio_rev = signal.convolve(audio_np.squeeze(), rir, mode='full')[:audio_np.shape[1]]
        return torch.from_numpy(audio_rev).unsqueeze(0)

    def add_noise(self, audio, noisecat):
        clean_db = 10 * torch.log10(torch.mean(audio ** 2) + 1e-4)
        numnoise = self.numnoise[noisecat]
        noiselist = random.sample(self.noiselist[noisecat], random.randint(numnoise[0], numnoise[1]))
        noises = []
    
        audio_length = audio.shape[1]
    
        for noise_file in noiselist:
            noiseaudio, sr = torchaudio.load(noise_file)
            if sr != self.sampling_rate:
                noiseaudio = torchaudio.functional.resample(noiseaudio, sr, self.sampling_rate)
                
            noiseaudio = self.SigNorm(noiseaudio)
        
            if noiseaudio.shape[1] < audio_length:
                noiseaudio = self.WrapPad(noiseaudio, audio_length)
            else:
                start_frame = random.randint(0, noiseaudio.shape[1] - audio_length)
                noiseaudio = noiseaudio[:, start_frame:start_frame + audio_length]
        
            noise_db = 10 * torch.log10(torch.mean(noiseaudio ** 2) + 1e-4)
            noisesnr = random.uniform(self.noisesnr[noisecat][0], self.noisesnr[noisecat][1])
            noises.append(torch.sqrt(10 ** ((clean_db - noise_db - noisesnr) / 10)) * noiseaudio)
    
        noise = torch.sum(torch.cat(noises, dim=0), dim=0, keepdim=True)
        
        return noise + audio

    @staticmethod
    def WrapPad(tensor, target_len):
        if tensor.shape[1] >= target_len:
            return tensor[:, :target_len]
        repeats = (target_len + tensor.shape[1] - 1) // tensor.shape[1]
        padded = tensor.repeat(1, repeats)
        return padded[:, :target_len]
    
    def extract_segment(self, audio, seconds):
        desired_length = int(seconds * self.sampling_rate)
        
        if len(audio.shape) == 2:
            current_length = audio.shape[1]
        else:
            current_length = audio.shape[0]
            
        if current_length > desired_length:
            start = random.randint(0, current_length - desired_length)
            
            if len(audio.shape) == 2:
                audio_segment = audio[:, start:start + desired_length]
            else:
                audio_segment = audio[start:start + desired_length]
                
        else:
            audio_segment = F.pad(audio, (0, desired_length - current_length))
            
        return audio_segment
            
    @staticmethod
    def SigNorm(signal):
        return signal / (torch.max(torch.abs(signal)) + 1e-4)

    def SigAug(self, audio):
        augtype = random.randint(0, 5)
        if augtype == 0:
            return self.add_rev(audio)
        elif augtype == 1:
            return self.add_noise(audio, 'speech')
        elif augtype == 2:
            return self.add_noise(audio, 'music')
        elif augtype == 3:
            return self.add_noise(audio, 'noise')
        elif augtype == 4:
            audio = self.add_noise(audio, 'speech')
            return self.add_noise(audio, 'music')
        elif augtype == 5:
            return self.add_noise(audio, 'dns')

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, idx):
        dataset, utterance_path, speaker_id = self.utterances[idx]
        
        audio, sr = torchaudio.load(utterance_path)
        
        if sr != self.sampling_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sampling_rate)
            

        audio_T = self.extract_segment(audio, self.T)
        
        audio_T = self.SigNorm(audio_T)
        

        if self.use_augmentation and random.random() < self.augment_prob:
            audio_T = self.SigAug(audio_T)
        
        return torch.FloatTensor(audio_T.squeeze(0)), speaker_id
    
if __name__ == '__main__':
    vox2_wav_path = '../../../vol-1/voxceleb2/dev/dev/aac'
    annotation_path = '../../../vol-1/voxceleb1/pair/veri_test_cleaned.txt' # annotation file: rows => laebl, wav_url_1, wav_url_2
    wav_path = '../../../vol-1/voxceleb1/dev/wav' # id folder
    kor_path = "../../../vol-1/aihub/kor_recog/data/val/wav"
    musan_path = '../../../vol-1/musan/musan'
    rir_path = '../../../vol-1/rir/RIRS_NOISES/simulated_rirs'
    dns_path = '../../../vol-1/dns/datasets/noise'
    ds = ALLDataset(voxceleb1_path=wav_path, voxceleb2_path=vox2_wav_path, kor_path=kor_path, musan_path=musan_path, dns_path=dns_path, rir_path=rir_path,
                         segment_length=4, sampling_rate=16000, augment_prob=1.0, use_augmentation=True, dataset_option='vox1', train_kor=True, T = 1)
    dl = DataLoader(ds, batch_size=3, shuffle=False)
    
    for i, (audio, label) in enumerate(dl):
        print(audio.shape)
        exit()
