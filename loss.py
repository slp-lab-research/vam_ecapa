import torch, math
import torch.nn as nn
import torch.nn.functional as F
from eval_tools import accuracy

class AAMsoftmax(nn.Module):
    def __init__(self, n_class, m, s):
        
        super(AAMsoftmax, self).__init__()
        self.m = m
        self.s = s
        self.weight = torch.nn.Parameter(torch.FloatTensor(n_class, 192), requires_grad=True)
        self.num_classes = n_class
        self.ce = nn.CrossEntropyLoss()
        nn.init.xavier_normal_(self.weight, gain=1)
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m) * self.m

    def forward(self, x, label=None):
        
        # for debugging
        # print(f"input x size : {x.size()}")
        # print(f"label size : {label.size()}")
        # print(f"number of classes : {self.num_classes}")
        
        if not hasattr(self, 'weight') or self.weight.size(0) != self.num_classes:
            self.weight = torch.nn.Parameter(torch.FloatTensor(self.num_classes, x.size(-1)).to(x.device))
            nn.init.xavier_normal_(self.weight, gain = 1)
                                             
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1))
        
        # print(f"cosine size : {cosine.size()}")
        
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)
        
        one_hot = torch.zeros(x.size(0), self.num_classes, device = x.device)
        #one_hot = torch.zeros(cosine.size()).to(x.device)
        # print(f"one-hot size: {one_hot.size()}")
        # print(f"label view size : {label.view(-1, 1).size()}")
        
        one_hot.scatter_(1, label.view(-1, 1), 1)
        
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.s
        
        loss = self.ce(output, label)
        prec1 = accuracy(output.detach(), label.detach(), topk=(1,))[0]

        return loss, prec1

    
# # contrastive_loss와 diversity loss를 적용
# class CodebookLoss(nn.Module):
#     def __init__(self, tau = 0.1, alpha = 0.1, num_negatives = 100):
#         super().__init__()
#         self.tau = tau # temperature parameter
#         self.alpha = alpha
#         self.num_negatives = num_negatives
        
#     def contrastive_loss(self, features, codebook):
#         '''
#         Args : 
#             features : WavLM features
#             codebook : selected codebook
#         '''
        
#         # positive pairs
#         pos_sim = F.cosine_similarity(features, codebook, dim = -1)
        
#         # negative pairs(Wav2vec 2.0과 유사하게)
#         neg_sim = []
#         for i in range(self.num_negatives):
#             # negative sampling을 위한 random shift
#             neg = codebook.roll(shifts = torch.randint(1, codebook.size(0), (1,)).item(), dims = 0)
#             neg_sim.append(F.cosine_similarity(features.unsqueeze(1),
#                                                neg.unsqueeze(0),
#                                                dim = -1))
        
#         neg_sim = torch.stack(neg_sim, dim = 1)
        
#         # Temperature scaled cross entropy loss
#         logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim = 1) / self.tau
#         labels = torch.zeros(logits.size(0), device = logits.device, dtype = torch.long)
        
#         return F.cross_entropy(logits, labels)
    
    
#     def diversity_loss(self, codebooks):
#         '''
#         Args :
#             codebook : 모든 codebook embedding
#         '''
        
#         # codebook간의 similarity 계산
#         similarity_matrix = torch.matmul(codebooks, codebooks.transpose(-1, -2))
        
#         # 자기 자신의 유사도를 제외하기 위해 대각 성분 제거
#         mask = -torch.eye(codebooks.size(-2), dtype = torch.bool, device = codebooks.device)
#         similarity_matrix = similarity_matrix[mask].view(codebooks.size(-2), -1)
        
#         # codebook 간의 diversity를 높히기 위한 loss 적용
#         return torch.mean(torch.abs(similarity_matrix))
    
#     def forward(self, features, codebook, codebooks):
#         contrastive = self.contrastive_loss(features, codebook)
#         diversity = self.diversity_loss(codebooks)
        
#         return contrastive + (self.alpha * diversity)
        
    
        