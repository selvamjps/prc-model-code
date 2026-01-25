import torch
import torch.nn.functional as F
import torch.optim as optim
import random
from typing import List, Dict, Any, Set
from ml.architecture import RipplePredictor
from ml.sampling import NegativeSampler

class RippleTrainer:
    def __init__(self, model: RipplePredictor, sampler: NegativeSampler, device: torch.device = None, margin: float = 0.4):
        self.model = model
        self.sampler = sampler
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.margin = margin
        self.model.to(self.device)

    def train(self, train_queries: List[Dict[str, Any]], node_embeddings: torch.Tensor, epochs: int = 100, batch_size: int = 32):
        optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=0.01)
        steps_per_epoch = len(train_queries)
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, steps_per_epoch=steps_per_epoch, epochs=epochs, pct_start=0.3)

        Z = node_embeddings.to(self.device)
        Z = Z / Z.norm(dim=1, keepdim=True).clamp(min=1e-8)
        Z = Z.detach()

        self.model.train()
        for epoch in range(epochs):
            random.shuffle(train_queries)
            total_loss = 0.0
            steps = 0

            for b_start in range(0, len(train_queries), batch_size):
                batch = train_queries[b_start:b_start + batch_size]
                for ex in batch:
                    pos_ids = [pid for pid in ex.get("pos_ids", []) if pid in self.sampler.node_index]
                    if not pos_ids: continue
                    
                    sampled_negs = self.sampler.sample(ex, set(pos_ids), Z, k=20)
                    if not sampled_negs: continue

                    if "query_embedding" not in ex: continue
                    
                    q_vec = ex["query_embedding"].to(self.device).unsqueeze(0)
                    pos_idx = torch.tensor([self.sampler.node_index[nid] for nid in pos_ids], device=self.device)
                    neg_idx = torch.tensor([self.sampler.node_index[nid] for nid in sampled_negs], device=self.device)
                    
                    Z_pos = Z[pos_idx]
                    Z_neg = Z[neg_idx]
                    
                    s_pos = self.model(q_vec.expand(Z_pos.size(0), -1), Z_pos)
                    s_neg = self.model(q_vec.expand(Z_neg.size(0), -1), Z_neg)
                    
                    s_pos_exp = s_pos.unsqueeze(1)
                    s_neg_exp = s_neg.unsqueeze(0)
                    diff = s_pos_exp - s_neg_exp
                    loss = F.relu(self.margin - diff).mean()
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    steps += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}: avg loss = {total_loss / max(steps, 1):.4f}")
