import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pysat.formula import CNF
from pysat.solvers import Solver
from typing import List, Tuple



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device {DEVICE}.")



def is_unsat_formula(clauses:List[List[int]]) -> bool:
    """
    This function checks wether a formula is satisfiable or not.

    Args:
        clauses (List[List[int]]): list of clauses

    Returns:
        _ (bool): True if formula is unsatisfiable, else False
    """
    cnf = CNF(from_clauses=clauses)
    
    with Solver(name="glucose3", bootstrap_with=cnf) as solver:
        return not solver.solve()



def count_solutions(clauses:List[List[int]], n:int) -> int:
    """
    This function counts the exact number of satisfying assignments using the 
    glucose3 solver.

    Args:
        clauses (List[List[int]]): formula in PySAT integer format
        n (int): number of variables

    Returns:
        total (int): number of satisfying assignments
    """
    cnf = CNF(from_clauses=clauses)

    with Solver(name="glucose3", bootstrap_with=cnf) as solver:
        total = sum(1 for _ in solver.enum_models())
    
    return total



def evaluate_formula_fraction_satisfied(clauses:List[List[int]], n:int, mc_samples:int) -> float:
    """
    This function calculates a Monte Carlo estimate of fraction of assignments that 
    satisfy the CNF.

    Args:
        clauses (List[List[int]]): list of clauses
        n (int): number of variables
        mc_samples (int): iterations of Monte Carlo

    Returns:
        _ (float): float in [0, 1] where 1.0 <-> tautology and 0.0 <-> unsatisfiable
    """
    if len(clauses) == 0:
        return 1.0
    
    sat_count = 0
    
    for _ in range(mc_samples):
        
        assign = torch.randint(0, 2, (n,), device=DEVICE, dtype=torch.uint8)
        ok = True
        
        for cl in clauses:
            clause_ok = False
        
            for lit in cl:
        
                v = abs(lit) - 1
                sign = 1 if lit > 0 else 0
                val = int(assign[v].item())
        
                if (sign == 1 and val == 1) or (sign == 0 and val == 0):
                    clause_ok = True
                    break
        
            if not clause_ok:
                ok = False
                break
        
        if ok:
            sat_count += 1
    
    return float(sat_count) / float(mc_samples)



class PolicyNet(nn.Module):


    def __init__(self, n:int, m:int, k:int, hidden:int):
        """
        This function instantiates an object of the class PolicyNet. PolicyNet is a 
        neural network policy that generates variables and signs for CNF clauses 
        step by step.

        Args:
            n (int): number of variables
            m (int): number of clauses
            k (int): number of literals
            hidden (int): number of hidden units
        """
        super().__init__()
        
        self.n = n
        self.m = m
        self.k = k
        self.hidden = hidden

        self.var_emb_dim = max(32, hidden // 4)
        self.slot_dim = max(32, hidden // 8)

        self.clause_net = nn.Sequential(
            nn.Linear(m, self.hidden),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU()
        )

        self.slot_net = nn.Sequential(
            nn.Linear(k, self.slot_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.slot_dim, self.slot_dim),
            nn.ReLU()
        )

        self.var_embed = nn.Embedding(self.n, self.var_emb_dim)

        per_var_input_dim = self.var_emb_dim + 2 + self.slot_dim
        
        self.per_var_net = nn.Sequential(
            nn.Linear(per_var_input_dim, self.hidden),
            nn.ReLU(),
            nn.LayerNorm(self.hidden),
            nn.Dropout(p=0.1),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.LayerNorm(self.hidden)
        )

        self.var_head = nn.Linear(self.hidden, 1)

        self.sign_head = nn.Sequential(
            nn.Linear(self.hidden + self.slot_dim, self.hidden // 2),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.hidden // 2, 1)
        )



    def forward(self, clause_idx_onehot:torch.Tensor, slot_onehot:torch.Tensor, occ_norm:torch.Tensor, avail_mask:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        This function performs the forward pass through the PolicyNet neural network.

        Args:
            clause_idx_onehot (torch.Tensor): one-hot vector indicating which clause is being filled
            slot_onehot (torch.Tensor): one-hot vector indicating the position in the clause
            occ_norm (torch.Tensor): normalized occurence counts of variables
            avail_mask (torch.Tensor): availability mask for variables (0 <-> already used, 1 <-> still available)

        Returns:
            var_logits (torch.Tensor): logits over variables
            sign_logit (torch.Tensor): scalar logit for literal sign
        """
        clause_ctx = self.clause_net(clause_idx_onehot)
        slot_feat = self.slot_net(slot_onehot)

        var_indices = torch.arange(self.n, device=DEVICE).unsqueeze(0)
        var_emb = self.var_embed(var_indices)

        occ = occ_norm.unsqueeze(-1)
        avail = avail_mask.unsqueeze(-1)

        slot_broadcast = slot_feat.unsqueeze(1).expand(-1, self.n, -1)

        per_var_input = torch.cat([var_emb, occ, avail, slot_broadcast], dim=-1)

        B = per_var_input.shape[0]
        per_var_flat = per_var_input.view(B * self.n, -1)

        per_var_hidden = self.per_var_net(per_var_flat)

        per_var_hidden = per_var_hidden.view(B, self.n, -1)

        clause_broadcast = clause_ctx.unsqueeze(1).expand(-1, self.n, -1)

        combined = per_var_hidden + clause_broadcast
        combined = F.relu(combined)

        var_logits = self.var_head(combined).squeeze(-1)

        sign_input = torch.cat([clause_ctx, slot_feat], dim=-1)
        sign_logit = self.sign_head(sign_input).squeeze(-1)

        return var_logits, sign_logit



def sample_formula_from_policy(policy:PolicyNet, n:int, m:int, k:int, s:int, deterministic:bool=False) -> Tuple[List[List[int]], torch.Tensor, float, torch.Tensor]:
    """
    This function generates a CNF formula using the PolicyNet by sampling variables 
    and signs step by step. 
    
    Args: 
        policy (PolicyNet): policy network 
        n (int): number of variables 
        m (int): number of clauses 
        k (int): number of literals 
        s (int): maximum allowed occurrences per variable 
        deterministic (bool): if True, choose most likely variable and sign, if False sample randomly 
    
    Returns: 
        clauses (List[List[int]]): generated CNF 
        formula logp_sum (Torch.tensor): total log-probability of all sampling decisions 
        occ_penalty_val (float): penalty value for exceeding the occurence limit
        entropy_sum (float): sum of entropy
    """
    policy.train()

    clauses = []
    logp_sum = torch.tensor(0.0, device=DEVICE)
    entropy_sum = torch.tensor(0.0, device=DEVICE)
    occ_counts = torch.zeros(n, dtype=torch.int32, device=DEVICE)

    for c_idx in range(m):
        
        clause_vars = []
        clause_lits = []
        clause_onehot = torch.zeros((1, m), device=DEVICE)
        clause_onehot[0, c_idx] = 1.0

        for slot in range(k):
            
            slot_onehot = torch.zeros((1, k), device=DEVICE)
            slot_onehot[0, slot] = 1.0

            avail = torch.ones((1, n), device=DEVICE)
            
            for v in clause_vars:
                avail[0, v] = 0.0

            over_limit = (occ_counts >= s).to(torch.float32).unsqueeze(0) 
            avail = avail * (1.0 - over_limit)

            occ_norm = occ_counts.to(torch.float32).unsqueeze(0) / float(s)  

            var_logits, sign_logit = policy(clause_onehot, slot_onehot, occ_norm, avail)
            var_logits = var_logits.masked_fill(avail == 0.0, float("-1e9"))

            var_logits_1d = var_logits.squeeze(0) 
            
            probs = F.softmax(var_logits_1d, dim=-1)

            if deterministic:

                var_idx_tensor = torch.argmax(var_logits_1d, dim=-1)  
                logp_var = torch.log(probs[var_idx_tensor] + 1e-12)
                entropy_sum = entropy_sum + (- (probs * torch.log(probs + 1e-12)).sum())
            
            else:

                mcat = torch.distributions.Categorical(probs)
                var_idx_tensor = mcat.sample()  
                logp_var = mcat.log_prob(var_idx_tensor)  
                entropy_sum = entropy_sum + mcat.entropy()

            sign_p = torch.sigmoid(sign_logit.squeeze(0))  
            
            if deterministic:
                
                sign_bit = (sign_p >= 0.5).to(torch.float32) 
                logp_sign = torch.log(sign_p + 1e-12) * sign_bit + torch.log(1 - sign_p + 1e-12) * (1 - sign_bit)
                bern = torch.distributions.Bernoulli(sign_p)
                entropy_sum = entropy_sum + bern.entropy()
                sign_val = 1 if sign_bit.item() == 1.0 else -1
            
            else:
                
                bern = torch.distributions.Bernoulli(sign_p)
                s_sample = bern.sample() 
                logp_sign = bern.log_prob(s_sample) 
                entropy_sum = entropy_sum + bern.entropy()
                sign_val = 1 if float(s_sample.item()) == 1.0 else -1

            var_idx = int(var_idx_tensor.item())

            clause_vars.append(var_idx)
            occ_counts[var_idx] += 1
            lit = sign_val * (var_idx + 1)
            clause_lits.append(int(lit))

            logp_sum = logp_sum + logp_var + logp_sign

        clauses.append(clause_lits)

    exceed = torch.clamp(occ_counts.to(torch.float32) - float(s), min=0.0)
    occ_penalty_val = float(exceed.sum().item())

    return clauses, logp_sum, occ_penalty_val, entropy_sum



def train_reinforce(n:int,
                    m:int,
                    k:int,
                    s:int,
                    hidden:int,
                    lr:float,
                    epochs:int,
                    batch_size:int,
                    mc_samples_reward:int,
                    occ_penalty_coeff:float,
                    entropy_coeff:float):
    """
    This function trains the PolicyNet using Reinforcement Learning. The training goal 
    is to find unsatisfiable (or at least hard to satisfy) (k, s)-SAT formulas. 
    
    Args: 
        n (int): number of variables 
        m (int): number of clauses 
        k (int): number of literals 
        s (int): maximum allowed occurrences per variable
        hidden (int): hidden dimensions of PolicyNet 
        lr (float): learning rate for the optimizer 
        epochs (int): number of training epochs 
        batch_size (int): number of formulas sampled per training epoch 
        mc_samples_reward (int): number of Monte Carlo samples to estimate the fraction of satisfied assignments 
        occ_penalty_coeff (float): weight coefficient for penalty 
        entropy_coeff (float): entropy coefficient
    
    Returns: 
        policy (PolicyNet): trained policy network 
        clauses (ListList[int]): first valid unsatisfiable formula found, or None if no formula was found 
    """
    policy = PolicyNet(n=n, m=m, k=k, hidden=hidden).to(DEVICE)
    opt = optim.Adam(policy.parameters(), lr=lr, weight_decay=1e-5)

    baseline = None
    beta = 0.99

    best_reward = -1.0
    start_time = time.time()

    for ep in range(1, epochs + 1):
        
        batch_logp = []
        batch_rewards = []
        batch_penalties = []
        batch_clauses = []
        batch_entropy = []

        for _ in range(batch_size):

            clauses, logp, occ_penalty_val, entropy = sample_formula_from_policy(policy, n, m, k, s, deterministic=False)

            unsat = is_unsat_formula(clauses)
            
            if unsat:

                logical_repr = formula_to_logical_str(clauses)
                
                if is_valid_ks_formula(logical_repr, k, s):
                    
                    print(f"\nFound unsatisfiable formula at epoch {ep}.")
                    print(f"Parameters: k = {k}, s = {s}, n = {n}, m = {m}")
                    print(f"Formula = {logical_repr}")
                    
                    with open("rl-unsat-formulas.txt", "a", encoding="utf-8") as rlfile:
                        rlfile.write(f"Parameters: k = {k}, s = {s}, n = {n}, m = {m}\n")
                        rlfile.write(f"Formula = {logical_repr}\n")
                    
                    return policy, clauses
                
                else:
                    print(f"\nFOUND INVALID UNSAT at epoch {ep}. Formula: {logical_repr}")

            frac = evaluate_formula_fraction_satisfied(clauses, n, mc_samples=mc_samples_reward)
            exact_count = None
            
            if frac < 0.03:
                exact_count = count_solutions(clauses, n)

            if exact_count is not None:
                reward_raw = 1.0 - (exact_count / (2**n))
            
            else:
                reward_raw = 1.0 - frac

            reward = reward_raw - occ_penalty_coeff * (occ_penalty_val / (m * k))

            batch_logp.append(logp)    
            batch_entropy.append(entropy)   
            batch_rewards.append(reward)
            batch_penalties.append(occ_penalty_val)
            batch_clauses.append(clauses)

            if reward_raw > best_reward:
                best_reward = float(reward_raw)

        logp_tensor = torch.stack(batch_logp)            
        entropy_tensor = torch.stack(batch_entropy) 
        rewards_tensor = torch.tensor(batch_rewards, dtype=torch.float32, device=DEVICE)

        if baseline is None:
            baseline = rewards_tensor.mean().item()
        
        else:
            baseline = beta * baseline + (1 - beta) * rewards_tensor.mean().item()

        adv = rewards_tensor - baseline
        adv_mean = adv.mean()
        adv_std = adv.std(unbiased=False) + 1e-8
        adv = (adv - adv_mean) / adv_std

        policy_loss = - (adv.detach() * logp_tensor).mean()

        entropy_loss = - entropy_tensor.mean() * entropy_coeff

        loss = policy_loss + entropy_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()

        if ep % 5 == 0 or ep == 1:
            
            elapsed = time.time() - start_time
            avg_reward = rewards_tensor.mean().item()
            avg_pen = sum(batch_penalties) / len(batch_penalties)
            print(f"ep {ep:4d} | loss {loss.item(): .4f} | avg_reward {avg_reward: .4f} | baseline {baseline: .4f} | best_reward_so_far {best_reward: .4f} | occ_pen_avg {avg_pen:.3f} | time {elapsed:.1f}s")

    return policy, None



def literal_to_str(lit:int) -> str:
    """
    This function converts a signed literal to a string.

    Args:
        lit (int): literal
    
    Returns:
        _ (str): possibly negated literal
    """
    if lit == 0:
        return "0"
    
    var = abs(lit)
    
    if lit > 0:
        return f"x{var}"
    
    return f"¬x{var}"



def formula_to_logical_str(clauses:List[List[int]]) -> str:
    """
    This function onverts a CNF (list of clauses) to a human-readable string using
    logical operators.
    
    Args:
        clauses (List[List[int]]): list of clauses
    
    Returns:
        _ (str): string representation of CNF
    """
    clause_strs = []

    for cl in clauses:
        
        if len(cl) == 0:
            clause_strs.append("( )")
            continue
        
        lits = [literal_to_str(l) for l in cl]
        clause_strs.append("(" + " ∨ ".join(lits) + ")")
    
    return " ∧ ".join(clause_strs)



def is_valid_ks_formula(formula:str, k:int, s:int) -> bool:
    """
    This function checks wether a formula is a valid (k, s)-SAT formula.

    Args:
        formula (str): string representation of a formula
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal

    Returns:
        _ (bool): boolean that indicates wether the formula is valid or not
    """
    count = {}
    clauses = formula.split("∧")

    for c in clauses:
        c = c[1:-1].split("∨")
        
        if len(c) != k:
            return False
        
        for l in c:
            count[l] = count.get(l, 0) + 1
            
            if count[l] > s:
                return False
    
    return True



if __name__ == "__main__":

    K = 4
    S = 5
    M = 14

    n_lower = int(K * M / S) + 1
    n_upper = M # in fact M - 1, but we need M for the range

    NET_HIDDEN = 256
    POLICY_LR = 3e-4
    EPOCHS = 500
    BATCH_SIZE = 32
    MC_SAMPLES = 512
    OCC_PEN_COEFF = 1.0
    ENTROPY_COEFF = 1e-3

    for n in range(n_lower, n_upper):

        for _ in range(50):

            print(f"Parameters: k = {K}, s = {S}, n = {n}, m = {M}")

            policy, found = train_reinforce(n=n,
                                            m=M,
                                            k=K,
                                            s=S,
                                            hidden=NET_HIDDEN,
                                            lr=POLICY_LR,
                                            epochs=EPOCHS,
                                            batch_size=BATCH_SIZE,
                                            mc_samples_reward=MC_SAMPLES,
                                            occ_penalty_coeff=OCC_PEN_COEFF,
                                            entropy_coeff=ENTROPY_COEFF)

            if found is None:
                print(f"Training finished without finding UNSAT. Parameters: k = {K}, s = {S}, n = {n}, m = {M}")
            


    print("DONE")
