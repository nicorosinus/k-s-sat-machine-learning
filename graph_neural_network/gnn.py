import random
import torch
import torch.nn as nn
import torch.nn.functional as F



from pysat.solvers import Solver
from typing import List, Tuple



K = 4
S = 5
M = 100
N_LOWER = int(K * M / S) + 1

HIDDEN = 512
ROUNDS = 20
LR = 1e-3
STEPS = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def build_ks_structure(n:int, m:int, k:int, s:int) -> Tuple[List[List[int]], List[int]]:
    """
    This function builds the skeleton of a (k, s)-SAT formula.

    Args:
        n (int): number of variables
        m (int): number of clauses
        k (int): number of literals per clause
        s (int): number of maximal occurences

    Returns:
        clause_to_lits (List[List[int]]): list of clauses as literal IDs
        lit_to_var (List[int]): mapping from literals to variables
    """
    clause_to_lits = []
    lit_to_var = []
    var_count = [0] * n
    lit_id = 0

    for _ in range(m):
        clause = []
        
        for _ in range(k):
            candidates = [v for v in range(n) if var_count[v] < s]
            
            if not candidates:
                raise RuntimeError("Cannot satisfy (k,s)-constraint!")
            
            v = random.choice(candidates)
            var_count[v] += 1
            clause.append(lit_id)
            lit_to_var.append(v)
            lit_id += 1
        
        clause_to_lits.append(clause)

    return clause_to_lits, lit_to_var



class SATGNN(nn.Module):
    
    
    
    def __init__(self, n:int, m:int, n_lits:int, hidden:int=64, rounds:int=3) -> None:
        """
        This function initializes an object of the class SATGNN.

        Args:
            n (int): number of variables
            m (int): number of clauses
            n_lits (int): number of literals
            hidden (int): number of hidden dimensions
            rounds (int): number of rounds
        """
        super().__init__()
        self.rounds = rounds

        self.var_emb = nn.Embedding(n, hidden)
        self.clause_emb = nn.Embedding(m, hidden)
        self.lit_emb = nn.Embedding(n_lits, hidden)

        self.msg_c2l = nn.Linear(hidden, hidden)
        self.msg_v2l = nn.Linear(hidden, hidden)
        self.msg_l2v = nn.Linear(hidden, hidden)
        self.msg_l2c = nn.Linear(hidden, hidden)

        self.upd_l = nn.GRUCell(hidden, hidden)
        self.upd_v = nn.GRUCell(hidden, hidden)
        self.upd_c = nn.GRUCell(hidden, hidden)

        self.sign_head = nn.Linear(hidden, 1)



    def forward(self, clause_to_lits:List[List[int]], lit_to_var:List[int]) -> torch.Tensor:
        """
        This function performs the forward pass through the SATGNN network.
        It performs several rounds of information exchange between clauses, 
        literals and variables and finally outputs one number per literal in 
        a tensor saying "How likely should this literal be positive?".

        Args:
            clause_to_lits (List[List[int]]): list of clauses as literal IDs
            lit_to_var (List[int]): mapping from literals to variables

        Returns:
            logits (torch.Tensor): one tensor saying "How likely should this literal be positive?" for every literal
        """
        C = len(clause_to_lits)
        L = len(lit_to_var)
        V = self.var_emb.num_embeddings

        device = self.var_emb.weight.device

        v = self.var_emb(torch.arange(V, device=device))
        c = self.clause_emb(torch.arange(C, device=device))
        l = self.lit_emb(torch.arange(L, device=device))

        for _ in range(self.rounds):
            
            # clause to literal
            msg_l = torch.zeros_like(l)
            
            for ci, lits in enumerate(clause_to_lits):
                mc = self.msg_c2l(c[ci])
                
                for li in lits:
                    msg_l[li] += mc

            # variable to literal
            for li, vi in enumerate(lit_to_var):
                msg_l[li] += self.msg_v2l(v[vi])

            l = self.upd_l(msg_l, l)

            # literal to variable
            msg_v = torch.zeros_like(v)
            
            for li, vi in enumerate(lit_to_var):
                msg_v[vi] += self.msg_l2v(l[li])
            
            v = self.upd_v(msg_v, v)

            # literal to clause
            msg_c = torch.zeros_like(c)
            
            for ci, lits in enumerate(clause_to_lits):
                
                for li in lits:
                    msg_c[ci] += self.msg_l2c(l[li])
            
            c = self.upd_c(msg_c, c)

        logits = self.sign_head(l).squeeze(-1)
        
        return logits



def sample_signs(logits:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    This function samples literal signs from Bernoulli distributions.

    Args:
        logits (torch.Tensor): one tensor saying "How likely should this literal be positive?" for every literal

    Returns: 
        signs (torch.Tensor): sampled {0, 1} tensor
        logp (torch.Tensor): log-probabilities
    """
    probs = torch.sigmoid(logits)
    dist = torch.distributions.Bernoulli(probs)
    signs = dist.sample()
    logp = dist.log_prob(signs)
    
    return signs, logp



def build_cnf(signs:torch.Tensor, clause_to_lits:List[List[int]], lit_to_var:List[int]) -> List[List[int]]:
    """
    This function builds the CNF formula with signs.

    Args:
        signs (torch.Tensor): sampled {0, 1} tensor
        clause_to_lits (List[List[int]]): list of clauses as literal IDs
        lit_to_var (List[int]): mapping from literals to variables

    Returns:
        clauses (List[List[int]]): CNF in PySAT format
    """
    clauses = []
    
    for lits in clause_to_lits:
        clause = []
        
        for li in lits:
            
            v = lit_to_var[li] + 1
            clause.append(v if signs[li] > 0 else -v)
        
        clauses.append(clause)
    
    return clauses


def is_unsat(clauses:List[List[int]]) -> bool:
    """
    This function checks a CNF for unsatisfiablity.

    Args:
        clauses (List[List[int]]): CNF in PySAT format

    Returns:
        (not s.solve()) (bool): True if CNF is unsatisfiable, else False
    """
    with Solver(name="glucose3", bootstrap_with=clauses) as s:
        return not s.solve()



def cnf_to_logic(clauses:List[List[int]]) -> str:
    """
    This function converts a CNF in PySAT format into a human-readable 
    logical formula.

    Args:
        clauses (List[List[int]]): CNF in PySAT format

    Returns:
        (" ∧ ".join(clause_strs)) (str): string representation of the CNF
    """
    clause_strs = []

    for clause in clauses:
        lits = []

        for lit in clause:

            if lit > 0:
                lits.append(f"x{lit}")
            
            else:
                lits.append(f"¬x{abs(lit)}")
        
        clause_strs.append("(" + " v ".join(lits) + ")")
    
    return " ∧ ".join(clause_strs)



def main() -> None:
    """
    This function puts everything together.
    """
    for n in range(N_LOWER, M):

        clause_to_lits, lit_to_var = build_ks_structure(n, M, K, S)
        n_lits = len(lit_to_var)

        model = SATGNN(n, M, n_lits, HIDDEN, ROUNDS).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)

        best_unsat = None

        for step in range(1, STEPS + 1):
            
            logits = model(clause_to_lits, lit_to_var)
            signs, logp = sample_signs(logits)

            clauses = build_cnf(signs, clause_to_lits, lit_to_var)
            unsat = is_unsat(clauses)

            reward = 1.0 if unsat else 0.0
            loss = -(reward * logp.mean())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if unsat:
                
                print(f"UNSAT formula found at step {step}")
                best_unsat = clauses
                break

            if step % 50 == 0:
                print(f"Step {step}: still SAT")

        print("\n=== Result ===")
        
        if best_unsat:
            
            logic_formula = cnf_to_logic(best_unsat)
            print(f"UNSAT ({K},{S})-SAT formula found: {logic_formula}")

            with open("unsat_gnn.txt", "a", encoding="utf-8") as gnn_file:
                gnn_file.write(f"Parameters: k = {K}, s = {S}, n = {n}, m = {M}\n")
                gnn_file.write(f"Formula = {logic_formula}\n")
        
        else:
            print("No UNSAT formula found.")



if __name__ == "__main__":
    main()
