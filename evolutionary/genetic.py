import random
import numpy as np

from pysat.formula import CNF
from pysat.solvers import Solver
from typing import Dict, List, Tuple



Literal = Tuple[int, int]
Clause = List[Literal]
Formula = List[Clause]
ClausePySat = List[List[int]]

    

def random_genome(n:int, m:int, k:int, s:int) -> np.ndarray:
    """
    This function creates a genome matrix where each clause has exactly k distinct variables 
    and each variable occurs <= s if possible.
    
    The genome matrix has size n × m where n is the number of variables and m is the number 
    of clauses. It is filled with numbers representing different states:
    
    -1 the occurence of a negated variable i in clause j
    0 the absence of a variable i in clause j
    1 the occurence of a variable i in clause j
     
    An invalid genome matrix can be repaired using the repair_genome function.

    Args:
        n (int): number of variables
        m (int): number of clauses
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal

    Returns:
        genome (np.ndarray): genome matrix
    """
    genome = np.zeros((n, m), dtype=int)
    occ = [0] * n

    for j in range(m):
        clause_vars = []
        attempts = 0

        while len(clause_vars) < k:
            attempts += 1
            candidates = [i for i in range(n) if i not in clause_vars and occ[i] < s]
            
            if not candidates:
                candidates = [i for i in range(n) if i not in clause_vars]
            
            if not candidates:
                break
            
            v = random.choice(candidates)
            genome[v, j] = random.choice([1, -1])
            clause_vars.append(v)
            occ[v] += 1
            
            if attempts > 10000:
                break
    
    return genome



def genome_to_clauses(genome:np.ndarray) -> ClausePySat:
    """
    This function converts the genome matrix to a list of clauses in PySAT integer format.
    
    Args:
        genome (np.ndarray): genome matrix of size n × m

    Returns:
        clauses (ClausePySat): clauses extracted from genome matrix
    """
    n, m = genome.shape
    clauses = []

    for j in range(m):
        clause = []

        for i in range(n):
            
            val = int(genome[i, j])

            if val == 1: 
                clause.append(i + 1)
            
            elif val == -1: 
                clause.append(-(i + 1))

        clauses.append(clause)
    
    return clauses



def genome_to_formula(genome:np.ndarray) -> Clause:
    """
    This function returns a list of clauses as (var_index, sign) pairs.
    
    Args: 
        genome (np.ndarray): genome matrix of size n × m

    Returns:
        F (Clause): list of clauses in (var_index, sign) format
    """
    n, m = genome.shape
    F = []

    for j in range(m):
        
        clause = []

        for i in range(n):
            
            if genome[i, j] != 0:
                clause.append((i, int(genome[i, j])))
        
        F.append(clause)
    
    return F



def lit_str(l:Literal) -> str:
    """
    This function converts a literal into a human readable form.

    Args:
        l (Literal): literal that shall be converted

    Returns:
        literal (str): string representation of literal with optinal negation
    """
    literal = ('' if l[1] == 1 else '¬') + f"x{l[0] + 1}"
    return literal



def formula_str(F:Formula) -> str:
    """
    This function converts a logical formula into a human-readable form.

    Args:
        F (Formula): formula that shall be converted

    Returns:
        formula (str): string representation of SAT formula
    """
    formula = " ∧ ".join("(" + " ∨ ".join(lit_str(l) for l in c) + ")" for c in F)
    return formula



def repair_genome(genome:np.ndarray, k:int, s:int, max_iters:int=10) -> np.ndarray:
    """
    This function enforces the (k, s)-SAT constraints on the genome. It performs an 
    iterative local search until the genome is stable or reaches a limit.

    It does not enforce the constraints for 100%, but the output is very likely 
    a valid (k, s)-SAT formula.

    Args:
        genome (np.ndarray): genome matrix
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal
        max_iters (int): number of maximal iterations

    Returns:
        genome (np.ndarray): repaired genome matrix
    """

    n, m = genome.shape
    occ = np.sum(genome != 0, axis=1).tolist() 
    
    for _ in range(max_iters):
        
        changed = False

        for j in range(m):
            
            clause_vars = [i for i in range(n) if genome[i, j] != 0]

            # trim clause vars
            while len(clause_vars) > k:
                v = random.choice(clause_vars)
                genome[v, j] = 0
                occ[v] -= 1
                clause_vars.remove(v)
                changed = True

            # add clause vars
            inner_tries = 0

            while len(clause_vars) < k:

                inner_tries += 1
                candidates = [i for i in range(n) if i not in clause_vars and occ[i] < s]
                
                if not candidates: 
                    candidates = [i for i in range(n) if i not in clause_vars]
                
                if not candidates:
                    break

                v = random.choice(candidates)
                genome[v, j] = random.choice([1, -1])
                occ[v] += 1
                clause_vars.append(v)
                changed = True
                
                if inner_tries > 1000:
                    break

        for v in range(n): 

            while occ[v] > s:
                
                cols = [j for j in range(m) if genome[v, j] != 0]
                
                if not cols:
                    break
                
                j = random.choice(cols)
                genome[v, j] = 0
                occ[v] -= 1
                changed = True
                
                clause_vars = [i for i in range(n) if genome[i, j] != 0]
                
                if len(clause_vars) < k:
                    
                    candidates = [i for i in range(n) if i not in clause_vars and occ[i] < s]
                    
                    if not candidates:
                        candidates = [i for i in range(n) if i not in clause_vars]
                    
                    u = random.choice(candidates)
                    genome[u, j] = random.choice([1, -1])
                    occ[u] += 1
                    changed = True

        if not changed:
            break

    # final check
    occ = np.sum(genome != 0, axis=1).tolist()
    
    for j in range(m): 

        clause_vars = [i for i in range(n) if genome[i, j] != 0]
        
        if len(clause_vars) != k:
            
            while len(clause_vars) > k: 
                v = random.choice(clause_vars)
                genome[v, j] = 0
                occ[v] -= 1
                clause_vars.remove(v)
            
            while len(clause_vars) < k: 

                candidates = [i for i in range(n) if i not in clause_vars and occ[i] < s]
                
                if not candidates:
                    candidates = [i for i in range(n) if i not in clause_vars]
                
                if not candidates: 
                    break

                v = random.choice(candidates)
                genome[v, j] = random.choice([1, -1])
                occ[v] += 1
                clause_vars.append(v)

    return genome



def count_solutions(clauses:ClausePySat, n:int) -> int:
    """
    This function counts the exact number of satisfying assignments using the 
    glucose3 solver.

    Args:
        clauses (ClausePySat): formula in PySAT integer format
        n (int): number of variables

    Returns:
        total (int): number of satisfying assignments
    """
    cnf = CNF(from_clauses=clauses)

    with Solver(name="glucose3", bootstrap_with=cnf) as solver:
        total = sum(1 for _ in solver.enum_models())
    
    return total



def evaluate_formula_fraction_satisfied(clauses:List[List[int]], n_vars:int, mc_samples:int=512) -> float:
    """
    This function calculates a Monte Carlo estimate of fraction of assignments that satisfy the CNF.

    Args:
        clauses (List[List[int]]): list of clauses
        n_vars (int): number of variables
        mc_samples (int): iterations of Monte Carlo

    Returns:
        _ (float): float in [0, 1] where 1.0 <-> tautology and 0.0 <-> unsatisfiable
    """
    if len(clauses) == 0:
        return 1.0
    
    rng = np.random.default_rng()
    batch_size = mc_samples
    remaining = mc_samples
    clause_vars = []
    clause_signs = []
    
    sat_count = 0

    for cl in clauses:
        clause_vars.append(np.array([abs(l) - 1 for l in cl], dtype=np.int32))
        clause_signs.append(np.array([1 if l > 0 else 0 for l in cl], dtype=np.uint8))
    
    
    while remaining > 0:

        bsz = min(batch_size, remaining)
        assigns = rng.integers(0, 2, size=(bsz, n_vars), dtype=np.uint8).astype(bool)
        satisfied_mask = np.ones(bsz, dtype=bool)
        
        for vars, signs in zip(clause_vars, clause_signs):
        
            vals = assigns[:, vars]
            literal_ok = vals == (signs == 1)
            clause_ok = np.any(literal_ok, axis=1)
            satisfied_mask &= clause_ok
        
            if not satisfied_mask.any():
                break
        
        sat_count += int(satisfied_mask.sum())
        remaining -= bsz
    
    return float(sat_count) / float(mc_samples)



def has_pure_literal(clauses:ClausePySat, n:int) -> bool:
    """
    This function checks weather the clauses contain at least one pure literal.

    Args:
        clauses (ClausePySat): clauses that are checked

    Returns:
        _ (bool): boolean that indicates weather the clauses contain a pure literal or not
    """
    pure = False
    polarity = [set() for _ in range(n)]
    
    for cl in clauses:
        
        for lit in cl:
            
            v = abs(lit) - 1
            polarity[v].add(1 if lit > 0 else -1)
    
    for v in range(n):
        
        if len(polarity[v]) == 1:
            
            pure = True
            break
    
    return pure



def is_unsat_formula(clauses:List[List[int]]) -> bool:
    """
    This function checks wether a formula is unsatisfiable.

    Args:
        clauses (List[List[int]]): formula clauses

    Returns:
        not-result (bool): True if formula is unsatisfiable, else False
    """
    cnf = CNF(from_clauses=clauses)
    
    with Solver(name="glucose3", bootstrap_with=cnf) as solver:
        result = solver.solve()

    return not result



def fitness(genome:np.ndarray, n:int, k:int, s:int) -> Tuple[float, bool, Dict]:
    """
    This function calculates the fitness score for the genome matrix.

    Args:
        genome (np.ndarray): genome matrix
        n (int): number of variables
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal

    Returns:
        score, bool, dict (float, bool, Dict): score <-> fitness score, bool <-> boolean that represents the satisfiability, dict <-> information dictionary
    """
    genome = repair_genome(genome, k, s)
    clauses = genome_to_clauses(genome)

    frac_satisfied = evaluate_formula_fraction_satisfied(clauses, n)
    exact_count = None

    if frac_satisfied < 0.03:
        exact_count = count_solutions(clauses, n) / (2**n)

    pure = has_pure_literal(clauses, n)

    if frac_satisfied == 0.0:
        is_unsat = is_unsat_formula(clauses)
    
    else:
        is_unsat = False

    if is_unsat:
        score = 10.0 + 0.1 * (genome.shape[1] - n)
        return score, True, {"pure": pure, "clauses": clauses, "num_solutions": 0}
    
    if exact_count is not None:
        frac_unsat = 1.0 - exact_count
    
    else:
        frac_unsat = 1.0 - frac_satisfied

    delta = genome.shape[1] - n
    penalty = 0.0
    
    if pure:
        penalty += 0.5
    
    score = frac_unsat + 0.1 * delta - penalty

    return score, False, {"frac_satisfied": frac_satisfied, "pure": pure, "clauses": clauses}




def mutate(genome:np.ndarray, s:int) -> np.ndarray:
    """
    This function performs the mutation. A mutation can be

    - a bitflip of one random variable in one random clause
    - a bitflip of x random variables
    - a bitflip of all variables in one random clause
    - a variable replacement
    - a sign swap between two random variables in two random clauses
    - a variable switch

    Args:
        genome (np.ndarray): genome matrix
        s (int): maximal number of occurences per literal

    Returns:
        child (np.ndarray): repaired and mutated genome matrix
    """
    child = genome.copy()
    n, m = child.shape

    op = random.choice(["flip-1", "flip-x", "flip-clause", "replace", "sign-swap-2", "move"])
    
    if op == "flip-1": # bitflip

        j = random.randrange(m)
        i_candidates = [i for i in range(n) if child[i, j] != 0]
        
        if i_candidates:
            i = random.choice(i_candidates)
            child[i, j] *= -1
        
    elif op == "flip-x": # flip x random variable signs

        lit_positions = [(i, j) for j in range(m) for i in range(n) if child[i, j] != 0]

        x = random.randrange(1, len(lit_positions))
        
        lit_positions = random.sample(lit_positions, x)

        if not lit_positions:
            return child

        for (pos_1, pos_2) in lit_positions:
            child[pos_1, pos_2] *= -1
            
    elif op == "flip-clause": # change all variables of one random clause

        j = random.randrange(m)
        vars = [i for i in range(n) if child[i, j] != 0]
        for i in vars:
            child[i, j] *= -1
    
    elif op == "replace": # variable replacement

        j = random.randrange(m)
        i_candidates = [i for i in range(n) if child[i, j] != 0]

        if i_candidates:
            i_old = random.choice(i_candidates)
            occ = np.sum(child != 0, axis=1)
            candidates = [i for i in range(n) if i not in i_candidates and occ[i] < s]
            
            if candidates:
                i_new = random.choice(candidates)
                child[i_new, j] = child[i_old, j]
                child[i_old, j] = 0
        
    elif op == "sign-swap-2": # swap variable signs in two clauses that contain the same variable

        occ_list = [list(np.nonzero(child[i, :])[0]) for i in range(n)]
        vars_multi = [v for v in range(n) if len(occ_list[v]) >= 2]

        if vars_multi:

            var = random.choice(vars_multi)
            j_1, j_2 = random.sample(occ_list[var], 2)
            child[var, j_1] *= -1
            child[var, j_2] *= -1
            
    else:  # switch two variables, one clause is then of size > k and another is of size < k (it can be repaired using the repair_genome function)
        
        j1 = random.randrange(m)
        i_candidates = [i for i in range(n) if child[i, j1] != 0]
        
        if i_candidates:
            i = random.choice(i_candidates)
            j2 = random.randrange(m)
            if j2 != j1 and child[i, j2] == 0:
                child[i, j2] = child[i, j1]
                child[i, j1] = 0
        
    return child



def crossover(a:np.ndarray, b:np.ndarray, s:int) -> np.ndarray:
    """
    This function performs the crossover, that means it takes two "parents" and 
    combines them to a "child". Doing so, it tries to stay in the constraints of 
    s, that means:

    - it takes a random clause from the parents if neither of them hurt the s-constraint
    - it takes the safe clause if only one parent is safe
    - it takes the clause with the smaller total excess if both parents are unsafe

    Args:
        a (np.ndarray): parent 1
        b (np.ndarray): parent 2
        s (int): number of maximal occurence per literal

    Returns:
        child (np.ndarray): child matrix
    """
    n, m = a.shape
    child = np.zeros((n, m), dtype=int)
    occ = [0] * n

    for j in range(m):

        clause_a = a[:, j]
        clause_b = b[:, j]

        occ_a_copy = occ.copy()
        
        for i in range(n):
            if int(clause_a[i]) != 0:
                occ_a_copy[i] += 1
        
        occ_b_copy = occ.copy()
        
        for i in range(n):
            if int(clause_b[i]) != 0:
                occ_b_copy[i] += 1
        
        a_violates = any(o > s for o in occ_a_copy)
        b_violates = any(o > s for o in occ_b_copy)

        if not a_violates and not b_violates: # no violation

            if random.random() < 0.5:
                selected_clause = clause_a.copy()
                new_occ = occ_a_copy
            else:
                selected_clause = clause_b.copy()
                new_occ = occ_b_copy
        
        elif not a_violates and b_violates: # second parent violates

            selected_clause = clause_a.copy()
            new_occ = occ_a_copy
        
        elif a_violates and not b_violates: # first parent violates
            selected_clause = clause_b.copy()
            new_occ = occ_b_copy
        
        else: # both parents violate
            excess_a = sum(max(0, o - s) for o in occ_a_copy)
            excess_b = sum(max(0, o - s) for o in occ_b_copy)

            if excess_a <= excess_b:
                selected_clause = clause_a.copy()
                new_occ = occ_a_copy
            else:
                selected_clause = clause_b.copy()
                new_occ = occ_b_copy
        
        child[:, j] = selected_clause
        occ = new_occ

    return child



def evolve(pop_size:int=50, gens:int=200, elitism:int=2, n:int=6, m:int=10, k:int=2, s:int=2) -> Tuple[np.ndarray, int, bool, Dict]:
    """
    This function performs the evolutionary step.

    Args:
        pop_size (int): size of population
        gens (int): maximum number of cycles the evolutionary algorithm will execute
        elitism (int): number of best-performing individuals from the current generation that are carried over (unmodified) directly into the next generation's population
        n (int): number of variables
        m (int): number of clauses
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal
    """
    pop = [random_genome(n, m, k, s) for _ in range(pop_size)]
    best = None
    best_score = -1e9

    for gen in range(1, gens + 1):
        scored = []
        
        for g in pop:
            score, is_unsat, info = fitness(g, n, k, s)
            scored.append((score, g, is_unsat, info))
            
            if is_unsat:
                return g, gen, True, info
            
            if score > best_score:
                best_score = score
                best = (g.copy(), score, info)
        
        scored.sort(key=lambda x: x[0], reverse=True)
        newpop = [scored[i][1] for i in range(min(elitism, len(scored) // 2))] 
        
        while len(newpop) < pop_size:
            a, b = random.sample(scored, 2)
            parent = a[1] if a[0] > b[0] else b[1]
            
            if random.random() < 0.7:
                child = mutate(parent, s)
            
            else:
                mate = random.choice(scored)[1]
                child = crossover(parent, mate, s)
            
            newpop.append(child)
        
        pop = newpop
    
    return best[0], gens, False, {"best_score": best_score, "best_info": best[2]}



def is_valid_ks_formula(formula:str, k:int, s:int) -> bool:
    """
    This function checks weather a formula is a valid (k, s)-SAT formula.

    Args:
        formula (str): string representation of a formula
        k (int): number of literals per clause
        s (int): number of maximal occurence per literal

    Returns:
        _ (bool): boolean that indicates weather the formula is valid or not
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
    M = 100

    n_lower = int(K * M / S) + 1
    n_upper = M # in fact M - 1, but we need M for the range

    POP_SIZE = 150
    GENS = 2500
    ELITISM = 20
    
    for n in range(n_lower, n_upper):

        for _ in range(50):

            print(f"Running for k = {K}, s = {S}, n = {n}, m = {M}")

            best_genome, gens_done, found_unsat, info = evolve(pop_size=POP_SIZE, gens=GENS, elitism=ELITISM, n=n, m=M, k=K, s=S)
            F_pairs = genome_to_formula(best_genome)
            clauses = genome_to_clauses(best_genome)

            if is_valid_ks_formula(formula_str(F_pairs), K, S):
                                                
                if found_unsat:

                    print(f"Found unsatisfiable formula: {formula_str(F_pairs)}")

                    with open("unsat_genetic.txt", "a", encoding="utf-8") as unsat_file:
                        unsat_file.write(f"k = {K} ; s = {S} ; n = {n} ; m = {M} ; formula = {formula_str(F_pairs)}\n")
                                                
                else:

                    print(f"Found satisfiable formula: {formula_str(F_pairs)}")
                        
            else:

                print(f"The formula is not a valid (k, s)-SAT formula: {formula_str(F_pairs)}")



    print("DONE")
