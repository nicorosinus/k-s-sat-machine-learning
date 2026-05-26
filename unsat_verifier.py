from pysat.formula import CNF
from pysat.solvers import Solver
from typing import List



NOT_CH = "¬"
OR_CH = "∨"
AND_CH = "∧"



def extract_formulas(filepath:str) -> List[str]:
    """
    This function extracts the formulas from the given file.

    Args:
        filepath (str): path to file

    Returns:
        formulas (List[str]): list of formulas
    """
    formulas = []
    
    with open(filepath, "r", encoding="utf-8") as unsat_file:

        for line in unsat_file:

            line = line.split("formula = ")
            formula = line[1]
            formulas.append(formula)
    
    return formulas



def parse_formula(formula:str) -> List[int]:
    """
    This function transforms the formula to a list of integers.

    Args:
        formula (str): (k, s)-SAT CNF

    Returns:
        clauses (List[int]): list of integers corresponding to the formula
    """
    clauses = []

    for cl in formula.split(AND_CH):
        cl = cl.strip()

        if cl.startswith("(") and cl.endswith(")"):
            cl = cl[1:-1]
        
        lits = []

        for lit in cl.split(OR_CH):
            
            lit = lit.strip()
            sign = 1
            
            if lit.startswith(NOT_CH):
                sign = -1
                lit = lit[1:].strip()
            
            if lit.startswith("x"):
                lit = lit[1:]
            
            if lit:
                lits.append(sign * int(lit))
        
        if lits:
            clauses.append(lits)
    
    return clauses



def check_satisfiability(formula:str) -> bool:
    """
    This function checks a formula for satisfiability.

    Args:
        formula (str): (k, s)-SAT CNF

    Returns:
        _ (bool): True if formula is satisfiable, False otherwise
    """
    clauses = parse_formula(formula)
    cnf = CNF(from_clauses=clauses)
    with Solver(name="glucose3", bootstrap_with=cnf) as solver:
        return solver.solve()



if __name__ == "__main__":

    formulas = extract_formulas("evolutionary/unsat_genetic.txt")

    for i, formula in enumerate(formulas, 1):
        sat = check_satisfiability(formula)
        print(f"Formula {i} is {"SAT" if sat else "UNSAT"}.")