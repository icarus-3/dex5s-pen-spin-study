"""Locked order of new-seed stress branches and the dimensionless g multiples."""
ORDER=("O","Y30","S0","L120","S15","Y60","L0","S120","L30","Y15","S60","Y0","L15","S30","Y120","L60")
CODES=("0","15","30","60","120")
LEVELS=tuple(int(k)/10 for k in CODES)
assert len(ORDER)==16 and set(ORDER)=={"O"}|{g+k for g in "SLY" for k in CODES}


def factor(g):
    return 0 if g=="O" else int(g[1:])//15

