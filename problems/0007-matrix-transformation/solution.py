import numpy as np

def transform_matrix(A: list[list[int|float]], T: list[list[int|float]], S: list[list[int|float]]) -> list[list[int|float]]:
    A = np.array(A)
    T = np.array(T)
    S = np.array(S)
    if T.shape[0]!=T.shape[1] or S.shape[0]!=S.shape[1]:
        return -1
    if np.linalg.matrix_rank(T)!=T.shape[0] or np.linalg.matrix_rank(S)!=S.shape[0]:
        return -1
    T_inv = np.linalg.inv(T)
    result = T_inv @ A @ S 
    result = result.tolist()
    return result 
