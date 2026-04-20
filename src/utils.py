
from scipy import linalg
import numpy as np 

class SingularMatrixError(Exception):
    """
    Raised when the coefficient matrix A is singular or near-singular.
    A matrix is considered singular when |det(A)|<1e-12. 
    """
    pass 

class MatrixValidator:
    """
    A collection of validation methods for coefficient matrix.
    Call directly as MatrixValidator.is_square(A) - no instantiation needed.
    """
    @staticmethod
    def check_dimensions(A, b) -> None:
        """ 
        Verify A is 2D, b is 1D
        A: np.ndarray, coefficient matrix. 
        b: np.ndarray, right-hand side vector
        
        raise: ValueError if dimension are incompatible.
        """
        if A.ndim != 2:
            raise ValueError(f"A must be a 2D array, but got shape {A.shape}.")
        if b.ndim != 1:
            raise ValueError(f"b must be a 1D array, but got shape {b.shape}.")
        if A.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dimension mismatch: A has {A.shape[0]} rows "
                f"but b has {b.shape[0]} elements."
            )

    @staticmethod
    def is_square(A):
        rows, cols = A.shape 
        
        if rows != cols:
            raise ValueError (f"Matrix must be square, but got shape {A.shape}.")
        
    @staticmethod
    def is_nonsingular(A) -> None:
        det = np.linalg.det(A) 
        if np.abs(det) < 1e-12:
            raise SingularMatrixError(f"Matrix A is singular or near-singular (det = {det:.6e}).")
    
    @staticmethod 
    def is_symmetric(A) -> bool:
        return np.allclose(A,A.T,atol=1e-10)
    
    @staticmethod
    def is_positive_definite(A) -> bool:
        if not MatrixValidator.is_symmetric(A):
            return False
        eigenvalues = np.linalg.eigvals(A)
        return np.all(eigenvalues>0)
    
    @staticmethod
    def is_diagonally_dominant(A) -> bool:
        rows, cols = A.shape
        for i in range(rows):
            diagonal = np.abs(A[i,i])
            row_sum  = np.sum(np.abs(A[i,:]))
            off_diagonal = row_sum - diagonal
            if diagonal <= off_diagonal:
                return False 
        return True 

    @staticmethod
    def is_banded(A,lower,upper)-> bool:
        rows, cols = A.shape
        for i in range(rows):
            for j in range(cols):
                if (j<i-lower or j>i+upper):
                    if np.abs(A[i,j]) > 1e-12:
                        return False
        return True
    