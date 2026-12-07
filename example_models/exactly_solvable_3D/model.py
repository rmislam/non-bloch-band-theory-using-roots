"""Published Fig. 10(d) parameters; analytical reference kept out of solver.

Yang & Bergholtz, PRR 7, 023233 (2025), Eqs. 2.4, 2.27, Fig. 8 caption.
Full det(E-H)=E**2 * f(E,beta). We test dispersive factor f only.
"""
import numpy as np

T=np.array([1.8,1.8,1.5])
GAMMA=np.full(3,np.sqrt(3.))
PLUS=T+GAMMA
MINUS=T-GAMMA
CONSTANT=float(np.sum(PLUS*MINUS+1.))


def hamiltonian(beta):
    beta=np.asarray(beta,complex)
    result=np.zeros(beta.shape[:-1]+(4,4),complex)
    result[...,0,1:]=PLUS+1/beta
    result[...,1:,0]=MINUS+beta
    return result


def characteristic(energy,beta):
    return energy**2-CONSTANT-np.sum(PLUS*beta+MINUS/beta,axis=-1)


def analytical_energies(size=26):
    """Dispersive BULK n=3 only, q_j=m*pi/N, m=1,...,N-1."""
    q=np.pi*np.arange(1,size)/size
    values=PLUS*MINUS+1
    # Separate square roots follow Eq. 2.27, including complex hopping products.
    amplitude=2*np.sqrt(PLUS.astype(complex))*np.sqrt(MINUS.astype(complex))
    terms=values[:,None]+amplitude[:,None]*np.cos(q)
    squared=terms[0,:,None,None]+terms[1,None,:,None]+terms[2,None,None,:]
    positive=np.sqrt(squared.ravel())
    return np.r_[positive,-positive]


def reference_rectangle():
    """For THESE parameters E**2 fills a rectangle; validation only, not solver."""
    amplitude=2*np.sqrt((PLUS*MINUS).astype(complex))
    return (CONSTANT-np.sum(abs(amplitude.real)),CONSTANT+np.sum(abs(amplitude.real)),
            -np.sum(abs(amplitude.imag)),np.sum(abs(amplitude.imag)))


def reference_membership(energies):
    a,b,c,d=reference_rectangle();z=np.asarray(energies)**2
    return (z.real>=a)&(z.real<=b)&(z.imag>=c)&(z.imag<=d)
