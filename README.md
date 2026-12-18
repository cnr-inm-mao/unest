# unest
UNEST: A MATLAB code for UNcertainty ESTimation

This deposit contains a prototype Matlab implementation of the surrogate model and uncertainty estimation described in the paper "Uncertainty Estimation for Multi-fidelity Surrogate Models in Shape
Optimization" by Jeroen Wackers, Hayriye Pehlivan Solak, Riccardo Pellegrini, Andrea Serani, and Matteo Diez.

### Code
The Matlab code, limited to D=1 for simplicity, is **combined_MF_uncertainty.m**. The code contains the training data analysis step, followed by an evaluation of the surrogate and its uncertainty over the entire domain, which is used for visualisation.

### Data
Furthermore, training sets and surrogate model outputs for the cases studied in the paper are provided as reference data. These concern:
- Section 5.1: Data/Forrester_SF_nonoise
- Section 5.2: Data/Forrester_SF_noise
- Section 5.3 Forrester 1D case: Data/Forrester_MF_noise
- Section 5.4 NACA case: Data/NACA

Depending on the case, the data files provided are:
- TrainingSet-L*.dat (L1=HF, L2=LF): each row represents a training point. The columns represent x<sub>i</sub> (D entries), followed by the output s(x<sub>i</sub>).
- SamplesforPlot.dat: output of the surrogate model, regularly spaced over the design space. Each row represents an output point. The format of the columns is
     - coordinates                     (D entries):          x,
     - surrogate                       (2 or 3 entries):     ^f<sub>H</sub>, epsilon (for MF), ~f<sub>L</sub> (equal to ^f<sub>H</sub> for SF),
     - uncertainty                     (2 or 3 entries):     U<sub>^f<sub>H</sub></sub>, U<sub>epsilon</sub> (for MF), U<sub>~f<sub>L</sub></sub> (equal to U<sub>^f<sub>H</sub></sub> for SF),
     - SRBF interpolation uncertainty  (1 or 2 entries):     U<sup>~g</sup><sub>epsilon</sub> (for MF), U<sup>~g</sup><sub>L</sub>,
     - interpolation uncertainty       (1 or 2 entries):     U<sup>I</sup><sub>epsilon</sub> (for MF), U<sup>I</sup><sub>L</sub>,
     - data uncertainty                (1 or 2 entries):     U<sup>s</sup><sub>epsilon</sub> (for MF), U<sup>s</sup><sub>L</sub>.
- CVErrors-FL*.dat (FL1=HF, FL2=LF): each row represents a number of RBF kernels M in the cross-validation loop. The columns represent the fidelity level, M, sigma<sub>CV</sub>(M), L(M), and sigma<sub>n</sub>(M) (see figure 6 of the paper.
- NACA_R1.dat: convcergence of the active learning. Each row is an iteration. Each column represents x<sub>opt</sub> (D entries), ^f<sub>opt</sub>, U<sub>^f<sub>opt</sub></sub>, and CC for that iteration.
