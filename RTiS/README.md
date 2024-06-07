# Author: Homero Reyes
# Version 2024-June-6.

reTIS class
-----------

Contains all the functions needed to calculate the free energy of a pyRETIS Molecular Dynamics simulation with LAMMPS.
Two files are necessary to run the calculations: 
	1. TIS_analysis.py
		Implementation of transition interface sampling (TIS) for a process composed of either one (AB) or two (AB and BC) parts, each of them divided as well into two (forward and backward).
		To run the analysis, the path of the input file must be parsed.
	2. Input file
		Contains the description of the system and paths of the pyRETIS outputs. Name must be ~.in or in.~

The data of the pyRETIS outputs can be obtained with the 'getFiles' script, which will generate two directories: AB and BA, each containing the corresponding energy, order, and pathensemble .txt files of the simulations. The path of the directory containing this two folders is included in the input file and can be named as the user decides, the only requirement is for the directories of the forward and backward simulations to either be named AB and BA, respectively, or include "AB" and "BA" in the name so they can be found by the reTIS class functions.

