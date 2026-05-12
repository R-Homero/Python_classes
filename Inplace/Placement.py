# Ideal interfaz calculator for reTIS
# Author: Homero Reyes
# Date: 2025-12-21

from __future__         import annotations
import sys
import numpy    as np
import pandas   as pd
import subprocess
import argparse
import math
import os
import time
import warnings
import pathlib
import re
sys.path.append('/home/hreyesp1/Python_classes')
from RTiS.TISA  		import reTIS
from collections        import defaultdict
from decimal            import *
from natsort            import natsorted 
from datetime           import timedelta
from matplotlib         import pyplot as plt
from numpy.typing       import ArrayLike
from concurrent.futures import ProcessPoolExecutor
import shutil
from scipy.interpolate import interp1d
# .......................................
DEBUG           = False
current_path    = pathlib.Path().absolute()
seed_value      = time.time()
# .......................................
# 'extra_files': "['MgY.meam','library.meam','density_detection.py']"
class INplace:
	INplace_path = pathlib.Path(__file__).parent.resolve()
	if 'Figures.mplstyle' in os.listdir(INplace_path):
            plt.style.use(INplace_path/'Figures.mplstyle')

	def __init__(self,Path:str):
		if isinstance(Path,dict):
			Path = pathlib.Path(Path)
		self.path                   = Path
		self.read_input             = self.read_input_file()
		self.Figures_path           = self.read_input['Figures']
		self.OutPath                = self.read_input['OutDir']
		self.seed                   = self.read_input['Seed']
		self.Ptarget_interface		= self.read_input['Ptarget']
		self.temperature			= self.read_input['Temperature']
		self.load_dir				= self.read_input['LoadDir']
		self.job_name				= self.read_input.get('job_name','idIn')
		self.treshold				= self.read_input.get('treshold',0.1)
		self.retis_steps			= self.read_input.get('retis_steps',350)
		self.retis_interfaces		= self.get_interfaces_from_retis_input()
		np.random.seed(self.seed)

		return
	
	def read_input_file(self) -> dict:
		'''
		Parameters
		----------
		Path: string
				Location of input file

		Returns
		-------
		SystemInput_data: dict
					Dictionary with the information of the input file
		'''

		def InputValue(line:str)-> str|float:
			if len(line.split()) == 3:
				Val = line.split()[-1]
			else:
				Val = ''.join(line.split()[2:])

			if './' in Val: 
				Val = Val.strip("./").replace("'","")
				Val = self.path / Val
				# Val = Val.replace('./',path).replace("'","")
			elif '/' in Val and '.' not in Val:
				Val = Val.replace("'","")
			elif any(x.isdigit() for x in Val) and '/' not in Val and not any(x.isalpha() for x in Val):  
				if '[' in Val:
					Val = Val.strip('[]').split(',')
					Val = [float(x) for x in Val]
				else:
					if '.' in Val: Val = float(Val)
					else:          Val = int(Val)
			else:
				Val = Val.replace("'","")
			
			return Val

		#? Find the input file and read it 
		if '.in' in self.path.name or 'in.' in self.path.name:
			in_file     = self.path
			path        = self.path.parent
		else:
			input_file  = [f for f in self.path.iterdir() if f.name == 'placement.in' or f.name == 'in.placement']
			# input_file  = [str(f) for f in os.listdir(self.path) if any(x in f for x in ['.in','in.'])]
			input_file  = input_file[0]
			in_file     = self.path / input_file
			path        = self.path

		lines_input = open(in_file,'r').readlines()
		# lines_input.close()
		SystemInput_data = {}

		#? Create dictionary to store parameters 
		for nl,line in enumerate(lines_input):
			if '=' in line and not line.startswith('#'):
				key                    = line.split()[0]
				SystemInput_data[key]  = InputValue(lines_input[nl])

		SystemInput_data['OutDir'] = pathlib.Path(SystemInput_data['OutDir'])
		if SystemInput_data['Figures'] == '.':
			SystemInput_data['Figures'] = path / 'Figures'
		elif SystemInput_data['Figures'] != '.':
			path_fig                    = pathlib.Path(SystemInput_data['Figures'])
			SystemInput_data['Figures'] = path_fig / 'Figures'

		if not pathlib.Path(SystemInput_data['Figures']).exists():
			subprocess.run(["mkdir",SystemInput_data['Figures']])

		if not pathlib.Path(SystemInput_data['OutDir']).exists():
			subprocess.run(["mkdir",SystemInput_data['OutDir']])

		if 'treshold' in SystemInput_data:
			SystemInput_data['treshold'] = float(SystemInput_data['treshold'])/100
		return SystemInput_data
	
	def retis_template(self,interfaces:list,load_method:str='load',**kwargs)-> str:
		'''
		Parameters
		----------
		interfaces: list
				List of interfaces for reTIS
		load_method: str
				Method to load initial path. Options: 'load' or 'restart'
		extra_files: list. Optional
				Extra files needed to run the engine. Default: None


		Returns
		-------
		template: str
				Template for reTIS input
		'''
		extra_files = kwargs.get('extra_files',None)

		simulation_dir 	= {'task': 'retis',
							'steps': self.retis_steps,
							'interfaces': interfaces}
		system_dir 		= {'units': 'metal',
							'temparature':self.temperature}
		engine_dir 		= {'timestep': 0.001,
							'class': 'lammps',
							'lmp': 'mpirun --mca btl ^openib -np 48 /home/hreyesp1/lammps-2Aug2023/src/lmp_mpi',
							'input_path': 'lammps_input',
							'subcycles': 1000,}
		if extra_files is not None:
			engine_dir['extra_files'] = [str(i) for i in extra_files.split(',')]
		tis_dir 		= {'freq': 0.0,
							'maxlength': 100000,
							'aimless': True,
							'sigma_v': -1,
							'seed': self.seed,#+ np.random.randint(1,100),
							'allowmaxlength': False,
							'zero_momentum': True,
							'rescale_energy': False}
		initial_path_dir = {'method': load_method,
							'load_folder': self.read_input['LoadDir'],
							'kick-from': 'previous'}
		retis_dir 		= {'swapfreq': 0.5,
							'nullmoves': False,
							'swapsimul': True,
							'relative_shoots': None}
		output_dir 		= {'screen': 1,
							'order-file': 1,
							'energy-file': 1,
							'restart-file': 1,
							'pathensemble-file': 1,
							'trajectory-file': 1}
		section_names 	= ['Simulation','System','Engine settings','TIS settings','Initial-path','RETIS settings','Output settings']
		section_line 	= '---------------'

		with open(self.OutPath/'retis.rst','w') as f:
			for sn in section_names:
				f.write(f'{sn}\n')
				f.write(f'{section_line}\n')
				if sn == 'Simulation':
					for key,value in simulation_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'System':
					for key,value in system_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'Engine settings':
					for key,value in engine_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'TIS settings':
					for key,value in tis_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'Initial-path':
					for key,value in initial_path_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'RETIS settings':
					for key,value in retis_dir.items():
						f.write(f'{key:17} = {value}\n')
				elif sn == 'Output settings':
					for key,value in output_dir.items():
						f.write(f'{key:17} = {value}\n')
				f.write('\n')
		
		return

	def job_template(self,job_name:str,num_processors:int=48,nodes:int=1,run_time:int=72,**kwargs)-> str:
		'''
		Creates a job submission script for SLURM scheduler

		Parameters
		----------
		num_processors: int
				Number of processors to use in the job
		nodes: int
				Number of nodes to use in the job
		run_time: int
				Wall time for the job in hours
		mail_user: str, Optional
				Address to send job notifications
		'''

		mail_user   = kwargs.get('mail_user',None)
		# mail_user = 'hreyesp1@jh.edu'
		with open(self.OutPath/f'job_retis_interfaces','w') as f:
			hrs = str(run_time)
			f.write(f'#!/bin/bash' + '\n')
			f.write(f'#SBATCH --job-name={job_name}\n')
			f.write(f'#SBATCH --time={hrs}:00:00\n')
			f.write(f'#SBATCH --nodes={nodes}\n')
			f.write(f'#SBATCH --ntasks-per-node={num_processors}\n')
			f.write(f'#SBATCH --output={job_name}.out\n')
			f.write(f'#SBATCH --partition=parallel\n')
			if mail_user is not None:
				f.write(f'#SBATCH --mail-user={mail_user}\n')
				f.write(f'#SBATCH --mail-type=BEGIN,END,FAIL\n')
			f.write('\n')
			f.write('module load anaconda\n')
			f.write('source ~/.bashrc\n')
			f.write('conda activate python_lammps\n')
			f.write('pyretisrun -i retis.rst -p\n')
		f.close()

		return
	
	def get_status(self,job_name:str):
		'''
		Parameters
		----------
		job_name: str
				Name of the job to check status

		Returns
		-------
		status: str
				Status of the job
		'''
		result = subprocess.run(['squeue', '-u', os.getenv('USER'), '-n', job_name], capture_output=True, text=True)
		if len(result.stdout.splitlines()) < 2:
			status = 'ENDED'
		else:
			current_status = result.stdout.splitlines()[1].split()[4]
			if current_status == 'R':
				status = 'RUNNING'
			elif current_status == 'PD':
				status = 'PENDING'
		
		return status
	
	def tisa_template(self,interfaces:list,**kwargs)-> str:
		'''
		Template for TISA input file
		'''
		seed = kwargs.get('seed',self.seed)
		diff_between_interfaces = np.diff(interfaces) if len(interfaces) > 2 else 0.001 * np.ones(len(interfaces))
		section_names 		= ['SYSTEM CONFIGURATION','PATHS','PARAMETER SPACE','INTERFACES BOUNDARIES','OUTPUT']
		section_line 		= '---------------'
		system_config 		= {'Temperature': self.temperature,
							'Atom_number': 7960,
							'Seed': seed,
							'Timestep': 0.001,
							'Units': 'ns',
							'Retis_Cycle': 1000,
							'Uncertainty': 'bootstrap'}
		paths_dir 			= {'ProcessAB': './ProcessFiles',
							'Figures': '.'}
		parameter_space 	= {'Start': round(0, 3),
							'End': self.format_value(interfaces[-1] + diff_between_interfaces[-1]),
							'N_inter': 300}
		interfaces_bound 	= {'B_A': self.read_input['limit_A'],
							'B_Bl': interfaces[-1],# + 0.05,
							'Interfaces_ab': interfaces}
		output_dir 			= {'PlotType': 'Marker','OutFiles': 'Yes'}
		with open(self.OutPath/'tisa.in','w') as f:
			for sn in section_names:
				f.write(f'{sn}\n')
				f.write(f'{section_line}\n')
				if sn == 'SYSTEM CONFIGURATION':
					for key,value in system_config.items():
						f.write(f'{key:13} = {value}\n')
				elif sn == 'PATHS':
					for key,value in paths_dir.items():
						f.write(f'{key:13} = {value}\n')
				elif sn == 'PARAMETER SPACE':
					for key,value in parameter_space.items():
						f.write(f'{key:13} = {value}\n')
				elif sn == 'INTERFACES BOUNDARIES':
					for key,value in interfaces_bound.items():
						f.write(f'{key:13} = {value}\n')
				elif sn == 'OUTPUT':
					for key,value in output_dir.items():
						f.write(f'{key:13} = {value}\n')
				f.write('\n')
		return
	
	def get_tisa_files(self):
		'''
		Creates the ProcessFiles directory and copies the files with tisa notation names.
		'''
		#? Create ProcessFiles directory 
		path_to_files = self.OutPath / 'ProcessFiles'
		os.mkdir(path_to_files) if not path_to_files.exists() else None
		out_directories = [d for d in self.path.iterdir() if d.is_dir() and d.name.startswith('00')]
		#? Move files to ProcessFiles directory
		for i,dir_i in enumerate(out_directories):
			txt_files 					= [ft for ft in dir_i.iterdir() if '.txt' in ft.name]
			dir_number 					= int(dir_i.name)
			number_of_files_per_type 	= len([i for i in txt_files if 'energy.txt' in i.name])
			for tf in txt_files:
				src_file 		= tf
				if '_00' not in tf.name:
					dst_file = path_to_files / f'{tf.name.split(".txt")[0]}_{dir_number}_00{number_of_files_per_type-1}.txt'
				else:
					restart_number 	= int(tf.name.split('_')[-1])
					dst_file = path_to_files / f'{tf.name.split(".txt")[0]}_{dir_number}_00{restart_number}.txt'
				try:
					shutil.copy(src_file, dst_file)
				except IsADirectoryError:
					print("Source is a file, but destination is a directory.")
				except NotADirectoryError:
					print("Source is a directory but destination is a file.")
				except PermissionError:
					print("Operation not permitted.")
				except OSError as error:
					print(f"Some other error occurred: {error}")
		return
	
	def run_tisa(self,Values_at_interface:bool=False,Direction:str='AB')-> ArrayLike:
		retis      			= reTIS(self.path)
		element 			= 0 if Direction == 'AB' else 1
		parameters  		= retis.main_parameters[element]
		# for i in [1,3]:
		# 	parameters[i] 	= [parameters[i][1]]
		probs_p_ensemble, SeparatedValues 	= retis.interfaz_placement_CProb(*parameters)
		if Values_at_interface:
			return probs_p_ensemble, SeparatedValues
		else:
			return probs_p_ensemble
	
	def test_probability(self,probs_per_ensemble:dict,interfaces:list)-> bool:
		'''
		Parameters
		----------
		probs_per_ensemble: dict
				Each key corresponds to [lambda, crossing probabilities]
		interfaces: list
				List of interfaces used in reTIS

		Returns
		-------
		status: bool
				Status of the crossing probability test
		'''
		probabilities_at_interfaces = []
		if not probs_per_ensemble:
			return False, 0.0
		interfaces_to_test = interfaces[1:-1] if len(interfaces) > 2 else [interfaces[1]]
		for indx,ii in enumerate(interfaces_to_test):
			index_interface = min(range(len(probs_per_ensemble[indx][0])), key=lambda x: abs(probs_per_ensemble[indx][0][x] - ii))
			probabilities_at_interfaces.append(probs_per_ensemble[indx][1][index_interface])
		P_cross = probabilities_at_interfaces[-1]
		
		if abs(P_cross - self.Ptarget_interface) <= self.treshold * self.Ptarget_interface:
			return True, P_cross
		else:
			return False, P_cross
	
	def delete_retis_files(self):
		out_directories = [d for d in self.path.iterdir() if d.is_dir() and d.name.startswith('00')]
		#? Remove old reTIS files to avoid running errors
		files_to_delete = ['pyretis.log','pyretis.restart','out.rst']
		for fd in files_to_delete:
			try:
				os.remove(self.path / fd)
			except FileNotFoundError:
				pass
		for i,dir_i in enumerate(out_directories):
			shutil.rmtree(dir_i)
	
	def check_existing_interfaces(self,log_file)-> list:
		'''
		Checks if there are existing interfaces in the output directory

		Returns
		-------
		interfaces: list
				List of existing interfaces
		'''
		if (self.OutPath/'interfaces.log').exists():
			inter_log_df 		= pd.read_csv(self.OutPath/'interfaces.log',delim_whitespace=True,header=0)
			inter_log_df_acc 	= inter_log_df[inter_log_df['Status'] == 'ACC']
			inter_log_df_rej 	= inter_log_df[inter_log_df['Status'] == 'REJ']
			if inter_log_df_acc.empty:
				# print(f'P_target: {self.Ptarget_interface:.4f}')
				if inter_log_df_rej.empty:
					interfaces_last_retis = self.get_interfaces_from_last_retis_run(log_file)
					if len(interfaces_last_retis) == 0:
						print('No previous interfaces found. Starting from limit_A')
						if 'first_interface' in self.read_input:
							difference	= self.read_input['first_interface']+ 0.02 - self.read_input['limit_A']
							interfaces 	= [self.read_input['limit_A'],self.read_input['first_interface']+ 0.02,self.format_value(self.read_input['first_interface'] + difference)]
						else:
							interfaces 	= [self.read_input['limit_A'],self.read_input['limit_A'] + 0.02,self.read_input['limit_A'] + 0.04]
					else:	
						interfaces = interfaces_last_retis
				else:
					print(f'Last run was REJECTED with P_cross = {inter_log_df_rej["P_cross"].values[-1]:.4f}')
					last_interfaz_rejected 	= inter_log_df_rej['Interface'].values[-1]
					retis_interfaces   		= self.get_interfaces_from_retis_input()
					if last_interfaz_rejected not in retis_interfaces:
						print('Last rejected interface not in last reTIS run. Missing last placement test.')
						interfaces_last_retis = self.get_interfaces_from_last_retis_run(log_file)
						if len(interfaces_last_retis) != 0:
							return interfaces_last_retis
						else:
							if 'first_interface' in self.read_input:
								difference	= self.read_input['first_interface']+ 0.02 - self.read_input['limit_A']
								interfaces 	= [self.read_input['limit_A'],self.read_input['first_interface']+ 0.02,self.format_value(self.read_input['first_interface'] + difference)]
							else:
								interfaces 	= [self.read_input['limit_A'],self.read_input['limit_A'] + 0.02,self.read_input['limit_A'] + 0.04]
					else:
						if inter_log_df_rej['P_cross'].values[-1] < self.Ptarget_interface:
							print(f'P_cross < P_target ---> Adjusting interface downwards')
							new_interface = inter_log_df_rej['Interface'].values[-1] - 0.002
						else:
							print(f'P_cross > P_target ---> Adjusting interface upwards')
							new_interface = inter_log_df_rej['Interface'].values[-1] + 0.002
						interfaces 		= [self.read_input['limit_A'],self.format_value(new_interface)]
			else:
				interfaces 			= [self.read_input['limit_A']] + inter_log_df_acc['Interface'].tolist()
				if len(interfaces) > 2:
					interfaces.append(self.format_value(interfaces[-1] + self.diff_between_interfaces(interfaces[-2],interfaces[-1])))
			if len(interfaces) == 2:
				difference		= interfaces[1] - interfaces[0]
				interfaces.append(self.format_value(interfaces[1] + difference))
		return interfaces
	
	def check_log_file(self)-> bool:
		'''
		Checks if the log file exists in the output directory

		Returns
		-------
		exists: bool
				True if the log file exists, False otherwise
		'''
		if (self.OutPath/'interfaces.log').exists():
			return True
		else:
			return False
	
	def scratch_run(self) -> None:
		'''
		Delete existing log files to start a new run
		'''
		files_to_remove 		= ['Constants.log','interfaces.log','retis.rst','tisa.in','runner.out','idIn.out ']
		directories_to_remove 	= ['ProcessFiles','Figures', 'OutFiles']
		files_with_multiples 	= ['Tisa.log.end','Constants_data.log.end']
		for ftr in files_to_remove:
			if (self.OutPath/ftr).exists():
				os.remove(self.OutPath/ftr)
		for dtr in directories_to_remove:
			if (self.OutPath/dtr).exists() and (self.OutPath/dtr).is_dir():
				shutil.rmtree(self.OutPath/dtr)
		for fwm in files_with_multiples:
			matching_files = list(self.OutPath.glob(fwm.replace('.end','*')))
			for mf in matching_files:
				if mf.exists():
					os.remove(mf)
		return

	def format_value(self,value:float)-> float:
		return round(value, 3)
	
	def diff_between_interfaces(self,val1,val2)-> float:
		return np.abs(val2 - val1)
	
	def find_target_probability(self,probs_per_ensemble:dict,interfaces:list,P_cross:float,**kwargs)-> float:
		'''
		Parameters
		----------
		probs_per_ensemble: dict
				Each key corresponds to [lambda, crossing probabilities]
		interfaces: list
				List of interfaces used in reTIS
		treshold: float
				Treshold to consider the probability close to Ptarget

		Returns
		-------
		lambda_target: float or nan
				Lambda value at target probability or nan if closest value is out of treshold
		'''
		treshold = kwargs.get('treshold',self.treshold)
		lambdas_at_target_value = []
		interface_elements 		= interfaces[:1] if len(interfaces) < 3 else interfaces[1:-1]
		for indx,ii in enumerate(interface_elements):
			#? Find where is the test interface and the closest value of lambda to the target probability 
			dl_interfaces 		= np.diff(probs_per_ensemble[indx][0])
			index_test_interface = min(range(len(probs_per_ensemble[indx][0])), key=lambda x: abs(probs_per_ensemble[indx][0][x] - interfaces[indx+1]))
			index_interface 	= min(range(len(probs_per_ensemble[indx][0])), key=lambda x: abs(probs_per_ensemble[indx][1][x] - self.Ptarget_interface))
			selected_prob 		= probs_per_ensemble[indx][1][index_interface]
			#? In a range of [-10,10] around the index of the test interface, find if any P_cross values are withing treshold
			surrounding_p_cros 			= np.array(probs_per_ensemble[indx][1][index_test_interface-10:index_test_interface+10])
			mask 						= np.abs(surrounding_p_cros - self.Ptarget_interface) <= treshold * self.Ptarget_interface
			surrounding_p_cros[~mask] 	= 0
			closest_non_zero_index 		= None
			non_zero_indices 			= np.nonzero(surrounding_p_cros)[0]
			if non_zero_indices.size > 0:
				distance_to_lambda_test = np.abs(non_zero_indices - 10)
				closest_nonzero_index 	= np.argmin(distance_to_lambda_test)
				closest_element_index 	= non_zero_indices[closest_nonzero_index] - 10 + index_test_interface
				valid_lambda_closest 	= probs_per_ensemble[indx][0][closest_element_index]
				lambdas_at_target_value.append(valid_lambda_closest)
				second_closest = float('nan')
				# print(f'lambda: {valid_lambda_closest:.4f} with P_cross = {probs_per_ensemble[indx][1][closest_element_index]:.4f} is within treshold')
			else:
				if abs(selected_prob - self.Ptarget_interface) <= treshold * self.Ptarget_interface:
					# print(f'lambda: {probs_per_ensemble[indx][0][index_interface]:.4f} with P_cross = {selected_prob:.4f} is within treshold')
					lambdas_at_target_value.append(probs_per_ensemble[indx][0][index_interface])
					second_closest = float('nan')
				else:
					second_closest = probs_per_ensemble[indx][0][index_interface]
					lambdas_at_target_value.append(float('nan'))
					# print(f'lambda: {probs_per_ensemble[indx][0][index_interface]:.4f} with P_cross = {selected_prob:.4f} is out of treshold')
					# print(f'second closest lambda: {second_closest:.4f}')
		lambda_target 			= lambdas_at_target_value[-1]

		return lambda_target, second_closest
	
	def get_interfaces_from_retis_input(self)-> list:
		'''
		Reads the interfaces from the last reTIS input file

		Returns
		-------
		interfaces: list
				List of interfaces
		'''
		retis_input_file = self.OutPath / 'retis.rst'
		if not retis_input_file.exists():
			return []
		lines_input 	 = open(retis_input_file,'r').readlines()
		interfaces		 = []
		for nl,line in enumerate(lines_input):
			if 'interfaces' in line.lower():
				interfaces = line.split('=')[-1].strip()
				interfaces = interfaces.strip('[]').split(',')
				interfaces = [float(i) for i in interfaces]
		
		return interfaces
	
	def get_interfaces_from_last_retis_run(self,log_file)-> float:
		
		retis_input_file = self.OutPath / 'retis.rst'
		if not retis_input_file.exists():
			print('No previous reTIS files found. Starting from limit_A')
			return []
		#..................................... 
		interfaces = self.get_interfaces_from_retis_input()
		#* Check if there are existing reTIS files .....................................................
		out_directories = [d for d in self.path.iterdir() if d.is_dir() and d.name.startswith('00')]
		if not out_directories:
			print('No previous reTIS files found. Starting from limit_A')
			return []
		#* Read the results and calculate P_cross with TISa ............................................
		self.get_tisa_files() 						#task: get the pyRETIS files needed for TISa
		self.delete_retis_files() 					#task: remove old pyRETIS files to avoid future running errors 
		self.tisa_template(interfaces=interfaces) 	#task: create TISa input file
		probs_p_ensemble 		= self.run_tisa()
		if not probs_p_ensemble:
			print("Zero accepted paths found with TISa.")
			print("Rejecting last interface")
			prob_accepted 	= False
			P_cross 		= 0.0
		else:
			prob_accepted, P_cross 	= self.test_probability(probs_per_ensemble=probs_p_ensemble, interfaces=interfaces)
		#* Check if P_cross is close to Ptarget ....................................................
		if prob_accepted:
			status = 'ACC'
			log_file.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); log_file.flush()
			interfaces.append(self.format_value(interfaces[-1] + 0.01))
		else:
			status = 'REJ'
			log_file.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); log_file.flush()
			#* Adjust interfaces and rerun reTIS .........................................................
			try:
				lambda_test = self.find_target_probability(probs_per_ensemble=probs_p_ensemble, interfaces=interfaces)
			except Exception as e:
				print(f'Error finding target probability: {e}')
				lambda_test = float('nan')
				print(f'\n')
			if not math.isnan(lambda_test):
				new_interface = lambda_test
			else:
				if P_cross < self.Ptarget_interface:
					new_interface = interfaces[-2] - 0.002
				else:
					new_interface = interfaces[-2] + 0.002
			interfaces[-2] = self.format_value(new_interface)
			interfaces[-1] = self.format_value(interfaces[-2] + self.diff_between_interfaces(interfaces[-3],interfaces[-2]))
		return interfaces
	
	def get_interpolation(self,probs_at_interface:list,method:str='fixed_n',target_p_lambda:float=0.5) -> callable:
		'''
		Parameters
		----------
		probs_at_interface: list
				List of crossing probabilities at each interface (from lambda_0 to lambda_n-1)

		Returns
		-------
		interpolation_function: callable
				Interpolation function for crossing probabilities
		'''
		interfaces 				= self.retis_interfaces
		n_interfaces 			= len(interfaces)
		probabilities 			= probs_at_interface
		p_b_lambda_1			= np.prod(probabilities)
		#? Get function f(lambda_i) 
		log_probabilities 		= np.log(probabilities)
		f_of_lambda 			= self.get_f_of_lambda(probs_at_interface=log_probabilities)
		#? Create interpolation function and get values for a range of lambda values 
		interpolation_function 	= interp1d(interfaces[1:], f_of_lambda, kind='linear', fill_value='extrapolate')
		lambdas_range 			= np.linspace(interfaces[0], interfaces[-1], 500)
		f_complete 				= interpolation_function(lambdas_range)
		if method == 'fixed_n':
			target_p_lambda_lambdai	= ((p_b_lambda_1)**(1/n_interfaces))** np.ones_like(interfaces)
			#? For target P(lambda|lambda_i), find the corresponding lambda value using the interpolation function
			f_values_target_prob 	= self.get_f_of_lambda(probs_at_interface=target_p_lambda_lambdai)
			lambda_vals_target_prob = lambdas_range[np.abs(f_complete - f_values_target_prob[:, None]).argmin(axis=1)]
			lambda_vals_target_prob = interfaces[:2] + list(lambda_vals_target_prob[2:-1]) + [interfaces[-1]]
		if method == 'optimal_n':
			n_optimal 				= math.ceil(np.log(p_b_lambda_1)/np.log(target_p_lambda))
			target_p_lambda_lambdai	= ((p_b_lambda_1)**(1/n_optimal))** np.ones(n_optimal)
			f_values_target_prob 	= self.get_f_of_lambda(probs_at_interface=target_p_lambda_lambdai)
			lambda_vals_target_prob = lambdas_range[np.abs(f_complete - f_values_target_prob[:, None]).argmin(axis=1)]

		return f_of_lambda, interpolation_function, lambda_vals_target_prob,f_values_target_prob

	def get_f_of_lambda(self,probs_at_interface:list) -> list:
		'''
		Parameters
		----------
		probs_at_interface: list
				List of crossing probabilities at each interface (from lambda_0 to lambda_n-1)

		Returns
		-------
		f_of_lambda: list
				List of f(lambda_i) values for each interface
		'''
		sum_all_probs 			= np.sum(probs_at_interface)
		f_of_lambda 			= [np.sum(probs_at_interface[:i+1])/sum_all_probs for i in range(len(probs_at_interface))]
		
		return np.array(f_of_lambda)

	def run(self,scratch:bool=False) -> None:
		'''
		Main method to run the interfaz placement
		'''
		if scratch:
			self.scratch_run()
		#* Calculate the ideal interfaz placement ......................................................
		restart_run = self.check_log_file() 			#task: check if log file exists to restart the run
		if restart_run:
			print('Restarting run')
			interfaz_log 	= open(self.OutPath/'interfaces.log','a')
			interfaces 		= self.check_existing_interfaces(log_file=interfaz_log)
		else:
			print('New run')
			interfaz_log 	= open(self.OutPath/'interfaces.log','w')
			interfaz_log.write('Interface  P_cross  Status\n'); interfaz_log.flush()
			if 'first_interface' in self.read_input:
				difference	= self.read_input['first_interface'] - self.read_input['limit_A']
				interfaces 	= [self.read_input['limit_A'],self.read_input['first_interface'],self.format_value(self.read_input['first_interface'] + difference)]
			else:
				interfaces 	= [self.read_input['limit_A'],self.read_input['limit_A'] + 0.01,self.read_input['limit_A'] + 0.02]
		#* Create input file for reTIS and jobscript ...................................................
		while len(interfaces) < 10:
			self.retis_template(interfaces=interfaces,load_method='load',extra_files=self.read_input.get('extra_files',None))
			self.job_template(num_processors=self.read_input.get('num_processors',48),
							nodes=self.read_input.get('nodes',1),
							run_time=self.read_input.get('run_time',72),
							mail_user=self.read_input.get('mail_user',None),
							job_name=self.job_name)
			#* Send job to the queue .......................................................................
			subprocess.run(['sbatch','job_retis_interfaces'])
			while self.get_status(self.job_name) != 'ENDED':
				time.sleep(20)
			#* Read the results and calculate P_cross with TISa ............................................
			self.get_tisa_files() 						#task: get the pyRETIS files needed for TISa
			self.delete_retis_files() 					#task: remove old pyRETIS files to avoid future running errors 
			self.tisa_template(interfaces=interfaces) 	#task: create TISa input file
			probs_p_ensemble 		= self.run_tisa()
			if not probs_p_ensemble:
				print("Zero accepted paths found with TISa.")
				print("Rejecting last interface")
				prob_accepted 	= False
				P_cross 		= 0.0
			else:
				prob_accepted, P_cross 	= self.test_probability(probs_per_ensemble=probs_p_ensemble, interfaces=interfaces)
			#* Check if P_cross is close to Ptarget ....................................................
			if prob_accepted:
				status = 'ACC'
				interfaz_log.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); interfaz_log.flush()
				interfaces.append(self.format_value(interfaces[-1] + 0.01))
			else:
				status = 'REJ'
				interfaz_log.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); interfaz_log.flush()
				#* Adjust interfaces and rerun reTIS .........................................................
				while not prob_accepted:
					try:
						lambda_test = self.find_target_probability(probs_per_ensemble=probs_p_ensemble, interfaces=interfaces)
					except Exception as e:
						print(f'Error finding target probability: {e}')
						lambda_test = float('nan')
						print(f'\n')
					if not math.isnan(lambda_test):
						new_interface = lambda_test
					else:
						if P_cross < self.Ptarget_interface:
							new_interface = interfaces[-2] - 0.002
						else:
							new_interface = interfaces[-2] + 0.002
					interfaces[-2] = self.format_value(new_interface)
					interfaces[-1] = self.format_value(interfaces[-2] + self.diff_between_interfaces(interfaces[-3],interfaces[-2]))
					self.retis_template(interfaces=interfaces,load_method='load',extra_files=self.read_input.get('extra_files',None))
					self.job_template(num_processors=self.read_input.get('num_processors',48),
									nodes=self.read_input.get('nodes',1),
									run_time=self.read_input.get('run_time',72),
									mail_user=self.read_input.get('mail_user',None),
									job_name=self.job_name)
					#* Send job to the queue ...................................................................
					subprocess.run(['sbatch','job_retis_interfaces'])
					while self.get_status(self.job_name) != 'ENDED':
						time.sleep(60)
					#* Read the results and calculate P_cross with TISa ........................................
					self.get_tisa_files()
					self.delete_retis_files()
					self.tisa_template(interfaces=interfaces)
					probs_p_ensemble 		= self.run_tisa()
					if not probs_p_ensemble:
						print("Zero accepted paths found with TISa.")
						print("Rejecting last interface")
						prob_accepted 	= False
						P_cross 		= 0.0
					else:
						prob_accepted, P_cross 	= self.test_probability(probs_per_ensemble= probs_p_ensemble,interfaces = interfaces)
					#* Check again if P_cross is close to Ptarget ..................................................
					if prob_accepted:
						status = 'ACC'
						interfaz_log.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); interfaz_log.flush()
						interfaces.append(interfaces[-1] + 0.01)
					else:
						status = 'REJ'
						interfaz_log.write(f'{interfaces[-2]:9.5f} {P_cross:7.3f}    {status:3}\n'); interfaz_log.flush()
		interfaz_log.write('\nIdeal interfaz placement completed.\n')
		interfaz_log.write(f'interfaces: {interfaces}\n')
		interfaz_log.close()
		
		return




