import sys
import subprocess
import numpy 			   as np
import pandas 			   as pd

class Timers:
	'''
	Timer functions
	'''

	def still_time(current_time,**kwargs):
		'''
		Checks if the current time (in min) is less than the maximum time (in min)
		'''
		max_time = kwargs.get('max_time', 72*60)
		if len(current_time.split(':')) == 2:
			hours, minutes = map(int, current_time.split(':'))
			total_minutes = hours * 60 + minutes
		elif len(current_time.split(':')) == 3:
			hours, minutes, seconds = map(int, current_time.split(':'))
			total_minutes = hours * 60 + minutes + seconds/60

		return total_minutes < max_time

	def remaining_time_2(JOB_NAME,**kwargs):
		'''
		Checks if the remaining running time is less than five min.

		Parameters
		----------
		current_time: str
			Current time in the format 'D-HH:MM:SS,'HH:MM' or 'HH:MM:SS'
		max_time: int
			Maximum time in minutes

		Returns
		--------
		T/F: bool
			if the remaining time is less than 5 min
		''' 
		
		max_time = kwargs.get('max_time', 72*60)

		output = subprocess.check_output(['squeue', '--me']).decode('utf-8')
		jobs_running = pd.DataFrame([line.split() for indx,line in enumerate(output.splitlines()) if indx != 0], columns=['ID','PARTITION','NAME','USER','ST','TIME','NODES','NODELIST'])
		smtr_running_time = jobs_running['TIME'][jobs_running['NAME'] == JOB_NAME].values[0]

		if len(smtr_running_time.split(':')) == 2:
			hours, minutes = map(int, smtr_running_time.split(':'))
			total_minutes = hours * 60 + minutes
		elif len(smtr_running_time.split(':')) == 3:
			hours, minutes, seconds = map(int, smtr_running_time.split(':'))
			total_minutes = hours * 60 + minutes + seconds/60

		left_time = max_time - total_minutes

		return 5 > left_time

	def remaining_time(JOB_NAME,**kwargs):
		'''
		Checks if the remaining running time is less than five min.

		Parameters
		----------
		current_time: str
			Current time in the format 'D-HH:MM:SS,'HH:MM' or 'HH:MM:SS'
		max_time: int
			Maximum time in minutes

		Returns
		--------
		T/F: bool
			if the remaining time is less than 5 min
		''' 
    	
		max_time  = kwargs.get('max_time', 72*60)
		#? Get the time of the running job 
		output = subprocess.check_output(['squeue', '--me']).decode('utf-8')
		jobs_running = pd.DataFrame([line.split() for indx,line in enumerate(output.splitlines()) if indx != 0], columns=['ID','PARTITION','NAME','USER','ST','TIME','NODES','NODELIST'])
		smtr_running_time = jobs_running['TIME'][jobs_running['NAME'] == JOB_NAME].values[0]
		#? Split by '-' (if present) to separate days from time
		parts	  = smtr_running_time.split('-')
		days	  = 0
		time_part = smtr_running_time
		#? If there's a day part, update days and time_part accordingly
		if len(parts) == 2:
			days, time_part = int(parts[0]), parts[1]

		if len(time_part.split(':')) == 2:
			minutes, seconds 	= map(int, time_part.split(':'))
			total_minutes 	= minutes + seconds/60
		elif len(time_part.split(':')) == 3:
			hours, minutes, seconds = map(int, time_part.split(':'))
			total_minutes 			= hours * 60 + minutes + seconds/60

		#? Adjust minutes to include days
		total_minutes += days * 24 * 60
		left_time = max_time - total_minutes

		return 5 > left_time
