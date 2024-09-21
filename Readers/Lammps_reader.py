from numba 		 import jit
from numba.typed import List
import numpy  as np
import pandas as pd

class Dump_reader:

	class_name = 'Dump_reader'
	counter = 0
	
	def __init__(self, dump_file):
		self.dump_file = dump_file
		self.dump = self.read_dump()
		self.atom_num = self.get_atom_num()
		self.timesteps, self.tlines, self.step_number = self.get_timesteps(self.dump)
		self.box = self.get_box()
		
	def read_dump(self):
		with open(self.dump_file, 'r') as file:
			data = file.readlines()
		file.close()
		return data

	def get_atom_num(self):
		return int(self.dump[3])
	
	@staticmethod
	def get_timesteps(dump):
		dump = List(dump)
		@jit(nopython=True, fastmath=True)
		def f(dump):
			timesteps, tlines = [], []
			for nl, line in enumerate(dump):
				if line.startswith("ITEM: TIMESTEP"):
					timesteps.append(dump[nl+1])
					tlines.append(nl)
			return timesteps, tlines, len(timesteps)
		t, tl, n = f(dump)
		return np.array(t).astype(int), tl, n
	
	def get_box(self):
		xlo_bound_i = float(self.dump[5].split()[0])
		xhi_bound_i = float(self.dump[5].split()[1])
		#. ------------------------------------------------------
		ylo_bound_i = float(self.dump[6].split()[0])
		yhi_bound_i = float(self.dump[6].split()[1])
		#. ------------------------------------------------------
		zlo_bound_i = float(self.dump[7].split()[0])
		zhi_bound_i = float(self.dump[7].split()[1])
		#. ------------------------------------------------------
		xy_i = float(self.dump[5].split()[2])
		xz_i = float(self.dump[6].split()[2])
		yz_i = float(self.dump[7].split()[2])
		#? Correct the box size
		xlo_i =xlo_bound_i - min(0.0, xy_i, xz_i, xy_i + xz_i)
		xhi_i =xhi_bound_i - max(0.0, xy_i, xz_i, xy_i + xz_i)
		#. ------------------------------------------------------
		ylo_i =ylo_bound_i - min(0.0, yz_i)
		yhi_i =yhi_bound_i - max(0.0, yz_i)
		#. ------------------------------------------------------
		zlo_i =zlo_bound_i
		zhi_i =zhi_bound_i
		#? Box size
		xlo =xlo_i
		xhi =xhi_i
		#. ------------------------------------------------------
		ylo = ylo_i
		yhi = yhi_i
		#. ------------------------------------------------------
		zlo = zlo_i
		zhi = zhi_i
		#. ------------------------------------------------------
		xy = xy_i
		xz = xz_i
		yz = yz_i
		#. ------------------------------------------------------
		lx = xhi - xlo
		ly = yhi - ylo
		lz = zhi - zlo

		return {'xlo':xlo,'xhi':xhi,'ylo':ylo,'yhi':yhi,'zlo':zlo,'zhi':zhi,'xy':xy,'xz':xz,'yz':yz,'lx':lx,'ly':ly,'lz':lz}
	
	def get_Frame(self,Frame):
		File = self.dump
		natoms = self.atom_num
		Frame_pd = pd.DataFrame({'id':[],'x':[],'y':[],'z':[]})
		box_frame = {}
		for nl, line in enumerate(File):
			if line.split()[0] == str(Frame) and File[nl-1].startswith("ITEM"):
				xlo_bound_i = float(File[nl+4].split()[0])
				xhi_bound_i = float(File[nl+4].split()[1])
				#. ------------------------------------------------------ 
				ylo_bound_i = float(File[nl+5].split()[0])
				yhi_bound_i = float(File[nl+5].split()[1])
				#. ------------------------------------------------------ 
				zlo_bound_i = float(File[nl+6].split()[0])
				zhi_bound_i = float(File[nl+6].split()[1])
				#. ------------------------------------------------------ 
				xy_i = float(File[nl+4].split()[2])
				xz_i = float(File[nl+5].split()[2])
				yz_i = float(File[nl+6].split()[2])
				#? Correct the box size
				xlo_i =xlo_bound_i - min(0.0, xy_i, xz_i, xy_i + xz_i)
				xhi_i =xhi_bound_i - max(0.0, xy_i, xz_i, xy_i + xz_i)
				#. ------------------------------------------------------ 
				ylo_i =ylo_bound_i - min(0.0, yz_i)
				yhi_i =yhi_bound_i - max(0.0, yz_i)
				#. ------------------------------------------------------ 
				zlo_i =zlo_bound_i
				zhi_i =zhi_bound_i
				#? Box size
				box_frame['xlo'] = xlo_i
				box_frame['xhi'] = xhi_i
				#. ------------------------------------------------------ 
				box_frame['ylo'] = ylo_i
				box_frame['yhi'] = yhi_i
				#. ------------------------------------------------------ 
				box_frame['zlo'] = zlo_i
				box_frame['zhi'] = zhi_i
				#. ------------------------------------------------------ 
				box_frame['xy'] = xy_i
				box_frame['xz'] = xz_i
				box_frame['yz'] = yz_i
				#. ------------------------------------------------------ 
				box_frame['lx'] = xhi_i - xlo_i
				box_frame['ly'] = yhi_i - ylo_i
				box_frame['lz'] = zhi_i - zlo_i
				#. ------------------------------------------------------ 
				i = 0
				# for line_val in range(nl+8,nl+8+natoms-1):
				while  nl+8+i < len(File) and not File[nl+8+i].startswith("ITEM"):
					line = File[nl+8+i].split()[:4]
					Frame_pd = Frame_pd.append({'id':int(float(line[0])),'x':float(line[1]),'y':float(line[2]),'z':float(line[3])},ignore_index=True)
					i += 1
		return Frame_pd, box_frame
	
	def get_Frame_complete(self,Frame):
		File = self.dump
		natoms = self.atom_num
		Frame_pd = pd.DataFrame({key:[] for key in File[8].split()[2:]})
		box_frame = {}
		for nl, line in enumerate(File):
			if line.split()[0] == str(Frame) and File[nl-1].startswith("ITEM"):
				xlo_bound_i = float(File[nl+4].split()[0])
				xhi_bound_i = float(File[nl+4].split()[1])
				#. ------------------------------------------------------ 
				ylo_bound_i = float(File[nl+5].split()[0])
				yhi_bound_i = float(File[nl+5].split()[1])
				#. ------------------------------------------------------ 
				zlo_bound_i = float(File[nl+6].split()[0])
				zhi_bound_i = float(File[nl+6].split()[1])
				#. ------------------------------------------------------ 
				xy_i = float(File[nl+4].split()[2])
				xz_i = float(File[nl+5].split()[2])
				yz_i = float(File[nl+6].split()[2])
				#? Correct the box size
				xlo_i =xlo_bound_i - min(0.0, xy_i, xz_i, xy_i + xz_i)
				xhi_i =xhi_bound_i - max(0.0, xy_i, xz_i, xy_i + xz_i)
				#. ------------------------------------------------------ 
				ylo_i =ylo_bound_i - min(0.0, yz_i)
				yhi_i =yhi_bound_i - max(0.0, yz_i)
				#. ------------------------------------------------------ 
				zlo_i =zlo_bound_i
				zhi_i =zhi_bound_i
				#? Box size
				box_frame['xlo'] = xlo_i
				box_frame['xhi'] = xhi_i
				#. ------------------------------------------------------ 
				box_frame['ylo'] = ylo_i
				box_frame['yhi'] = yhi_i
				#. ------------------------------------------------------ 
				box_frame['zlo'] = zlo_i
				box_frame['zhi'] = zhi_i
				#. ------------------------------------------------------ 
				box_frame['xy'] = xy_i
				box_frame['xz'] = xz_i
				box_frame['yz'] = yz_i
				#. ------------------------------------------------------ 
				box_frame['lx'] = xhi_i - xlo_i
				box_frame['ly'] = yhi_i - ylo_i
				box_frame['lz'] = zhi_i - zlo_i
				#. ------------------------------------------------------ 
				i = 0
				# for line_val in range(nl+8,nl+8+natoms-1):
				while  nl+8+i < len(File) and not File[nl+8+i].startswith("ITEM"):
					line = File[nl+8+i].split()
					Frame_pd = Frame_pd.append({key: int(float(line[0])) if key == 'id' else float(line_val) for key, line_val in zip(Frame_pd.columns, line)}, ignore_index=True)
					i += 1
				# Frame_pd = Frame_pd.astype({'id': int})
		return Frame_pd, box_frame
	
	def get_Frame_complete_index(self,Lindex):
		File = self.dump
		natoms = self.atom_num
		Frame_pd = pd.DataFrame({key:[] for key in File[8].split()[2:]})
		box_frame = {}

		frame_line = Lindex
		xlo_bound_i = float(File[Lindex+5].split()[0])
		xhi_bound_i = float(File[Lindex+5].split()[1])
		#. ------------------------------------------------------ 
		ylo_bound_i = float(File[Lindex+6].split()[0])
		yhi_bound_i = float(File[Lindex+6].split()[1])
		#. ------------------------------------------------------ 
		zlo_bound_i = float(File[Lindex+7].split()[0])
		zhi_bound_i = float(File[Lindex+7].split()[1])
		#. ------------------------------------------------------ 
		xy_i = float(File[Lindex+5].split()[2])
		xz_i = float(File[Lindex+6].split()[2])
		yz_i = float(File[Lindex+7].split()[2])
		#? Correct the box size
		xlo_i =xlo_bound_i - min(0.0, xy_i, xz_i, xy_i + xz_i)
		xhi_i =xhi_bound_i - max(0.0, xy_i, xz_i, xy_i + xz_i)
		#. ------------------------------------------------------ 
		ylo_i =ylo_bound_i - min(0.0, yz_i)
		yhi_i =yhi_bound_i - max(0.0, yz_i)
		#. ------------------------------------------------------ 
		zlo_i =zlo_bound_i
		zhi_i =zhi_bound_i
		#? Box size
		box_frame['xlo'] = xlo_i
		box_frame['xhi'] = xhi_i
		#. ------------------------------------------------------ 
		box_frame['ylo'] = ylo_i
		box_frame['yhi'] = yhi_i
		#. ------------------------------------------------------ 
		box_frame['zlo'] = zlo_i
		box_frame['zhi'] = zhi_i
		#. ------------------------------------------------------ 
		box_frame['xy'] = xy_i
		box_frame['xz'] = xz_i
		box_frame['yz'] = yz_i
		#. ------------------------------------------------------ 
		box_frame['lx'] = xhi_i - xlo_i
		box_frame['ly'] = yhi_i - ylo_i
		box_frame['lz'] = zhi_i - zlo_i
		#. ------------------------------------------------------ 
		i = 0
		while  nl+9+i < len(File) and not File[nl+9+i].startswith("ITEM"):
			line = File[nl+9+i].split()
			Frame_pd = Frame_pd.append({key: int(float(line[0])) if key == 'id' else float(line_val) for key, line_val in zip(Frame_pd.columns, line)}, ignore_index=True)
			i += 1

		return Frame_pd, box_frame


