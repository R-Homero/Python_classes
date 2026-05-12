import 	warnings
import 	pathlib
import 	sys
warnings.filterwarnings('ignore', message='.*OVITO.*PyPI')
from   	ovito.modifiers 				import 	*
from   	ovito.pipeline  				import 	*
from 	numpy.typing 					import 	ArrayLike
from   	ovito.data 						import 	*
from   	ovito.vis 						import 	*
from   	ovito.io 						import 	*
import 	pandas 							as 		pd
import 	numpy 							as 		np

current_path = pathlib.Path(__file__).parent.resolve()
class Modifiers:
	"""
	Modifiers class to handle LAMMPS dump files using OVITO tools.
	"""
	
	def __init__(self, path,**kwargs):
		self.path 		= path
		self.out_path 	= kwargs.get('out_path', self.path)
	
	def get_cluster_analysis(self,reference_config,**kwargs):
		cutoff 													= kwargs.get('cutoff', 10)
		prints 													= kwargs.get('prints', False)
		#? Reference configuration
		pipeline 												= import_file(reference_config)
		#. ______________________________________________________________________________________________________________________ 
		#? Cluster analysis modifier to pipeline
		cl_a 													= ClusterAnalysisModifier( 
			cutoff 												= cutoff,
			sort_by_size 										= True,
			only_selected 										= False,
			compute_com 										= True,
			compute_gyration 									= True,
			)
		#? Select atom type
		atom_select 											= SelectTypeModifier(
			property 											= 'Particle Type', 
			types 												= {1}
			) 
		#? Delete selected atoms
		delete_atoms 											= DeleteSelectedModifier() 
		#. ______________________________________________________________________________________________________________________ 
		pipeline.modifiers.append(atom_select)
		pipeline.modifiers.append(delete_atoms)
		pipeline.modifiers.append(cl_a)
		#. ______________________________________________________________________________________________________________________ 
		data 													= pipeline.compute()
		#. ______________________________________________________________________________________________________________________ 
		#? Number of atoms/frames
		num_atoms 	   											= data.particles.count
		num_frames	   											= pipeline.source.num_frames
		#. ______________________________________________________________________________________________________________________ 
		#? Extract the clusters information
		if prints:
			print(f"Number of atoms:  {num_atoms}")
			print(f"Number of frames: {num_frames}")
			print('\n')
			print('Frame | Cluster # | Lsize |  LGyro ')
			print('------+-----------+-------+--------')
		max_radii, sizes										= [], []
		for frame_i in range(num_frames):
			data_i 												= pipeline.compute(frame_i)
			largest_cluster_size 								= data_i.attributes['ClusterAnalysis.largest_size']
			gyro_radii 											= data_i.tables['clusters']['Radius of Gyration'][...]
			center_of_mass 										= data_i.tables['clusters']['Center of Mass'][...]
			cluster_sizes 										= data_i.tables['clusters']['Cluster Size'][...]
			df_i 												= pd.DataFrame({'Size': cluster_sizes, 'Gyro': gyro_radii, 'COMx': center_of_mass[:,0],
																				'COMy': center_of_mass[:,1], 'COMz': center_of_mass[:,2]})
			df_i												= df_i[df_i['Size'] != 1]
			number_of_clusters 									= df_i.shape[0]
			max_radii.append(df_i['Gyro'][0])
			sizes.append(largest_cluster_size)
			if prints:
				print(f"  {frame_i}   |     {number_of_clusters}    |   {largest_cluster_size}  | {df_i['Gyro'][0]:.3f}")
		if prints:
			print('------+-----------+-------+--------')
		#. ______________________________________________________________________________________________________________________ 
		if len(max_radii) ==1:
			max_radii 											= max_radii[0]
			sizes 												= sizes[0]

		return max_radii, sizes, number_of_clusters
			
	def write_file_Canalysis(self,positions:ArrayLike,box:ArrayLike,atom_types:ArrayLike,**kwargs):
		indx_file 								= kwargs.get('indx_file',0)
		if indx_file == 0:
			f_name 								= kwargs.get('file_name', 'system_test.data')
		else:
			f_name 								= 'system_test_' + indx_file + '.data'
		fout 									= open(self.path / (f_name), 'w')
		#* ---- Shape the data and add atomic types 
		positions								= np.hstack((positions, atom_types.reshape(-1, 1)))
		timestep_info_df 						= pd.DataFrame(positions,columns=['x','y','z','type'])
		timestep_info_df['id'] 					= timestep_info_df.index + 1
		timestep_info_df 						= timestep_info_df[['id','type', 'x', 'y', 'z']]
		ibox_df                             	= pd.DataFrame(box.reshape(3,3), columns=['lo_in','hi_in','tilt_in'])
		#*  ---- Write positions to file
		fout.write("ITEM: TIMESTEP\n")
		fout.write('0\n')
		fout.write("ITEM: NUMBER OF ATOMS\n")
		fout.write(str(len(positions))+"\n")
		fout.write("ITEM: BOX BOUNDS xy xz yz pp pp pp\n")
		fout.write(ibox_df.to_string(header=False, index=False))
		fout.write('\n')
		fout.write('ITEM: ATOMS ' + ' '.join(timestep_info_df.columns) + '\n')
		fout.write(timestep_info_df.to_string(header=False, index=False))
		fout.write('\n')
		fout.close()

		return

	def get_rdf(self,atomic_config,**kwargs):
		analysis_file 		= kwargs.get('analysis_file', 'vacancy_analysis.txt') 
		write_file_rdf 		= kwargs.get('write_file_data', False)
		partial 			= kwargs.get('partial', False)
		bins 				= kwargs.get('bins', 200)
		cutoff 				= kwargs.get('cutoff', 7.619475047534443)
		delete_solute 		= kwargs.get('delete_solute', False)
		delete_main_element = kwargs.get('delete_main_element', False)
		#? Reference configuration
		pipeline 			= import_file(atomic_config)
		if delete_solute: 
			type_to_delete 	= 2
		else:
			type_to_delete 	= 1
		#. ______________________________________________________________________________________________________________________ 
		#? Coordination analysis modifier to pipeline
		c_analysis = CoordinationAnalysisModifier(
			cutoff 			= cutoff,
			number_of_bins 	= bins,
			partial 		= partial,
			)
		#? Select atom type
		atom_select 		= SelectTypeModifier(
			property 		= 'Particle Type', 
			types 			= {type_to_delete}
			) 
		#? Delete selected atoms
		delete_atoms 		= DeleteSelectedModifier() 
		#. ______________________________________________________________________________________________________________________ 
		if delete_main_element or delete_solute:
			pipeline.modifiers.append(atom_select)
			pipeline.modifiers.append(delete_atoms)
		pipeline.modifiers.append(c_analysis)
		#. ______________________________________________________________________________________________________________________ 
		data 				= pipeline.compute()
		#. ______________________________________________________________________________________________________________________ 
		#? Extract the defect counts
		rdf 				= data.tables['coordination-rdf'].xy()
		coordination_nums 	= data.particles['Coordination'][...]
		#. ______________________________________________________________________________________________________________________ 
		if partial:
			rdf_table 						= data.tables['coordination-rdf']
			rdf_names 						= [name for name in rdf_table.y.component_names]
			for component, name in enumerate(rdf_names):
				if '1' in name:
					rdf_names[component] 	= name.replace('1','Mg')
		else:
			rdf_names 						= ['Total']
		#. ______________________________________________________________________________________________________________________ 
		#? Save vacancy analysis to file
		if write_file_rdf:
			with open(self.out_path / analysis_file, "w") as f:
				f.write(f"")
				f.write(f"Positions file:  {relaxed_configuration}\n")
				f.close()
			print(f"Analysis results saved to: {self.out_path}/{analysis_file}")
		
		return rdf, rdf_names, coordination_nums

	def write_file_rdf_distance(self, positions, atom_types, masses,box,**kwargs):
		fname = kwargs.get('file_name', 'system_test.data')
		fout = open(self.path / fname, 'w')
		#. Header _____________________________________________________________ 
		fout.write(f"LAMMPS temp file for RDF\n\n")
		fout.write(f"{len(positions)} atoms\n")
		fout.write(f"2 atom types\n\n")
		fout.write(f"{box['xlo']} {box['xhi']} xlo xhi\n")
		fout.write(f"{box['ylo']} {box['yhi']} ylo yhi\n")
		fout.write(f"{box['zlo']} {box['zhi']} zlo zhi\n")
		fout.write("0.0 0.0 0.0 xy xz yz\n\n")
		fout.write("Masses\n\n")
		fout.write(f"1 {masses[0]}\n")
		fout.write(f"2 {masses[1]}\n\n")
		fout.write("Atoms # atomic\n\n")
		#. Positions __________________________________________________________ 
		for i in range(len(positions)):
			fout.write(f"{i+1} {atom_types[i]} {positions[i][0]} {positions[i][1]} {positions[i][2]}\n")
		fout.write("\n")
		#. Velocities _________________________________________________________
		fout.write("Velocities\n\n")
		for i in range(len(positions)):
			fout.write(f"{i+1} 0.0 0.0 0.0\n")
		fout.close()

		return
	
	def get_periodic_distance(self,box,p1,p2):
		total           = 0
		for i, (a, b) in enumerate(zip(p1, p2)):
			delta       = abs(b - a)
			if delta > box[i] - delta:
				delta   = box[i] - delta
			total += delta ** 2
		
		return total ** 0.5

	
