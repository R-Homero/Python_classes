from scipy.spatial.distance import cdist
from matplotlib             import pyplot as plt
from lammps 				import lammps
import numpy 				as 	   np
import math

class dDetection:
    
    def __init__(self, pos_atoms,**kwargs):
        self.xlo = kwargs.get('xlo',0)
        self.xhi = kwargs.get('xhi',0)
        self.ylo = kwargs.get('ylo',0)
        self.yhi = kwargs.get('yhi',0)
        self.zlo = kwargs.get('zlo',0)
        self.zhi = kwargs.get('zhi',0)
        self.lx  = kwargs.get('lx',0)
        self.ly  = kwargs.get('ly',0)
        self.lz  = kwargs.get('lz',0)
        self.xy  = kwargs.get('xy',0)
        self.xz  = kwargs.get('xz',0)
        self.yz  = kwargs.get('yz',0)
        self.R   = kwargs.get('R',10)
        self.cutoff    = kwargs.get('cutoff',self.R)
        self.ngridx    = kwargs.get('ngridx',20)
        self.ngridy    = kwargs.get('ngridy',20)
        self.ngridz    = kwargs.get('ngridz',20)
        self.pos_atoms = pos_atoms
        self.ids_atoms = kwargs.get('ids_atoms',np.arange(1,len(pos_atoms)+1))
        # self.local_point, self.local_density = self.local_density()

    def local_density(self):
        #. Atomic positions _________________________________________________________________________ 
        xs = np.array(self.pos_atoms[:,0])
        ys = np.array(self.pos_atoms[:,1])
        zs = np.array(self.pos_atoms[:,2])
        ids = np.arange(1,len(xs)+1)
        #. Simulation box parameters _______________________________________________________________ 
        xlo = np.min([self.xlo,np.min(xs)])
        xhi = np.max([self.xhi,np.max(xs)])
        
        ylo = np.min([self.ylo,np.min(ys)])
        yhi = np.max([self.yhi,np.max(ys)])
        
        zlo = np.min([self.zlo,np.min(zs)])
        zhi = np.max([self.zhi,np.max(zs)])
        #. Bin number/size definition ______________________________________________________________
        nbinx = int((xhi - xlo)/self.cutoff)
        nbiny = int((yhi - ylo)/self.cutoff)
        nbinz = int((zhi - zlo)/self.cutoff)
        
        xdelta = np.linspace(xlo,xhi,nbinx+1)
        ydelta = np.linspace(ylo,yhi,nbiny+1)
        zdelta = np.linspace(zlo,zhi,nbinz+1)
        
        bins = []
        bins_coordinates = []
        for k in range(1,len(zdelta)):
            for j in range(1,len(ydelta)):
                for i in range(1,len(xdelta)):
                    bn = np.array([[xdelta[i-1],xdelta[i]],[ydelta[j-1],ydelta[j]],[zdelta[k-1],zdelta[k]]])
                    bins.append(bn)
                    bins_coordinates.append([i-1,j-1,k-1])
        
        bins = np.array(bins)      
        bins_coordinates = np.array(bins_coordinates) 
        ids_bins = np.arange(len(bins))   
        
        xv = np.linspace(xlo,xhi,self.ngridx)
        yv = np.linspace(ylo,yhi,self.ngridy)
        zv = np.linspace(zlo,zhi,self.ngridz)
        
        xyz_points = []
        for z in zv:
            for y in yv:
                for x in xv:
                    xyz_points.append([x,y,z])           
        xyz_points = np.array(xyz_points)
        ids_grid = np.arange(len(xyz_points))    
        
        ids_grid_per_bin = []
        ids_atom_per_bin = []
        for nbin in bins:
            #. Bin limits _________________________________________________________________________________________________________ 
            bxlo = nbin[0][0]
            bxhi = nbin[0][1]
            
            bylo = nbin[1][0]
            byhi = nbin[1][1]
            
            bzlo = nbin[2][0]
            bzhi = nbin[2][1]
            #. Binning particles _________________________________________________________________________________________________
            mask = np.ma.masked_where((xs >= bxlo) & (xs <= bxhi),xs)
            mask_x = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((ys >= bylo) & (ys <= byhi),ys)
            mask_y = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((zs >= bzlo) & (zs <= bzhi),zs)
            mask_z = np.ma.getmaskarray(mask)
            
            idx = np.where(mask_x & mask_y & mask_z == True)[0]
            ids_atom = ids[idx]       
            ids_atom_per_bin.append(ids_atom)
            #. Binnig grid points _________________________________________________________________________________________________
            xu = xyz_points[:,0]
            yu = xyz_points[:,1]
            zu = xyz_points[:,2]
            
            mask = np.ma.masked_where((xu >= bxlo) & (xu < bxhi),xu)
            mask_xu = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((yu >= bylo) & (yu < byhi),yu)
            mask_yu = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((zu >= bzlo) & (zu < bzhi),zu)
            mask_zu = np.ma.getmaskarray(mask)
            
            idx = np.where(mask_xu & mask_yu & mask_zu == True)[0]
            ids_grid_point = ids_grid[idx]
            ids_grid_per_bin.append(ids_grid_point)
        
        ids_atom_per_bin = np.array(ids_atom_per_bin,dtype=object)
        ids_grid_per_bin = np.array(ids_grid_per_bin,dtype=object)
            
        local_density = []
        local_point = []
        for i,nbin in enumerate(bins):
            xyz_bin = bins_coordinates[i]
            xi = xyz_bin[0]
            yi = xyz_bin[1]
            zi = xyz_bin[2]
            nx = len(xdelta)-1
            ny = len(ydelta)-1
            nz = len(zdelta)-1
            
            xyz_bin_neigh_1 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_2 = [dDetection.pb(xi-1,nx),yi,zi]
            xyz_bin_neigh_3 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),zi]
            xyz_bin_neigh_4 = [xi,dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_5 = [xi,dDetection.pb(yi-1,ny),zi]
            xyz_bin_neigh_6 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_7 = [dDetection.pb(xi+1,nx),yi,zi]
            xyz_bin_neigh_8 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),zi]        
            
            xyz_bin_neigh_9 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_10 = [dDetection.pb(xi-1,nx),yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_11 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_12 = [xi,dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_13 = [xi,yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_14 = [xi,dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_15 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_16 = [dDetection.pb(xi+1,nx),yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_17 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            
            xyz_bin_neigh_18 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_19 = [dDetection.pb(xi-1,nx),yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_20 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_21 = [xi,dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_22 = [xi,yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_23 = [xi,dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_24 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_25 = [dDetection.pb(xi+1,nx),yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_26 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
        
            #. Allocating particles and grid points in bin and neighbors bins _______________________________________________________
            ids_atom_in_bin = np.unique(ids_atom_per_bin[i])
            ids_grid_in_bin = np.unique(ids_grid_per_bin[i])
            
            ids_atom_total = []       
            #? Current bin .......................................................................................................... 
            for ids in ids_atom_in_bin:
                ids_atom_total.append(ids)
            #? Neighbor bins ........................................................................................................ 
            i = 1
            while i <= 26:
                ixs_bool     = dDetection.mask_bins(eval('xyz_bin_neigh_'+str(i)),bins_coordinates)
                ids_in_bin_n = ids_atom_per_bin[ixs_bool][0]
                for ids in ids_in_bin_n:
                    ids_atom_total.append(ids)
                i += 1
            ids_atom_total = np.unique(ids_atom_total).astype(int)
            #? Atoms in bin ........................................................................................................
            #* ids in lammps start at 1
            xs_in_bin = xs[ids_atom_total-1]
            ys_in_bin = ys[ids_atom_total-1]
            zs_in_bin = zs[ids_atom_total-1]
            X = np.stack((xs_in_bin,ys_in_bin,zs_in_bin),axis = -1)
            #? Grid points in bin ................................................................................................... 
            grid_points_in_bin = []
            for j in ids_grid_in_bin:            
                grid_points_in_bin.append(xyz_points[j])        
            grid_points_in_bin = np.array(grid_points_in_bin)

            for point in grid_points_in_bin:
                #fig = plt.figure(figsize=(8,6))       
                #ax = fig.add_subplot(111,projection='3d')
                #ax.scatter(point[0],point[1],point[2],color='red')  
                #ax.scatter(X[:,0],X[:,1],X[:,2] ,color='blue') 
                #plt.show()
                distances_to_point = self.periodic_distance(point,X)[0]
                phi_arr = self.phi(distances_to_point)
                rho = np.sum(phi_arr)
                local_density.append(rho)
                local_point.append(point)          
        
        local_density = np.array(local_density)
        local_point = np.array(local_point)
        
        return local_point, local_density

    def local_density_solute(self,atom_types,**kwargs):
        '''
        Calculates the local density of all  atoms and of solute atoms (separately) per bin. If the atomd ID's list is not provided, 
        the function assumes atoms positions are already sorted in the same order as the atom ID's. \n

        Parameters
        ----------
        atom_types : list of atom types. 
        ids : list of atom ids. 

        Returns
        -------
        local_density_tot : list of total local density per bin. 
        local_density_sol : list of solute local density per bin. 
        bulk_density : average density of the system. 

        '''
        #. Atomic positions _________________________________________________________________________ 
        xs = np.array(self.pos_atoms[:,0])
        ys = np.array(self.pos_atoms[:,1])
        zs = np.array(self.pos_atoms[:,2])
        ids = kwargs.get('ids',self.ids_atoms)
        #. Simulation box parameters _______________________________________________________________ 
        xlo = np.min([self.xlo,np.min(xs)])
        xhi = np.max([self.xhi,np.max(xs)])
        
        ylo = np.min([self.ylo,np.min(ys)])
        yhi = np.max([self.yhi,np.max(ys)])
        
        zlo = np.min([self.zlo,np.min(zs)])
        zhi = np.max([self.zhi,np.max(zs)])
        #. Bin number/size definition ______________________________________________________________
        nbinx = int((xhi - xlo)/self.cutoff)
        nbiny = int((yhi - ylo)/self.cutoff)
        nbinz = int((zhi - zlo)/self.cutoff)
        
        xdelta = np.linspace(xlo,xhi,nbinx+1)
        ydelta = np.linspace(ylo,yhi,nbiny+1)
        zdelta = np.linspace(zlo,zhi,nbinz+1)
        
        bins = []
        bins_coordinates = []
        for k in range(1,len(zdelta)):
            for j in range(1,len(ydelta)):
                for i in range(1,len(xdelta)):
                    bn = np.array([[xdelta[i-1],xdelta[i]],[ydelta[j-1],ydelta[j]],[zdelta[k-1],zdelta[k]]])
                    bins.append(bn)
                    bins_coordinates.append([i-1,j-1,k-1])
        
        bins = np.array(bins)      
        bins_coordinates = np.array(bins_coordinates) 
        # ids_bins = np.arange(len(bins))   
        
        xv = np.linspace(xlo,xhi,self.ngridx)
        yv = np.linspace(ylo,yhi,self.ngridy)
        zv = np.linspace(zlo,zhi,self.ngridz)
        
        xyz_points = []
        for z in zv:
            for y in yv:
                for x in xv:
                    xyz_points.append([x,y,z])           
        xyz_points = np.array(xyz_points)
        ids_grid = np.arange(len(xyz_points))    
        
        ids_grid_per_bin, ids_atom_per_bin = [], []
        # types_per_bin, ids_per_bin         = [], []
        for nbin in bins:
            #. Bin limits _________________________________________________________________________________________________________ 
            bxlo = nbin[0][0]
            bxhi = nbin[0][1]
            
            bylo = nbin[1][0]
            byhi = nbin[1][1]
            
            bzlo = nbin[2][0]
            bzhi = nbin[2][1]
            #. Binning particles _________________________________________________________________________________________________
            mask = np.ma.masked_where((xs >= bxlo) & (xs <= bxhi),xs)
            mask_x = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((ys >= bylo) & (ys <= byhi),ys)
            mask_y = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((zs >= bzlo) & (zs <= bzhi),zs)
            mask_z = np.ma.getmaskarray(mask)
            
            idx = np.where(mask_x & mask_y & mask_z == True)[0]
            ids_atom = ids[idx]       
            ids_atom_per_bin.append(ids_atom)
            #. Modification to add type of atoms _________________________________________________________________________________
            # mask_t = np.ma.masked_where(np.ma.getmask(mask),atom_types)
            # mask_type = np.ma.getmaskarray(mask_t)
            # mask_i = np.ma.masked_where(np.ma.getmask(mask),atom_IDxs)
            # mask_ids = np.ma.getmaskarray(mask_i)
            # .List of atomic types _______________________________________________________________________________________________
            # types_atom = atom_types[idx]
            # types_per_bin.append(types_atom)
            # id_atom = atom_IDxs[idx]
            # ids_per_bin.append(id_atom)
            #. Binnig grid points _________________________________________________________________________________________________
            xu = xyz_points[:,0]
            yu = xyz_points[:,1]
            zu = xyz_points[:,2]
            
            mask = np.ma.masked_where((xu >= bxlo) & (xu < bxhi),xu)
            mask_xu = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((yu >= bylo) & (yu < byhi),yu)
            mask_yu = np.ma.getmaskarray(mask)
            
            mask = np.ma.masked_where((zu >= bzlo) & (zu < bzhi),zu)
            mask_zu = np.ma.getmaskarray(mask)
            
            idx = np.where(mask_xu & mask_yu & mask_zu == True)[0]
            ids_grid_point = ids_grid[idx]
            ids_grid_per_bin.append(ids_grid_point)
        
        ids_atom_per_bin = np.array(ids_atom_per_bin,dtype=object)
        ids_grid_per_bin = np.array(ids_grid_per_bin,dtype=object)
        # types_per_bin    = np.array(types_per_bin,dtype=object)
            
        local_density_tot, local_density_sol = [], []
        bulk_density = []
        local_point = []
        for i,nbin in enumerate(bins):
            xyz_bin = bins_coordinates[i]
            xi = xyz_bin[0]
            yi = xyz_bin[1]
            zi = xyz_bin[2]
            nx = len(xdelta)-1
            ny = len(ydelta)-1
            nz = len(zdelta)-1
            
            xyz_bin_neigh_1 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_2 = [dDetection.pb(xi-1,nx),yi,zi]
            xyz_bin_neigh_3 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),zi]
            xyz_bin_neigh_4 = [xi,dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_5 = [xi,dDetection.pb(yi-1,ny),zi]
            xyz_bin_neigh_6 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),zi]
            xyz_bin_neigh_7 = [dDetection.pb(xi+1,nx),yi,zi]
            xyz_bin_neigh_8 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),zi]        
            
            xyz_bin_neigh_9 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_10 = [dDetection.pb(xi-1,nx),yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_11 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_12 = [xi,dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_13 = [xi,yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_14 = [xi,dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_15 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_16 = [dDetection.pb(xi+1,nx),yi,dDetection.pb(zi-1,nz)]
            xyz_bin_neigh_17 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi-1,nz)]
            
            xyz_bin_neigh_18 = [dDetection.pb(xi-1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_19 = [dDetection.pb(xi-1,nx),yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_20 = [dDetection.pb(xi-1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_21 = [xi,dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_22 = [xi,yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_23 = [xi,dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_24 = [dDetection.pb(xi+1,nx),dDetection.pb(yi+1,ny),dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_25 = [dDetection.pb(xi+1,nx),yi,dDetection.pb(zi+1,nz)]
            xyz_bin_neigh_26 = [dDetection.pb(xi+1,nx),dDetection.pb(yi-1,ny),dDetection.pb(zi+1,nz)]
        
            #. Allocating particles and grid points in bin and neighbors bins _______________________________________________________
            ids_atom_in_bin = np.unique(ids_atom_per_bin[i])
            ids_grid_in_bin = np.unique(ids_grid_per_bin[i])
            
            ids_atom_total = []       
            #? Current bin .......................................................................................................... 
            for ids in ids_atom_in_bin:
                ids_atom_total.append(ids)
            #? Neighbor bins ........................................................................................................ 
            i = 1
            while i <= 26:
                ixs_bool     = dDetection.mask_bins(eval('xyz_bin_neigh_'+str(i)),bins_coordinates)
                ids_in_bin_n = ids_atom_per_bin[ixs_bool][0]
                for ids in ids_in_bin_n:
                    ids_atom_total.append(ids)
                i += 1
            ids_atom_total = np.unique(ids_atom_total).astype(int)
            #? Atoms in bin ........................................................................................................
            #* ids in lammps start at 1
            xs_in_bin = xs[ids_atom_total-1]
            ys_in_bin = ys[ids_atom_total-1]
            zs_in_bin = zs[ids_atom_total-1]
            X = np.stack((xs_in_bin,ys_in_bin,zs_in_bin),axis = -1)
            #? Grid points in bin ................................................................................................... 
            grid_points_in_bin = []
            for j in ids_grid_in_bin:            
                grid_points_in_bin.append(xyz_points[j])        
            grid_points_in_bin = np.array(grid_points_in_bin)

            # .----------------------------------------------------
            # .All atoms
            ids_atom_total = np.unique(ids_atom_total)
            #? ids in lammps start at 1
            xs_in_bin = xs[ids_atom_total-1]  
            ys_in_bin = ys[ids_atom_total-1]
            zs_in_bin = zs[ids_atom_total-1]
            #? Merge the positions
            X = np.stack((xs_in_bin,ys_in_bin,zs_in_bin),axis = -1)
            #? Total numer of atoms in bin
            number_total = len(ids_atom_total)
            # .----------------------------------------------------
            # .Solute atoms
            #? Find the atom type of the selected atoms 
            types_atom_total = np.array([atom_types[np.where(self.ids_atoms==i)][0] for i in ids_atom_total])
            #? Get only the solute 
            id_solute_total = np.array(ids_atom_total[np.where(types_atom_total==2)])
            Sx_in_bin       = xs[id_solute_total-1]
            Sy_in_bin       = ys[id_solute_total-1]
            Sz_in_bin       = zs[id_solute_total-1]
            #? Merge the positions 
            XS = np.stack((Sx_in_bin,Sy_in_bin,Sz_in_bin),axis = -1)
            #? Total number of solute atoms in bin
            number_solute = len(id_solute_total)
            
            for i,point in enumerate(grid_points_in_bin):
                # .===================================
                # .Create figure of gridpoints 
                # DensityFigure(gridpoint=point,number=i) 
                # .===================================
                # .All atoms
                distances_to_point_tot = self.periodic_distance(point,X)[0]
                phi_arr_tot            = self.phi(distances_to_point_tot)
                rho_loc                = np.sum(phi_arr_tot)
                local_density_tot.append(rho_loc)
                local_point.append(point)            
                # .===================================
                # .Solute atoms
                distances_to_point_sol = self.periodic_distance(point,XS)[0]
                phi_arr_sol = self.phi(distances_to_point_sol)
                rho_sol = np.sum(phi_arr_sol)
                local_density_sol.append(rho_sol/rho_loc)
        
        local_density  = np.array(local_density_tot)
        bulk_density   = np.mean(local_density)
        # local_density /= bulk_density
        solute_density = np.array(local_density_sol)
        local_point    = np.array(local_point)

        return local_density, solute_density, bulk_density, number_total, number_solute, local_point

    def density_detect(lmpptr):
        from mpi4py 				import MPI
        #. Gather information from parallel processors ______________________________________________ 
        comm = MPI.COMM_WORLD
        size = comm.Get_size()
        rank = comm.Get_rank()
        #. Access current timestep _________________________________________________________________
        lmp = lammps(ptr=lmpptr) 
        #. Grid input parameters ___________________________________________________________________ 
        R = 10
        cutoff = R
        ngridx = ngridy = ngridz = 20
        #. Simulation box parameters _______________________________________________________________
        xlo = lmp.extract_variable("xlo","all",0)
        xhi = lmp.extract_variable("xhi","all",0)
        ylo = lmp.extract_variable("ylo","all",0)
        yhi = lmp.extract_variable("yhi","all",0)
        zlo = lmp.extract_variable("zlo","all",0)
        zhi = lmp.extract_variable("zhi","all",0)
        lx = lmp.extract_variable("lx","all",0)
        ly = lmp.extract_variable("ly","all",0)
        lz = lmp.extract_variable("lz","all",0)
        #. Atomic positions _________________________________________________________________________ 
        xy = lmp.extract_variable("xy","all",0)
        xz = lmp.extract_variable("xz","all",0)
        yz = lmp.extract_variable("yz","all",0)
        pos_atoms = lmp.numpy.extract_atom("x",3)
        xs = pos_atoms[:,0]
        ys = pos_atoms[:,1]
        zs = pos_atoms[:,2]
        #. Atomic ids _______________________________________________________________________________ 
        ids_atoms = lmp.numpy.extract_atom("id",0)
        data = [xs,ys,zs,ids_atoms]
        final_data = comm.gather(data,root=0)
        #. Local density calculation ________________________________________________________________
        if rank == 0:
            final_xs_atoms =[]
            final_ys_atoms =[]
            final_zs_atoms =[]
            final_ids_atoms = []
            for i in range(size):
                final_xs_atoms = np.concatenate((final_xs_atoms,final_data[i][0]),axis=0)
                final_ys_atoms = np.concatenate((final_ys_atoms,final_data[i][1]),axis=0)    
                final_zs_atoms = np.concatenate((final_zs_atoms,final_data[i][2]),axis=0)    
                final_ids_atoms = np.concatenate((final_ids_atoms,final_data[i][3]),axis=0)
            #? Merge all positions in single array 
            final_pos_atoms = np.stack((final_xs_atoms,final_ys_atoms,final_zs_atoms),axis=-1)  
            #? Calculate local density
            _,rho = dDetection.local_density(final_pos_atoms,final_ids_atoms,xlo,xhi,ylo,yhi,zlo,zhi,lx,ly,lz,xy,xz,yz,R,cutoff,ngridx,ngridy,ngridz)
            #? Calculate lambda 
            rho_relative = (np.mean(rho)- np.min(rho))/np.mean(rho)
        else:
            rho_relative = None
        rho_relative  = comm.bcast(rho_relative ,root=0)
        comm.Barrier()    

        return rho_relative 
    
    def pb(n,l):
        if n < 0 :
            return l-1
        if n > l-1 :
            return 0
        else :
            return n
        
    def mask_bins(xyz,bins_coordinates):
        '''
        Returns a mask of the bins containing the input atom positions. \n
        Parameters
        ----------
        xyz : list of coordinates of a bin \n
        bins_coordinates : list of coordinates of all bins\n

        '''
        bool_list = []
        for xyz_bins in bins_coordinates:
            if xyz_bins[0] == xyz[0] and xyz_bins[1] == xyz[1] and xyz_bins[2] == xyz[2] :
                bool_list.append(True)
            else:
                bool_list.append(False)

        return bool_list   
    
    def periodic_distance(self,point,X):
        '''
        Distance between a point and a set of vector X (x,y,z) in a periodic box
        
        Parameters
        ----------
        point : list of coordinates of a point.
        X : list of coordinates of all points.
        
        Returns
        -------
        distances : list of distances between the point and all points in X.
        
        Comments
        ---------
		- The box is defined by the following parameters: xlo, xhi, ylo, yhi, zlo, zhi, lx, ly, lz, xy, xz, yz
		- The parameters  xy, xz, yz account for tilt factors  
        '''
        Lx = self.lx - np.max([0.0,self.xy,self.xz,self.xy + self.xz]) + np.min([0.0,self.xy,self.xz,self.xy + self.xz])
        Ly = self.ly - np.max([0.0,self.yz]) + np.min([0.0,self.yz])
        Lz = self.lz
        L = [Lx,Ly,Lz]
        for d in range(X.shape[1]):
            cd=cdist([[point[d]]],X[:,d].reshape(X.shape[0],1))
            cd[cd>L[d]*0.5]-=L[d] 
            try:
                total+=cd**2
            except Exception as e:
                total=cd**2
        
        distances = np.sqrt(total)
            
        return distances
    
    def phi(self,distance,**kwargs):
        
        R_cutoff = kwargs.get('R_cutoff',self.R)
        if R_cutoff == 0:
            phi = np.zeros(len(distance))
        else:
            phi = ((3*math.pi)/(4*(R_cutoff**3)*(math.pi**2 - 6)))*(1 + np.cos((math.pi/R_cutoff)*distance) )
            phi[distance>R_cutoff] = 0

        return phi
    
    def DensityFigure(gridpoint,number,atompositions,**kwargs):
        Path = kwargs.get('out_path','./')

        fig = plt.figure(figsize=(8,6))       
        ax = fig.add_subplot(111,projection='3d')
        ax.scatter(gridpoint[0],gridpoint[1],gridpoint[2],color='red')  
        ax.scatter(atompositions[:,0],atompositions[:,1],atompositions[:,2] ,color='blue') 
        fig.savefig(Path/('TEST_lambda_' + str(number) + '_.png'))
        plt.close(fig)

        return