"""
    This code performs sensitivity anaysis on a Random Forest algorithm that predicts the gas density 
    profiles in the Simba simulation, using several global properties of the central galaxy and its 
    host halo as input features. This is achieved by calculating the first-order Sobol coefficients
    associated with each feature, following a Saltelli resampling across the feature space.
    
    Different feedback variants of the Simba simulation are considered.
"""

# Generap purpose packages
import math
import sys
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from astropy.io import ascii
# Simba-specific packages
import caesar
from pygadgetreader import readsnap, readheader
# Sensitivity analysis packages
from SALib.sample import saltelli
from SALib.analyze import sobol


### Define functions

def sobol_loop(i, j, jj, S1, ST, S1_conf, ST_conf,  problem, predictions_saltelli, N_feat):
    Si = sobol.analyze(problem, predictions_saltelli[:, jj], print_to_console=True)
    S1[i, j, :, jj] = Si['S1'][:]
    S1_conf[i, j, :, jj] = Si['S1_conf'][:]
    ST[i, j, :, jj] = Si['ST'][:]
    ST_conf[i, j, :, jj] = Si['ST_conf'][:]

        
### Initial setup

test = False
RANDOM_STATE = 1 # We will pass it to every sklearn call so we ensure reproducibility

feat_names = ['M_{\mathrm{gas}}', 'M_{\star}', '\dot{M}_{\star}', 'M_{\mathrm{BH}}', '\dot{M}_{\mathrm{BH}}',
              'M_{\mathrm{200c}}']
feat_units = ['\mathrm{M}_{\odot}', '\mathrm{M}_{\odot}', '\mathrm{M}_{\odot} \, \mathrm{yr}^{-1}',
            '\mathrm{M}_{\odot}', '\mathrm{M}_{\odot} \, \mathrm{yr}^{-1}', '\mathrm{M}_{\odot}']
feat_labels = ['Mgas', 'Mstar', 'SFR', 'Mbh', 'Mbhdot', 'M200c']

N_sal = 14 # Index that determines how many times the parameter space of input features is sampled
N_feat = 6 # no. of features
N_radii = 9 # no. of radial bins

colour = ['green', 'red', 'blue', 'purple', 'orange']
mstyle = ['o', 'v', 'd', 'p', 'x']

# Define constants

G = 6.67e-11 # SI units
Mpc2km = 3.0856776e19
km2Mpc = 1./Mpc2km
m2kpc = km2Mpc
Msun = 1.98847e30 # kg

# Define snapshots

sim_label = [r'Simba-50', r'No-X-ray', r'No-jet', r'No-AGN', r'No-feedback'] # different feedback variants
MODEL = 5*['m50n512']
WIND = ['s50', 's50nox', 's50nojet', 's50noagn', 's50nofb']
SNAP = [51, 78, 105, 151] # Simba snapshot numbers

#radial bins definition
logr_min = -2
logr_low = math.log10(0.05)
logr_max = math.log10(5.)

# Set file paths
plt.rc('text', usetex=True)
pdfpath='[Redacted]'


### Compute Sobol indices

# Define  Sobol indices arrays

S1 = np.zeros((len(WIND), len(SNAP), N_feat,  N_radii))
S1_conf = np.zeros((len(WIND), len(SNAP), N_feat,  N_radii))
ST = np.zeros((len(WIND), len(SNAP), N_feat,  N_radii))
ST_conf = np.zeros((len(WIND), len(SNAP), N_feat,  N_radii))

z_sim = np.zeros(len(SNAP))
mean_acc = np.zeros((len(WIND), len(SNAP))) # mean accuracy of the model

for i in range(len(WIND)):
    mod = MODEL[i]
    wind = WIND[i]
    
    # Read mean accuracy of the model at the relevant redshift (saved from previous computation)
    data = ascii.read('accuracy_%s_%s_30kpc.dat'%(mod, wind), 'r')
    mean_acc[i, :] = data['col4']
    
    for j in range(len(SNAP)):
        snap = SNAP[j]
        snap_tng = SNAP_TNG[j]
        z_eagle = RED_EAGLE[j]
        
        ### Read input features
        
        simpath = '[Redacted]'
        inpath = '[Redacted]'
        caesarfile = simpath + 'Groups/'+mod+'_%03d.hdf5'%(snap)
        sim = caesar.load(caesarfile) # Read halo catalogues
        h = sim.simulation.hubble_constant
        z_sim[j] = sim.simulation.redshift
        
        # Read model and features from previously saved files
        model = joblib.load(inpath+"model_simba_%s_%s_%s.pkl"%(mod, wind, snap))
        X_train = np.load(inpath+"train_features_simba_%s_%s_%s.npy"%(mod, wind, snap), allow_pickle=False, mmap_mode='r')
        y_train = np.load(inpath+"train_target_simba_%s_%s_%s.npy"%(mod, wind, snap), allow_pickle=False, mmap_mode='r')
        X_test = np.load(inpath+"test_features_simba_%s_%s_%s.npy"%(mod, wind, snap), allow_pickle=False, mmap_mode='r')
        y_test = np.load(inpath+"test_target_simba_%s_%s_%s.npy"%(mod, wind, snap), allow_pickle=False, mmap_mode='r')
                    
        features = np.vstack((X_train, X_test))
        dens_prof = np.vstack((y_train, y_test))
        dens_prof_full = np.copy(dens_prof)
        # Calculate maximum theoretical accuracy of the model (used to calculate the minimum Sobol index that corresponds
        # to statistically significant impact of feature on prediction - see sec. 6.1.1 in DOI 10.33232/001c.163762
        acc_rk = np.maximum(0, 1 - np.ma.masked_invalid(np.abs(y_train - model.predict(X_train))).mean(axis=0, dtype=np.float64)) # TRAIN SET ONLY
        # Variance of the log-density profile - needed for the same reason
        var_log_rho = np.std(dens_prof, axis=0, dtype=np.float64)
        print('ACC: ', acc_rk)
        print('TEST: ', var_log_rho)
        Nprof = np.shape(dens_prof)[0]
        Nbins = np.shape(dens_prof)[1]

        logr = np.linspace(logr_min, logr_max, 19)
        r_mask = np.logical_and(logr > logr_low, logr < 0) # only bins within halo and outside convergence radius

        M200c = features[:, -1]
        
        ### Perform Saltelli resampling

        # Definine feature boundaries
                              
        problem = {
            'num_vars': len(feat_labels),
            'names': feat_labels,
            'bounds': [[np.amin(features[:, 0]), np.amax(features[:, 0])],
                       [np.amin(features[:, 1]), np.amax(features[:, 1])],
                       [np.amin(features[:, 2]), np.amax(features[:, 2])],
                       [np.amin(features[:, 3]), np.amax(features[:, 3])],
                       [np.amin(features[:, 4]), np.amax(features[:, 4])],
                       [np.amin(features[:, 5]), np.amax(features[:, 5])]]
        }

        # Generate samples

        saltelli_sample = saltelli.sample(problem, 2**N_sal, calc_second_order=True)
        Nsamples = np.shape(saltelli_sample)[0]
        N_feat = np.shape(saltelli_sample)[1]
        print(saltelli_sample)

        if (test):
            print('The shape of the Saltelli sample is', np.shape(saltelli_sample))


        # Evaluate model on Saltelli sample
            
        predictions_saltelli = model.predict(saltelli_sample)
        N_radii = np.shape(predictions_saltelli)[1]
        var_log_rho_hat = np.std(predictions_saltelli, axis=0, dtype=np.float64)
        print('TEST: ', var_log_rho_hat)
        
        # Calculate significance threshold - see sec. 6.1.1 in DOI 10.33232/001c.163762
        if ((i==0) and (j==0)):
            S_th = np.zeros((len(WIND), len(SNAP), N_radii))
        S_th[i, j, :] = (1 - acc_rk)**2 / np.maximum(var_log_rho_hat, var_log_rho)
        print('S_TH: ', S_th)
        
        if (test):
            print('The shape of Saltelli predictions is', np.shape(predictions_saltelli))
        
        # Read Sobol indices
        Parallel(n_jobs=N_radii, backend='threading', required='sharedmem')(delayed(sobol_loop)(i, j, jj, S1, ST, S1_conf, ST_conf, problem, predictions_saltelli, N_feat) for jj in range(N_radii))

        if (test):
            print('S1')
            print(S1)
            print('The shape of S1 is', np.shape(S1))
            print('ST')
            print(ST)
            print('The shape of ST is', np.shape(ST))
            

        
        
### Create figure

xsize = 6 # inch
aspect_ratio = 1 #4./5
offset = 2 # extra space for legend on the right
fig1 = plt.figure(figsize=(len(SNAP)*xsize + offset, (N_feat-1)*xsize*aspect_ratio))
fig1.subplots_adjust(wspace=0, hspace=0)
ymin_list = []
dlogr = logr[1]-logr[0]

if (test):
    print(logr[1:]-logr[:-1])
    print(logr)
    print(10**logr)
    print(logr)
    print('The shape of logr_plot is', np.shape(logr))
        

### Plot results

for i in range(N_feat):
    if (i == 4):
        continue
    for j in range(len(SNAP)):
        # Set up panel
        if (i==5):
            ax = plt.subplot(N_feat-1, len(SNAP), (i-1)*len(SNAP) + j + 1)
        else:
            ax = plt.subplot(N_feat-1, len(SNAP), i*len(SNAP) + j + 1)
        
        ax.axvline(-1, c='white', label=r'$\mathbf{S_{\mathrm{T}}}$')
        ax.axvline(-1, c='white', label=' ')
        Si_list = np.zeros((len(WIND), N_radii))
        Si_list_plot = np.zeros(N_radii)
        for k in range(len(WIND)):
            Si_list[k, :] = S_th[k, j, :]
            ax.plot(10**logr[r_mask], ST[k, j, i, :], c=colour[k], lw=2, label=sim_label[k])
            ax.fill_between(10**logr[r_mask], ST[k, j, i, :]-ST_conf[k, j, i, :], ST[k, j, i, :]+ST_conf[k, j, i, :], facecolor=colour[k], alpha=0.3)
        
        Si_list_plot[:] = np.amin(Si_list, axis=0)
        print('S_TH: ', Si_list_plot)
        #print('Sobol threshold: %s - %s'%(np.amin(Si_list), np.amax(Si_list)))
        ax.fill_between(10**logr[r_mask], 0, Si_list_plot, facecolor='grey', alpha=0.3)
        #ax.fill_between([0.04, 1.2], 0, np.amin(Si_list), facecolor='grey', alpha=0.3)
        ax.axhline(-1, c='white', label=' ')
        ax.errorbar(-1, -1, c='white', label=r'$\mathbf{S_1}$')
        ax.errorbar(-1, -1, c='white', label=' ')
        for k in range(len(WIND)):
            ax.errorbar(10**logr[r_mask], S1[k, j, i, :], xerr=(10**logr[r_mask]-10**(logr[r_mask]-dlogr/2.), 10**(logr[r_mask]+dlogr/2.)-10**logr[r_mask]),
                        yerr=S1_conf[k, j, i, :], mfc=colour[k], ecolor=colour[k], mec=colour[k], marker=mstyle[k], ms=10, lw=0, elinewidth=1, capsize=3,
                        label=sim_label[k])
    
        if (i==0):
            ax.set_title(r'$z=%s$'%(round(z_sim[j], 0)), fontsize=30, y=1.05)

        if (i==N_feat-1):
            if (j==0):
                #ax.legend(loc='lower center', fontsize=20, ncol=2)
                ax.legend(loc='upper left', fontsize=25, ncol=8, bbox_to_anchor=(-0.35, -0.25))
        

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.04, 1.2)
        ax.set_ylim(5.e-4, 1)
        if (j==0):
            ax.set_ylabel(r'$%s$ $[%s]$'%(feat_names[i], feat_units[i]), fontsize=30)
            if (i == N_feat-1):
                ax.set_xlabel(r'$r/R_{\rm 200c}$', fontsize=30)
                ax.tick_params(labelsize=25, labelbottom=True, labelleft=True, direction="in", which="both",
                               top=True, bottom=True, left=True, right=True)
                ax.tick_params(length=8, which="major", pad=10)
                ax.tick_params(length=4, which="minor")
            else:
                ax.tick_params(labelsize=25, labelbottom=False, labelleft=True, direction="in", which="both",
                               top=True, bottom=True, left=True, right=True)
                ax.tick_params(length=8, which="major", pad=10)
                ax.tick_params(length=4, which="minor")
        else:
            if (i == N_feat-1):
                ax.set_xlabel(r'$r/R_{\rm 200c}$', fontsize=25)
                ax.tick_params(labelsize=25, labelbottom=True, labelleft=False, direction="in", which="both",
                               top=True, bottom=True, left=True, right=True)
                ax.tick_params(length=8, which="major", pad=10)
                ax.tick_params(length=4, which="minor")
            else:
                ax.tick_params(labelsize=25, labelbottom=False, labelleft=False, direction="in", which="both",
                               top=True, bottom=True, left=True, right=True)
                ax.tick_params(length=8, which="major", pad=10)
                ax.tick_params(length=4, which="minor")
            
    
fig1.savefig(pdfpath + 'Sobol_RF_simba_red.pdf', format='pdf', bbox_inches='tight')
