"""
    This code develops a Random Forest algorithm to predict the density profiles in the Simba 
    simulation from several global galaxy and host halo properties as input features. The 
    predicted gas density profiles are then compared against the simulation results.
"""

# General purpose packages
import math
import sys
import os
import h5py
import joblib
import numpy as np
import matplotlib.pyplot as plt
# ML packages
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
# Simba-specific packages
import caesar
from pygadgetreader import readsnap, readheader


### Define functions

def read_input():
    # Read input parameters from the command line
    mod = sys.argv[1] # Simba box size and resolution, e.g. m100n1024
    wind = sys.argv[2] # Simba feedback model, e.g. s50
    snap = int(sys.argv[3]) # Simba snapshot, e.g. 151 (z=0)
    return mod, wind, snap
    
def mod_arsinh(x, x0=1):
    # Modified archsinh function for feature engineering
    return math.log10(math.exp(1)) * np.arcsinh(x/(2*x0))
    
### Initial setup

test = True
RANDOM_STATE = 1 # We will pass it to every sklearn call so we ensure reproducibility

mod, wind, snap = read_input() # Get info on run to be opened   

logr_min = -2
logr_low = math.log10(0.05)
logr_max = math.log10(5.)

logMmin = [11.0, 11.6, 12.2, 12.8]
logMmax = [11.6, 12.2, 12.8, 16.0]

# Set file paths
plt.rc('text', usetex=True)
pdfpath='[Redacted]'
simpath = '[Redacted]'
inpath = '[Redacted]'
outpath = '[Redacted]'

### Read input features

caesarfile = simpath + 'Groups/'+mod+'_%03d.hdf5'%(snap)
sim = caesar.load(caesarfile) # Read halo catalogues
h = sim.simulation.hubble_constant
G = 6.67e-11 # SI units
Mpc2km = 3.0856776e19 # unit conversion factor
km2Mpc = 1./Mpc2km
m2kpc = km2Mpc
Msun = 1.98847e30 # kg
H0 = 100 * h * km2Mpc # Hubble constant in SI units
rho_crit = 3 * H0**2 / (8 * np.pi * G) # critical density in kg m^-3
rho_crit = rho_crit / Msun
rho_crit = rho_crit * m2kpc**-3 # Msun kpc^-3

# Read relevant galaxy and halo properties in haloes that contain at least one galaxy
# (excludes poorly resolved haloes)
central = np.array([i.central for i in sim.galaxies])
Mgas_gal = np.array([i.masses['gas_30kpc'].to('Msun') for i in sim.galaxies])[central]
Mstar_gal = np.array([i.masses['stellar'].to('Msun') for i in sim.galaxies])[central]
SFR_gal = np.array([i.sfr.in_units('Msun/yr') for i in sim.galaxies])[central]
Mbh_gal = np.array([i.masses['bh'].to('Msun') for i in sim.galaxies])[central]
Mbhdot = np.array([i.bhmdot.in_units('Msun/yr') for i in sim.galaxies])[central]
M200c = np.array([i.halo.virial_quantities['m200c'].in_units('Msun') for i in sim.galaxies])[central]

# Creates features array
features = np.vstack((Mgas_gal, Mstar_gal, SFR_gal,
                      Mbh_gal, Mbhdot, M200c))
features = features.T

if (test):
    print('The shape of the features array is: ', np.shape(features))
    print('The first 10 features are:')
    print(features[:10,:])
    print('M200c before cut')
    print(np.amin(np.log10(M200c[M200c>0])), np.amax(np.log10(M200c)))

### Read target variables

prof_file = inpath + 'density_profiles_%03d_minpotpos.h5'%(snap)
with h5py.File(prof_file, 'r') as pf:
    dens_prof = np.asarray(pf['Total Gas'])

if (test):
    print('The shape of the gas density profiles array is: ', np.shape(dens_prof))
    print('The first 10 density profiles are:')
    print(dens_prof[:10, :])

Nprof = np.shape(dens_prof)[0]
Nbins = np.shape(dens_prof)[1]

logr = np.linspace(logr_min, logr_max, Nbins)
r_mask = np.logical_and(logr > logr_low, logr < 0) # only bins within halo and outside convergence radius  

dens_prof_full = np.copy(dens_prof)
dens_prof = dens_prof[:, r_mask]
features = features[:Nprof, :] # Retained only well-resolved haloes

Mgas_gal = Mgas_gal[:Nprof]
Mstar_gal = Mstar_gal[:Nprof]
M200c = M200c[:Nprof]

# Further selections for physically resolved haloes
Mgas_cut = Mgas_gal > 0 # must contain gas
Mstar_cut = Mstar_gal > 0 # must contain stars
M200c_cut = M200c > 1.e11 # excludes haloes with less than ~1000 resolution elements
mass_cut = np.logical_and(Mgas_cut, Mstar_cut)
mask_final = np.logical_and(mass_cut, M200c_cut)

features = features[mask_final, :]
M200c = M200c[mask_final]
dens_prof_full = dens_prof_full[mask_final, :]
dens_prof = dens_prof[mask_final]

### Feature engineering

dens_prof_full = mod_arsinh(dens_prof_full, rho_crit)
dens_prof = mod_arsinh(dens_prof, rho_crit)
features[:, 0] = np.log10(features[:, 0]) # Mgas
features[:, 1] = np.log10(features[:, 1]) # Mstar
features[:, 2] = mod_arsinh(features[:, 2]) #SFR
features[:, 3] = mod_arsinh(features[:, 3]) # Mbh
features[:, 4] = mod_arsinh(features[:, 4]) # Mbhdot
features[:, 5] = np.log10(features[:, 5]) # M200c

if (test):
    print('M200c after cut')
    print(np.amin(features[:, 5]), np.amax(features[:, 5]))


### Split dataset

X_train, X_test, y_train, y_test = train_test_split(features, dens_prof, train_size = 0.8, random_state = RANDOM_STATE)
# Note: by default, shyffle=True, so data are shuffled, which is what we want, otherwise we would
# systematically exclude low-mass galaxies

print('X_train shape: ', np.shape(X_train))
print('y_train shape: ', np.shape(y_train))
print('X_test shape: ', np.shape(X_test))
print('y_test shape: ', np.shape(y_test))


### Random Forest

# Optimal hyperparameters of the random forest (determined with a separate code)
min_samples_split = 2  ## If the number is an integer, then it is the actual quantity of samples,
                       ## If it is a float, then it is the percentage of the dataset
max_depth = 32
n_estimators = 500

print('Building RF with min_sample_split=%s max_depth=%s n_estimators=%s'%(min_samples_split, max_depth, n_estimators))
model = RandomForestRegressor(min_samples_split = min_samples_split,
                              max_depth = max_depth,
                              max_features = 'sqrt',
                              n_estimators = n_estimators,
                              n_jobs = 16,
                              random_state = RANDOM_STATE).fit(X_train,y_train)

# Save model and data
joblib.dump(model, outpath+"model_simba_%s_%s_%s.pkl"%(mod, wind, snap), compress=3)
np.save(outpath+"train_features_simba_%s_%s_%s.npy"%(mod, wind, snap), X_train, allow_pickle=False)
np.save(outpath+"train_target_simba_%s_%s_%s.npy"%(mod, wind, snap), y_train, allow_pickle=False)
np.save(outpath+"test_features_simba_%s_%s_%s.npy"%(mod, wind, snap), X_test, allow_pickle=False)
np.save(outpath+"test_target_simba_%s_%s_%s.npy"%(mod, wind, snap), y_test, allow_pickle=False)

print('Model and data saved')

M200c = features[:, -1]
M200c_test = X_test[:, -1]
features_test = X_test

if (test):
    print(M200c)
    print(M200c_test)

fig1 = plt.figure(figsize=(6*len(logMmin), 6))

lstyle = ['-', ':', '--', '-.']

fig1. subplots_adjust(hspace=0., wspace=0.)
fig1.suptitle(r'Simba-100', fontsize=28, y=1.05)
for i in range(len(logMmin)):
    print('logMmin = %s'%(logMmin[i]))
    ax = plt.subplot(1, len(logMmin), i+1)
    if (i == len(logMmin)-1):
        ax.set_title(r'$\log(M_{\rm 200c}/\rm M_{\odot}) > %s$'%(logMmin[i]), fontsize=25, y=1.01)
    else:
        ax.set_title(r'$%s < \log(M_{\rm 200c}/\rm M_{\odot}) < %s$'%(logMmin[i], logMmax[i]), fontsize=25, y=1.01)
    M_mask = np.logical_and(M200c < logMmax[i], M200c > logMmin[i])
    M_mask_test = np.logical_and(M200c_test < logMmax[i], M200c_test > logMmin[i])
    dens_plot_log = dens_prof_full[M_mask, :]
    features_plot = features_test[M_mask_test, :]
    dens_plot_pred_log = model.predict(features_plot)
    # Rescale from arcsinh to linear, for the plot
    dens_plot = 2 * rho_crit * np.sinh(dens_plot_log/math.log10(math.exp(1)), dtype=np.float64)
    dens_plot_pred = 2 * rho_crit * np.sinh(dens_plot_pred_log/math.log10(math.exp(1)), dtype=np.float64)
    
    dens_plot_mean = np.mean(dens_plot, axis=0,  dtype=np.float64)
    dens_plot_std = np.std(dens_plot, axis=0, dtype=np.float64)
    dens_plot_pred_mean = np.mean(dens_plot_pred, axis=0, dtype=np.float64)
    dens_plot_pred_std = np.std(dens_plot_pred, axis=0, dtype=np.float64)

    ax.errorbar(10**logr, dens_plot_mean, yerr=dens_plot_std, capsize=3, color='teal', label='True', zorder=2)
    ax.plot(10**logr[r_mask], dens_plot_pred_mean, c='lightskyblue', lw=2, ls='--', label='Predicted', zorder=3)
    ax.fill_between(10**logr[r_mask], dens_plot_pred_mean-dens_plot_pred_std,
                    dens_plot_pred_mean+dens_plot_pred_std, fc='lightskyblue', alpha=0.3, zorder=1)
    ax.annotate('N=%s'%(len(dens_plot)), size=20, xycoords='axes fraction', xy=(0.7, 0.9), bbox=dict(boxstyle='round',fc='w'))
    ax.axvline(0.05, lw=1, c='black', ls=':')
    ax.axvline(1, lw=1, c='black', ls=':')
    
    ax.set_ylim(2.e1, 1.e8)
    ax.set_xlim(0.01, 5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$r/ R_{\rm 200c}$', fontsize=25, y=1.05)
    if (i>0):
        ax.tick_params(labelsize=22, labelleft=None, direction="in", which="both", pad=10)
    else:
        ax.tick_params(labelsize=22, direction="in", which="both", pad=10)
        ax.legend(loc='lower left', fontsize=20, ncol=1)
        ax.set_ylabel(r'$\rho$ $\rm [M_{\odot} \, kpc^{-3}]$', fontsize=25, x=1.05)
        
fig1.savefig(pdfpath + 'RF_dens_prof_simba_%s_%s_%s_30kpc.pdf'%(mod, wind, snap), format='pdf', bbox_inches='tight')
