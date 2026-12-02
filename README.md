# Overview
Example of machine learning and statistical sensitivity analysis applied to cosmological hydrodynamical simulations.

This repository contains codes developed for the paper 
"Interpretable machine learning of halo gas density profiles: a sensitivity analysis of cosmological hydrodynamical simulations"
Authors: Daniele Sorini, Sownak Bose, Mathilda Denison and Romeel Dave'

The purpose of the paper is to predict the 3D gas density profile around galaxies in numerical simulations, knowing a subset
of their properties. This is done by developing a random forest machine-learning algorithm, applied to simulations with different
physical prescriptions. The model predictions are then interpreted through Sobol sensitivity analysis, which provides insights
on the physics driving galaxy formation.

This repository complements the Code Deep Dive "Interpretable machine learning of halo gas density profiles" on the DiRAC 
training academy.

# Codes

RF_dens_prof_simba.py: Python script that develops the random forest algorithm from the data of the Simba cosmological simulation.

Sobol_RF_simba.py: Python script that analyses the predictions of the random forest algorithm by applying Sobol sensitivity to
                   variants of the Simba cosmological simulation with different physical prescriptions.

