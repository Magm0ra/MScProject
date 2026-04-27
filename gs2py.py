import xarray, re, os, glob, subprocess
import matplotlib.pyplot as plt
from numpy import exp
from numpy import log as ln
import numpy as np
from pydmd import DMD, RDMD
from pydmd.plotter import plot_summary

class GS2py:
    def __init__(
            self,
            gs2_path,
            processors
    ):
        """
        High level object for complete automation
        gs2_path : path
            location of GS2 on your device
        processors : int
            Number of processors to run GS2 on
        """
        self.gs2_path = gs2_path
        self.processors = processors
        self.data = []

    def new(
            self,
            mode,
            title,
            processors
    ):
        """
        Creates a blank data set for data storage and manipulation
        mode : string
            "single" : data from a single GS2 run
            "scan" : data from a series of GS2 runs with a varying parameter
        title : string
            Used to identify the data
        """
        if mode == "single":   # Creates single object
            self.data.append(single(title = title)) 

class single:

    def __init__(
            self,
            title = None,
            input_path = None,
            ):
        """
        Object for single run automation and data processing
        title : string
            Optional parmaeter to help identify the data
        input_path : path
            Location of input file and its name (no file extension). Not needed when part of a scan
        """
        if title != None:
            self.title = title
        if input_path != None:
            self.input_path = input_path
        self.data = None

    def run(
            self,
            gs2_path,
            processors,
            input_path = None
            ):
        """
        Carries out gs2 run
        gs2_path : path
            location of GS2 on your device
        processors : int
            Number of processors to run GS2 on
        input_path : path
            Location of input file and its name (no file extension). Only needed if part of a scan
        """
        if input_path == None:
            input_path = self.input_path
        if processors == None:
            processors = self.processors
        
        subprocess.run(f"mpirun -np {processors} "f"{gs2_path} {input_path}.in", shell=True)   # Runs GS2

        self.load(input_path)

    def load(
            self,
            output_path
            ):
        """
        Loads run data
        output_path : path
            Location of output file and its name (no file extension). Only needed if part of a scan
        """
        self.data = xarray.open_dataset(f"{output_path}.out.nc")

    def DMD(
            self,
            input_data,
            t,
            method
    ):
        """
        Performs dynamic mode decomposition on the GS2 output
        input_data : array
            Data to have DMD applied to it
        t : array
            array of time values
        method : string
            DMD method
        """
        shape = input_data.shape         
        input_data = input_data.reshape(shape[0], -1).T   # Formats the data so that DMD can be applied

        # Sets up the specified DMD method
        if method == "exact":
            dmd = DMD(svd_rank=4)
        elif method == "randomised":
            dmd = RDMD(svd_rank=4, oversampling=5) 

        dmd.fit(input_data)          # Runs DMD

        eigenvalues = dmd.eigs  # extracts eigenvalues
        t = np.mean(np.diff(t)) # calculates average timestep
        freqs, growths = [], []     # sets up empty lists for data storage
        for eigenvalue in eigenvalues:  # extracts frequencies and growth rates
            Omega = ln(eigenvalue)/(-1j * t)
            freq, growth = Omega.real, Omega.imag
            freqs.append(freq)
            growths.append(growth)
        print(f"Frequencies: {freqs}")
        print(f"Growth rates: {growths}")

if True:
    gs2_path = "~/gs2/bin/gs2"
    input_path = "Test/cyclone_base_case"
    
    obj = single()
    if True:
        obj.run(gs2_path, 6, input_path)
    
    phi = (obj.data.phi_t.isel(ri=0) + 1j*obj.data.phi_t.isel(ri=1)).values
    t = obj.data.t

    obj.DMD(phi, t, "exact")