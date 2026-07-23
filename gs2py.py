import xarray, re, os, glob, subprocess, io
import matplotlib.pyplot as plt
#from matplotlib.pyplot import 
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
            location of GS2 on your device,
        processors : int
            Number of processors to run GS2 on.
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
            "single" : data from a single GS2 run.
            "scan" : data from a series of GS2 runs with a varying parameter.
        title : string
            Used to identify the data
        """
        if mode == "single":   # Creates single object
            self.data.append(single(title = title)) 

class single:

    def __init__(
            self,
            title = None,
            input_file = None,
            input_path = None,
            input_data = None
            ):
        """
        Object for single run automation and data processing
        title : string
            Optional parmaeter to help identify the data.
        input_file : str
            Input file name without the file extension. Not needed when part of a scan.
        input_path : path
            Location of the folder containing the input file, which will become the location outputs are saved to and loaded from.
        input_data : file
            The input data. Used to generate a new input file as part of a scan.
        """

        self.title = title
        self.input_file = input_file
        self.input_path = input_path
        self.input_data = input_data
        
        self.data = None
        self.params = None
        self.dmd_params = ["", "", ""]

        self.freqs = None           # Mode frequencies
        self.growth_rates = None    # Mode growth rates

    def run(
            self,
            gs2_path,
            processors=1,
            ):
        """
        Carries out gs2 run
        gs2_path : path
            location of GS2 on your device.
        processors : int
            Number of processors to run GS2 on.
        """
        
        if processors == None:
            processors = self.processors
        print(f"{self.input_path}{self.input_file}")
        subprocess.run(f"mpirun -np {processors} "f"{gs2_path} {self.input_path}{self.input_file}.in", shell=True)   # Runs GS2

        self.load()

    def load(
            self,
            ):
        """
        Loads run data
        """
        print(f"Loading {self.input_path}{self.input_file}.in")
        self.input_data = open(f"{self.input_path}{self.input_file}.in", "r")
        self.data = xarray.open_dataset(f"{self.input_path}{self.input_file}.out.nc")

    def DMD_load(
            self,
            number = 0
            ):
        """
        Loads run data
        number : int
            Index number of the output file to load. Default is 0.
        """
        if os.path.exists(f"{self.input_path}{self.input_file}_{number}.dmd"):
            with open(f"{self.input_path}{self.input_file}_{number}.dmd", "r") as file:
                safe_env = {"np": np, "float64": np.float64}
                lines = file.readlines()
                self.dmd_params = [lines[0].split(":")[1].strip(), int(lines[1].split(":")[1]), 
                                   int(lines[2].split(":")[1]), int(lines[3].split(":")[1]), int(lines[4].split(":")[1]), int(lines[5].split(":")[1])]
                self.freqs = eval(lines[3].split(":")[1].strip(), {"__builtins__": None}, safe_env)
                self.growth_rates = eval(lines[4].split(":")[1].strip(), {"__builtins__": None}, safe_env)
        else:
            print(f"No DMD data found for {self.input_path}{self.input_file}_{number}.dmd")



    def DMD(
            self,
            method,
            svd_rank=0,
            oversampling=5,
            start_crop=0,
            end_crop=0,
            timestep=1,
            output=False,
            save=False
    ):
        """
        Performs dynamic mode decomposition on the GS2 output
        method : string
            DMD method.
        svd_rank : int
            Svd rank.
        oversampling : int
            Oversamling value.
        start_crop : int
            Index to crop the start of the data.
        end_crop : int
            Index to crop the end of the data.
        timestep : int
            Only includes every n'th data point.
        output : bool
            Whether DMD results should be printed or just stored.
        save : bool
            Whether to save the DMD results as a .dmd file.
        """

        print(f"Running DMD for {self.input_file}")

        self.dmd_params = [method, svd_rank, oversampling, start_crop, end_crop, timestep]

        start_crop = int(start_crop * len(self.data.t) // 1)                    # Calculates index to crop start of data
        end_crop = int(len(self.data.t) - end_crop * len(self.data.t) // 1)     # Calculates index to crop end of data

        input_data = (self.data.phi_t.isel(ri=0) + 1j*self.data.phi_t.isel(ri=1)).values    # Extracts the complex data from xarray dataset
        input_data = input_data[start_crop:end_crop]    # Crops the data to the specified region
        input_data = input_data[::timestep]   # Only includes every n'th data point
        input_data = input_data[:-1,0,0,:]
        t = self.data.t[:-1]
        t = t[start_crop:end_crop]
        t = t[::timestep]
        shape = input_data.shape 
        input_data = input_data.reshape(shape[0], -1).T   # Formats the data so that DMD can be applied

        # Sets up the specified DMD method
        if method == "exact":
            dmd = DMD(svd_rank=svd_rank, exact=True)
        elif method == "randomised":
            dmd = RDMD(svd_rank=svd_rank, oversampling=oversampling) 

        dmd.fit(input_data)          # Runs DMD

        eigenvalues = dmd.eigs  # Extracts eigenvalues
        t = np.mean(np.diff(t)) # Calculates average timestep
        freqs, growths = [], []     # Sets up empty lists for data storage
        for eigenvalue in eigenvalues:  # Extracts frequencies and growth rates
            Omega = ln(eigenvalue)/(-1j * t)
            freq, growth = Omega.real, Omega.imag
            freqs.append(freq)
            growths.append(growth)
        
        self.freqs = freqs
        self.growth_rates = growths

        if output:
            print(f"Frequencies: {freqs}")
            print(f"Growth rates: {growths}")

        if save:
            i = 0
            while i > -1:
                if not os.path.exists(f"{self.input_path}{self.input_file}_{i}.dmd"):
                    with open(f"{self.input_path}{self.input_file}_{i}.dmd", "w") as file:
                        file.write(f"Method: {method}\n")
                        file.write(f"Svd rank: {svd_rank}\n")
                        file.write(f"Oversampling: {oversampling}\n")
                        file.write(f"Start crop: {self.dmd_params[3]}\n")
                        file.write(f"End crop: {self.dmd_params[4]}\n")
                        file.write(f"Timestep: {self.dmd_params[5]}\n")
                        file.write(f"Frequencies: {freqs}\n")
                        file.write(f"Growth rates: {growths}\n")
                    i = -i
                else:
                    i += 1

    def change_input(
            self,
            params
            ):
        """
        Creates a new input file with modified input parameters
        params : array
            Contains parameter names and values in the form [["parameter", value], ...]
        """
        self.params = params

        new_name = "input"
        for param in self.params:
            new_name = str(new_name) + "_" + str(param[0]) + str(param[1])


        def change_values(self,
                          file,
                          newfile
                          ):
            """
            Local function which handles the changeing of parameters
            """
            file.seek(0)    
            for line in file:
                for param in self.params:
                    match = re.search(f"{param[0]} = ", line)
                    if match:
                        newline = f"  {param[0]} = {param[1]}\n"
                        newfile.write(line.replace(line, newline))
                    else:
                        newfile.write(line)

        

        with open(self.input_path + new_name + ".in", "w") as newfile:
            if self.input_data == None:     # opens existing input file to make new input file
                with open(f"{self.input_path}{self.input_file}.in", "r") as file:
                    change_values(self, file, newfile)
            else:                           # uses existing file data to make new input file
                change_values(self, self.input_data, newfile)

        self.input_file = new_name
        self.input_data = newfile

    def find_data(self,
                  param):
        """
        Returns the data for a given parameter
        param : str
            Parameter to find the data for.
        """
            
        if param == "time":
            return [self.t]
        elif param == "omega":
            return self.freqs
        elif param == "lambda":
            return self.growth_rates
        elif param == "timestep":
            return [self.dmd_params[5]]
        else:
            if self.params != None:
                for name, value in self.params:
                    if name == param:
                        return value
            file = self.input_data
            file.seek(0)    
            for line in file:
                match = re.search(f"{param} = ", line)
                if match:
                    if "!" in line:
                        line = line.split("!")[0]
                    line = line.split("=")[1]
                    return [float(line.strip())]
            print("Parameter not found")
        
                

class scan:

    def __init__(
            self,
            title = None,
            input_file = None,
            input_path = None,
            input_data = None
            ):
        """
        Object for single run automation and data processing
        title : string
            Optional parmaeter to help identify the data.
        input_file : str
            Input file name without the file extension. Not needed if input file is given.
        input_path : path
            Location of the folder containing the input file. Not needed if input file is given.
        input_data : file
            The input data. Not needed if input path and file are given.
        """

        self.input_file = None
        self.input_path = None

        self.dmd_params = ["", "", ""]

        self.title = title
        if input_file != None and input_path != None:
            self.input_file = input_file
            self.input_path = input_path
        self.input_data = input_data
        
        self.data = []

    def run(
            self,
            gs2_path,
            parameter_name,
            parameter_values,
            processors = 1
            ):
        """
        Carries out gs2 runs
        gs2_path : path
            location of GS2 on your device.
        parameter_name : str
            Name of parameter being changed.
        parameter_values : list
            Paramter values.
        processors : int
            Number of processors to run GS2 on.
        """

        if self.input_data == None:
            with open(self.input_path + self.input_file + ".in", "r") as newfile:
                self.input_data = io.StringIO(newfile.read())
        for i, value in enumerate(parameter_values):
            self.data.append(single(input_data=self.input_data, input_path=self.input_path))
            self.data[i].change_input(params=[[parameter_name, parameter_values[i]]])
            self.data[i].run(gs2_path=gs2_path, processors=processors)


    def load(
            self,
            filename,
            mult=1
            ):
        """
        Loads single run data.
        parameters : list
            Parameters in the file names to be loaded. E.g. ["beta", "ntheta"]
        filename : str
            Name of the file to be loaded.
        mult : int
            Number of new objects to contain run data. Useful for comapring DMD results for the same simulation outputs.
        """
        for i in range(mult):
            self.data.append(single(input_file=filename, input_path=self.input_path))
            self.data[i].load()


    def batch_load(
        self,
        parameters
        ):
        """
        Loads run data
        parameters : list
            Parameters in the file names to be loaded. E.g. ["beta", "ntheta"]
        """

        files = []
        
        for filename in os.listdir(self.input_path):
            found = True
            for parameter in parameters:
                if parameter not in filename:
                    found = False
            if found == True and ".out.nc" in filename:
                files.append(filename[:-7]) 

        for i, file in enumerate(files):
            self.data.append(single(input_file=file, input_path=self.input_path))
            self.data[i].load()

    def DMD_batch_load(
            self,
            parameters):
        """
        Loads DMD data
        parameters : list
            Parameters in the file names to be loaded. E.g. ["beta", "ntheta"]
        """
        files = []
        
        for filename in os.listdir(self.input_path):
            found = True
            for parameter in parameters:
                if parameter not in filename:
                    found = False
            if found == True and ".dmd" in filename:
                files.append(filename[:-4]) 

        for i, file in enumerate(files):
            self.data.append(single(input_file=file, input_path=self.input_path))
            self.data[i].DMD_load()
    
    def DMD(
            self,
            method,
            svd_rank=0,
            oversampling=5,
            start_crop=0,
            end_crop=0,
            timestep=1,
            save=False
    ):
        """
        Performs dynamic mode decomposition on the GS2 output. Lists or arrays of values can be passed in to scan over multiple values of a parameter.
        method : str
            DMD method.
        svd_rank : int
            Svd rank.
        oversampling : int
            Oversamling value.
        timestep : int
            Only includes every n'th data point.
        save : bool
            Whether to save the DMD results as a .dmd file.
        """
        if type(method) == str:
            method = [method] * len(self.data)
        if type(svd_rank) == int:
            svd_rank = [svd_rank] * len(self.data)
        if type(oversampling) == int:
            oversampling = [oversampling] * len(self.data)
        if type(start_crop) == float:
            start_crop = [start_crop] * len(self.data)
        if type(end_crop) == float:
            end_crop = [end_crop] * len(self.data)
        if type(timestep) == int:
            timestep = [timestep] * len(self.data)

        print(method, svd_rank, oversampling, start_crop, end_crop, timestep)
        for i, obj in enumerate(self.data):
            obj.DMD(method=method[i], svd_rank=svd_rank[i], oversampling=oversampling[i], start_crop=start_crop[i], end_crop=end_crop[i], timestep=timestep[i], save=save)

    def sort(
            self,
            parameter
            ):
        """
        Sorts the data based on a parameter value.
        parameter : str
            Parameter to sort the data by.
        """

        

        self.data.sort(key=lambda x: x.find_data(parameter))

    def graph(
            self,
            x_param,
            y_param,
            x_min = None,
            x_max = None,
            y_min = None,
            y_max = None,
            ax = None,
            fig = None,
            color = None
    ):
        """
        Plots the data and returns the figure and axis objects.
        x_param : str
            Parameter to be displayed on the x axis.
        y_param : str
            Parameter to be displayed on the y axis.
        x_min : int
            Minimum x index to be displayed on the graph.
        x_max : int
            Maximum x index to be displayed on the graph.
        y_min : int
            Minimum y index to be displayed on the graph.
        y_max : int
            Maximum y index to be displayed on the graph.
        ax : subplot
            Allows data to be added to an existing graph.
        color : str
            Colour of the line on the graph.
        """
        if ax == None or fig == None:
            fig, ax = plt.subplots()

        x = []; y = []
        for run in self.data:
            x.append(run.find_data(x_param))
            y.append(run.find_data(y_param))
        x = [list(item) for item in zip(*x)]
        y = [list(item) for item in zip(*y)]
        x = x[x_min:x_max] if x_min != None and x_max != None else x
        y = y[y_min:y_max] if y_min != None and y_max != None else y
        i = 1
        for x_vals in x:
            for y_vals in y:
                ax.plot(x_vals, y_vals, label=f"Instability {i}", marker="+", linestyle="")
                i += 1
        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        
        return fig, ax


if True:
    gs2_path = "~/gs2/bin/gs2"
    input_path = "Test3_DataLocation/"
    input_file = "cyclone_base_case"


    if False:
        obj1 = single(input_path=input_path, input_file=input_file)
        process = 2
        if process == 1:
            obj1.run(gs2_path, 6)
        if process == 2:
            input_file = "input_beta0.02"
            obj1.input_file = input_file
            obj1.input_path = input_path
            obj1.load()
            obj1.DMD("exact", svd_rank=6, start_crop=0.2, end_crop=0.2, save=True)
        if process == 3:
            input_file = "input_beta0.02"
            obj1.input_file = input_file
            obj1.input_path = input_path
            obj1.load()
            #fig, ax = obj1.graph(x_param="time", y_param="omega", y_min=0, y_max=3)
            #plt.legend()
            #plt.show()


    if True:
        data = scan(input_file=input_file, input_path=input_path)
        process = 2
        if False:
            print("Running GS2")
            num = 20
            data.run(gs2_path=gs2_path, parameter_name="beta", processors=4, parameter_values=np.linspace(0, 0.05, num=(num+1)))
        if True:
            print("Running DMD")
            data.load(filename="input_beta0.02", mult=4)
            data.DMD("exact", svd_rank=6, start_crop=0.0, end_crop=0.0, timestep=[1, 10, 15, 30], save=False)
        if True:
            print("Loading data")
            data.sort(parameter="timestep")
            fig, ax = data.graph(x_param="timestep", y_param="omega", y_min=0, y_max=1)
            plt.legend()
            plt.show()



    if False:
        obj = single(input_path=input_path, input_file="input_beta0.02")
        if False:
            obj.change_input([["beta", 0.05]])
        if False:
            obj.run(gs2_path, 6)
        if True:
            obj.load()
            obj.DMD("exact", svd_rank=6, start_crop=0, end_crop=0, timestep=1, save=False)
            obj.DMD("exact", svd_rank=6, start_crop=0, end_crop=0, timestep=10, save=False)
            obj.DMD("exact", svd_rank=6, start_crop=0, end_crop=0, timestep=30, save=False)

        if False:
            #phi = (obj.data.phi_t.isel(ri=0) + 1j*obj.data.phi_t.isel(ri=1)).values
            #t = obj.data.t

            obj.DMD("exact")
    
    if False:
        obj1 = single(input_path=input_path, input_file=input_file)
        obj1.change_input([["nwrite", 1]])

        #obj1.run(gs2_path, 6)
        obj1.load(f"{obj1.input_path}{obj1.input_file}")
        obj1.DMD("exact")

        print("---")
        obj2 = single(input_path=input_path, input_file=input_file)
        obj2.change_input([["nwrite", 5]])

        #obj2.run(gs2_path, 6)
        obj2.load(f"{obj2.input_path}{obj2.input_file}")
        obj2.DMD("exact")

        print("---")
        obj3 = single(input_path=input_path, input_file=input_file)
        obj3.change_input([["nwrite", 10]])

        #obj3.run(gs2_path, 6)
        obj3.load(f"{obj3.input_path}{obj3.input_file}")
        obj3.DMD("exact")