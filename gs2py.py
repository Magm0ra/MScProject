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
            self.data.append(GS2_single(title = title)) 

class GS2_single:

    def __init__(
            self,
            title = None,
            input_file = None,
            input_path = None,
            input_data = None
            ):
        """
        Object for single GS2 run automation and data processing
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

        self.DMD_data = []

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

    def input_load(
            self,
            output=False
            ):
        """
        Loads input data
        """
        if output:
            print(f"Loading {self.input_path}{self.input_file}.in")
        self.input_data = open(f"{self.input_path}{self.input_file}.in", "r")


    def output_load(
            self,
            output=True
            ):
        """
        Loads output data
        """
        if output:
            print(f"Loading {self.input_path}{self.input_file}.out.nc")
        self.data = xarray.open_dataset(f"{self.input_path}{self.input_file}.out.nc")

    def DMD_load(
            self,
            filename,
            number=0
    ):
        """
        Loads DMD data
        filename : str
            Name of the DMD file to load.
        number : int
            Index number of the output file to load. Default is 0.
        """
        
        print(f"Loading {self.input_path}{filename}.dmd")
        self.DMD_data.append(DMD_single(parent=self))
        self.DMD_data[-1].load(number=number)



    def DMD(
            self,
            method,
            svd_rank=0,
            oversampling=5,
            start_crop=0,
            end_crop=0,
            timestep=1,
            save=False,
            output=False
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
        output : bool
            Whether DMD results and other info should be printed or just stored.
        """
        count = 1
    
        for i in [0,1]:
            if type(method) == str:
                method = [method] * count
            elif i == 0:
                count = len(method)
            if type(svd_rank) == int:
                svd_rank = [svd_rank] * count
            elif i == 0:
                count = len(svd_rank)
            if type(oversampling) == int:
                oversampling = [oversampling] * count
            elif i == 0:
                count = len(oversampling)
            if type(start_crop) == float:
                start_crop = [start_crop] * count
            elif i == 0:
                count = len(start_crop)
            if type(end_crop) == float:
                end_crop = [end_crop] * count
            elif i == 0:
                count = len(end_crop)
            if type(timestep) == int:
                timestep = [timestep] * count
            elif i == 0:
                count = len(timestep)

        j = len(self.DMD_data) - 1
        for i in range(count):
                    self.DMD_data.append(DMD_single(parent=self))
                    self.DMD_data[i + j].run(method=method[i], svd_rank=svd_rank[i], oversampling=oversampling[i], start_crop=start_crop[i], end_crop=end_crop[i], timestep=timestep[i], save=save, output=output)
        
            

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
        #print(self.DMD_data[0])
        #print(self.DMD_data)
        #a = [obj.freqs for obj in self.DMD_data]
        #print(a)
        if param == "time":
            return [self.t]
        elif param == "omega":
            return [DMD_data.freqs for DMD_data in self.DMD_data][0]
        elif param == "lambda":
            return [DMD_data.growth_rates for DMD_data in self.DMD_data][0]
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
        
class DMD_single:

    def __init__(
            self,
            title = None,
            parent=None
            ):
        """
        Object for single DMD run automation and data processing
        title : string
            Optional parmaeter to help identify the data.
        parent : GS2_single
            The GS2_single object that this DMD_single object is associated with.
        """

        self.title = title
        self.parent = parent
        
        self.dmd_params = ["", "", ""]  # DMD parameters.

        self.freqs = None           # Mode frequencies
        self.growth_rates = None    # Mode growth rates

    def run(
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
    
            print(f"Running DMD for {self.parent.input_file}")
    
            self.dmd_params = [method, svd_rank, oversampling, start_crop, end_crop, timestep]
    
            start_crop = int(start_crop * len(self.parent.data.t) // 1)                    # Calculates index to crop start of data
            end_crop = int(len(self.parent.data.t) - end_crop * len(self.parent.data.t) // 1)     # Calculates index to crop end of data
    
            input_data = (self.parent.data.phi_t.isel(ri=0) + 1j*self.parent.data.phi_t.isel(ri=1)).values    # Extracts the complex data from xarray dataset
            input_data = input_data[start_crop:end_crop]    # Crops the data to the specified region
            input_data = input_data[::timestep]   # Only includes every n'th data point
            input_data = input_data[:-1,0,0,:]
            t = self.parent.data.t[:-1]
            t = t[start_crop:end_crop]
            t = t[::timestep]
            shape = input_data.shape 
            input_data = input_data.reshape(shape[0], -1).T   # Formats the data so that DMD can be applied
            if output:
                print(f"Input data shape: {input_data.shape}")
                print(f"Time shape: {t.shape}")
                print(f"Start crop: {start_crop}, End crop: {end_crop}, Timestep: {timestep}")
    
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
                    if not os.path.exists(f"{self.parent.input_path}{self.parent.input_file}_{i}.dmd"):
                        with open(f"{self.parent.input_path}{self.parent.input_file}_{i}.dmd", "w") as file:
                            file.write(f"Method: {method}\n")
                            file.write(f"Svd rank: {svd_rank}\n")
                            file.write(f"Oversampling: {oversampling}\n")
                            file.write(f"Start crop: {self.dmd_params[3]}\n")
                            file.write(f"End crop: {self.dmd_params[4]}\n")
                            file.write(f"Timestep: {self.dmd_params[5]}\n")
                            file.write(f"Frequencies: {freqs}\n")
                            file.write(f"Growth rates: {growths}\n")
                        i = -1
                    else:
                        i += 1
    def load(
            self,
            number=0
            ):
            """
            Loads DMD data
            number : int
                Index number of the output file to load. Default is 0.
            """
            if os.path.exists(f"{self.parent.input_path}{self.parent.input_file}_{number}.dmd"):
                with open(f"{self.parent.input_path}{self.parent.input_file}_{number}.dmd", "r") as file:
                    safe_env = {"np": np, "float64": np.float64}
                    lines = file.readlines()
                    self.dmd_params = [lines[0].split(":")[1].strip(), int(lines[1].split(":")[1]), 
                                       int(lines[2].split(":")[1]), float(lines[3].split(":")[1]), float(lines[4].split(":")[1]), int(lines[5].split(":")[1])]
                    self.freqs = eval(lines[6].split(":")[1].strip(), {"__builtins__": None}, safe_env)
                    self.growth_rates = eval(lines[7].split(":")[1].strip(), {"__builtins__": None}, safe_env)
            else:
                print(f"No DMD data found for {self.parent.input_path}{self.parent.input_file}_{number}.dmd")

class scan:

    def __init__(
            self,
            title = None,
            input_file = None,
            input_path = None,
            input_data = None
            ):
        """
        Object for multiple run automation and data processing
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
            self.data.append(GS2_single(input_data=self.input_data, input_path=self.input_path))
            self.data[i].change_input(params=[[parameter_name, parameter_values[i]]])
            self.data[i].run(gs2_path=gs2_path, processors=processors)


    def load(
            self,
            filename,
            mult=1
            ):
        """
        Loads GS2 outputs.
        parameters : list
            Parameters in the file names to be loaded. E.g. ["beta", "ntheta"]
        filename : str
            Name of the file to be loaded.
        mult : int
            Number of new objects to contain run data. Useful for comapring DMD results for the same simulation outputs.
        """
        for i in range(mult):
            self.data.append(GS2_single(input_file=filename, input_path=self.input_path))
            if self.data[i].input_data == None:
                            self.data[i].input_load(output=False)
            self.data[i].load()


    def scan_load(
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
            print(f"Loading {self.input_path}{file}.in | {i+1} out of {len(files)} |")
            self.data.append(GS2_single(input_file=file, input_path=self.input_path))
            if self.data[i].input_data == None:
                self.data[i].input_load(output=False)
            self.data[i].output_load(output=False)

    def DMD_scan_load(
            self,
            parameters,
            number=0):
        """
        Loads DMD data
        parameters : list
            Parameters in the file names to be loaded. E.g. ["beta", "ntheta"]
        number : int
            Index number of the output file to load. Default is 0.
        """
        files = []
        
        for filename in os.listdir(self.input_path):
            found = True
            for parameter in parameters:
                if parameter not in filename:
                    found = False
            if found == True and f"_{number}.dmd" in filename:
                files.append(filename[:-4]) 

        for i, file in enumerate(files):
            self.data.append(GS2_single(input_file=file[:-2], input_path=self.input_path))
            if self.data[i].input_data == None:
                self.data[i].input_load(output=False)
            self.data[i].DMD_load(number=number, filename=file)
    
    def DMD(
            self,
            method,
            svd_rank=0,
            oversampling=5,
            start_crop=0,
            end_crop=0,
            timestep=1,
            save=False,
            output=False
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
        output : bool
            Whether DMD results and other info should be printed or just stored.
        """

        for run in self.data:
            run.DMD(method=method, svd_rank=svd_rank, oversampling=oversampling, start_crop=start_crop, end_crop=end_crop, timestep=timestep, save=save, output=output)
        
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
                ax.plot(x_vals, y_vals, label=f"Instability {i}", marker="", linestyle="-")
                i += 1
        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        
        return fig, ax


if True:
    gs2_path = "~/gs2/bin/gs2"
    input_path = "Test_1/"
    input_file = "cyclone_base_case"


    if False:
        input_file = "input_beta0.02"
        data = GS2_single(input_file=input_file, input_path=input_path)
        data.output_load(output=False)
        data.DMD(method="exact", svd_rank=0, start_crop=0.0, end_crop=0.0, timestep=1, save=False, output=True)

    if True:
        data = scan(input_file=input_file, input_path=input_path)
        if False:
            print("Running GS2")
            num = 100
            data.run(gs2_path=gs2_path, parameter_name="beta", processors=4, parameter_values=np.linspace(0, 0.05, num=(num+1))[1:])
        if False:
            print("Running DMD")
            data.scan_load(parameters=["beta"])
            data.sort(parameter="beta")
            data.DMD("exact", svd_rank=6, start_crop=0.1, end_crop=0.1, timestep=10, save=True)
        if False:
                print("Running DMD")
                data.load(filename="input_beta0.02")
                data.DMD("exact", svd_rank=0, start_crop=0.0, end_crop=0.0, timestep=1, save=False, output=True)
        if True:
            print("Loading data")
            data.DMD_scan_load(parameters=["beta"])
            data.sort(parameter="beta")
            print("Graphing data")
            fig, ax = data.graph(x_param="beta", y_param="lambda", y_min=0, y_max=3)
            plt.legend()
            plt.show()