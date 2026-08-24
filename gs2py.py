import xarray, re, os, glob, subprocess, io, matplotlib
import matplotlib.pyplot as plt
#from matplotlib.pyplot import 
from numpy import exp
from numpy import log as ln
import numpy as np
from pydmd import DMD, RDMD
from pydmd.plotter import plot_summary
import matplotlib.colors as clr
from scipy.optimize import linear_sum_assignment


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
        
        #print(f"Loading {self.input_path}{filename}.npz")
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
            output=False,
            prev_modes=None,
            bias=None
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
        prev_modes : GS2_single object
            Previous DMD_single object to use for mode comparison.
        bias : float
            Used for mode comparison. Biases comparisons against less dominant modes the higher the value is.
        """
        count = 1


        method, svd_rank, oversampling, start_crop, end_crop, timestep = [[param] if type(param) in [int, float, str] 
                                                                          else param for param in [method, svd_rank, oversampling, start_crop, end_crop, timestep]]
        
        count = max(len(method), len(svd_rank), len(oversampling), len(start_crop), len(end_crop), len(timestep))
        method, svd_rank, oversampling, start_crop, end_crop, timestep = [param * count if len(param) == 1 
                                                                          else param for param in [method, svd_rank, oversampling, start_crop, end_crop, timestep]]

        j = len(self.DMD_data) - 1 if len(self.DMD_data) > 0 else 0
        for i in range(count):
                    self.DMD_data.append(DMD_single(parent=self))
                    self.DMD_data[i + j].run(method=method[i], svd_rank=svd_rank[i], oversampling=oversampling[i], start_crop=start_crop[i], end_crop=end_crop[i], 
                                             timestep=timestep[i], save=save, output=output, prev_modes=prev_modes.DMD_data[i + j] if prev_modes != None else None,
                                             bias=bias)
        
    def mode_detect(
            self,
            prev_modes,
            bias,
            number=0
            ):
        self.DMD_data[number].mode_detect(prev_modes=prev_modes.DMD_data[number], bias=bias)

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

    def read(self):
        for data in self.DMD_data:
            print(f"Params: {data.dmd_params}")
            print(f"{len(data.freqs)} modes")

    def find_data(self,
                  param,
                  number=0):
        """
        Returns the data for a given parameter
        param : str
            Parameter to find the data for.
        number : int
            Used when extracting DMD data.
        """
        if param == "time":
            return [self.t]
        elif param == "omega":
            return [DMD_data.freqs for DMD_data in self.DMD_data][number]
        elif param == "lambda":
            return [DMD_data.growth_rates for DMD_data in self.DMD_data][number]
        elif param == "timestep":
            return [self.DMD_data[number].dmd_params[5]]
        elif param == "SVD_rank":
            return [self.DMD_data[number].dmd_params[1]]
        elif param == "start_crop":
            return [self.DMD_data[number].dmd_params[3]]
        elif param == "end_crop":
            return [self.DMD_data[number].dmd_params[4]]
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
            print(f"Parameter {param} not found for file {self.input_file}")
        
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
        self.modes = None           # Eigenmodes

        self.sorted = False
        self.bias = None
        self.order = []

    def __str__(self):
        print(f"method={self.dmd_params[0]}")
        print(f"svd_rank={self.dmd_params[1]}")
        print(f"oversampling={self.dmd_params[2]}")
        print(f"start_crop={self.dmd_params[3]}")
        print(f"end_crop={self.dmd_params[4]}")
        print(f"timestep={self.dmd_params[5]}")
        print(f"sorted={self.sorted}")
        print(f"bias={self.bias}")

    def run(
                self,
                method,
                svd_rank=0,
                oversampling=5,
                start_crop=0,
                end_crop=0,
                timestep=1,
                output=False,
                save=False,
                prev_modes = None,
                bias = 1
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
            prev_modes : DMD_single object
                Previous DMD_single object to use for mode comparison.
            bias : float
                Used for mode comparison. Biases comparisons against less dominant modes the higher the value is.
            """
    
            print(f"Running DMD for {self.parent.input_file}")
            print(f"DMD: {self.dmd_params}")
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
            for i, eigenvalue in enumerate(eigenvalues):  # Extracts frequencies and growth rates
                Omega = ln(eigenvalue)/(-1j * t)
                freq, growth = Omega.real, Omega.imag
                freqs.append(freq)
                growths.append(growth)
                self.order.append(i)
            

            modes = dmd.modes
            #n_theta = input_data.shape[0]
            #print(f"Modes shape: {modes.shape}, n_theta: {n_theta}")
            #mode1 = dmd.modes[:,0].reshape(n_theta)
            #mid_idx = np.argmin(np.abs(mode1))

            
            self.freqs = freqs
            self.growth_rates = growths
            self.modes = modes
            
            if prev_modes is not None:
                self.mode_detect(prev_modes, bias)
            

            if output:
                print(f"Frequencies: {freqs}")
                print(f"Growth rates: {growths}")
    
            if save:
                self.save()
    
    def save(self,
             ):
        '''
        Saves DMD results
        '''
        print(f"Saving: {self.dmd_params}")
        i = 0
        while i > -1:
            if not os.path.exists(f"{self.parent.input_path}{self.parent.input_file}_{i}.npz"):
                filename = f"{self.parent.input_path}{self.parent.input_file}_{i}.npz"
                np.savez_compressed(
                    filename,

                    # Data on mode identification/sorting
                    sorted=self.sorted,     # Whether mode identification has been applied
                    bias=self.bias,         # The bias against swapping mode order
                    order=self.order,       # Order of modes in terms of indexes of the pre-sorted modes

                    # DMD output data
                    modes=self.modes,    # Mode data
                    freqs=self.freqs,    # Frequencies
                    growths=self.growth_rates,# Growth rates

                    # DMD input parameters
                    method=self.dmd_params[0],      # DMD method
                    svd_rank=self.dmd_params[1],    # SVD rank
                    oversampling=self.dmd_params[2],# Oversampling value
                    start_crop=self.dmd_params[3],  # Percentage of data cropped off the start
                    end_crop=self.dmd_params[4],    # Percentage of data cropped off the end
                    timestep=self.dmd_params[5]     # DMD time step
                )
                i = -1
            else:
                i += 1
            
    def mode_detect(
            self,
            prev_modes,
            bias
            ):
        """
        Sorts DMD data, ensuring mode consistency
        prev_modes : DMD_single obj
            The previous run's DMD obejct containing mode data.
        bias : float
            Biases mode comparison against swapping modes around. A value between 1 and 2 is advised.
        """
        # Sets initial values
        growths = self.growth_rates
        freqs = self.freqs
        modes = self.modes

        # Applies previous sorting order to current modes
        freqs = [freqs[arg] for arg in prev_modes.order]
        growths = [growths[arg] for arg in prev_modes.order]

        n_modes = modes.shape[1]    # Number of modes
        rankings = []               # List that contains the differences between mode frequencies and growth rates
        for i in range(n_modes):
            comparisons = [[], []]      # [Growth rate differences, Frequency differences]
            for j in range(n_modes):
                comparisons[0].append((np.abs(freqs[j] - prev_modes.freqs[i])))             # Frequency differences
                comparisons[1].append((np.abs(growths[j] - prev_modes.growth_rates[i])))    # Growth rate differences
            freq_max = max(comparisons[0])
            growth_max = max(comparisons[1])

            # Normalising difference scores
            comparisons[0] = [x / freq_max for x in comparisons[0]]
            comparisons[1] = [x / growth_max for x in comparisons[1]]

            rankings.append([np.average(x) for x in zip(comparisons[0], comparisons[1])])

        # Apply bias
        bias_list = [[bias ** (np.abs(i-j)) for i in range(n_modes)] for j in range(n_modes)]
        rankings = [[i * j for i, j in zip(rank_row, bias_row)] for rank_row, bias_row in zip(rankings, bias_list)]

        # Calculate new mode order
        row_ind, col_ind = linear_sum_assignment(rankings)
        link = col_ind  # Links previous and current modes

        # Save the data
        self.freqs = [freqs[arg] for arg in link]
        self.growth_rates = [growths[arg] for arg in link]
        self.modes = modes
        self.order = [prev_modes.order[arg] for arg in link]
        self.sorted = True
        

    
    def load(
            self,
            number=0
            ):
            """
            Loads DMD data
            number : int
                Index number of the output file to load. Default is 0.
            """
            filepath = f"{self.parent.input_path}{self.parent.input_file}_{number}.npz"
            if os.path.exists(filepath):
                loaded_data = np.load(filepath)
                self.modes = loaded_data["modes"]        # Complex array of shape (N_space, N_modes)
                self.freqs = loaded_data["freqs"]        # Real frequencies
                self.growth_rates = loaded_data["growths"]    # Real growth rates

                # Extract metadata
                self.order = loaded_data["order"]
                method = str(loaded_data["method"])
                svd_rank = int(loaded_data["svd_rank"])
                oversampling = int(loaded_data["oversampling"])
                start_crop = int(loaded_data["start_crop"])
                end_crop = int(loaded_data["end_crop"])
                timestep = int(loaded_data["timestep"])
                self.dmd_params = [method, svd_rank, oversampling, start_crop, end_crop, timestep]
                #print(f"For {i}: {self.dmd_params}")

                # Close the file object when done
                loaded_data.close()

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

        if len(self.data) != 0:
            for i, data in enumerate(self.data):
                if self.data[i].input_data == None:
                    self.data[i].input_load(output=False)
                self.data[i].DMD_load(number=number, filename=f"{data.input_file}_{number}.npz")
        else:
            for filename in os.listdir(self.input_path):
                found = True
                for parameter in parameters:
                    if parameter not in filename:
                        found = False
                if found == True and f"_{number}.npz" in filename:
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
            output=False,
            mode_verification=False,
            bias=1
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
        mode_verification : bool
            Whether to verify the modes by comparing them to the previous DMD results.
        bias : float
            Used for mode comparison. Biases comparisons against less dominant modes the higher the value is.
        """

        for i, run in enumerate(self.data):
            run.DMD(method=method, svd_rank=svd_rank, oversampling=oversampling, start_crop=start_crop, end_crop=end_crop, timestep=timestep, save=save,
                     output=output, prev_modes=self.data[i-1] if i > 0 and mode_verification else None, bias=bias)

    def mode_detect(
            self,
            bias=1,
            number=0
    ): 
        for i, run in enumerate(self.data[1:]):
            run.mode_detect(prev_modes=self.data[i], bias=bias, number=number)
    
    def sort(
            self,
            parameter,
            number=0
            ):
        """
        Sorts the data based on a parameter value.
        parameter : str
            Parameter to sort the data by.
        """

        self.data.sort(key=lambda x: x.find_data(parameter, number))

    def find_data(
            self,
            param
    ):
        data = []
        for run in self.data:
            data.append(np.array(run.find_data(param)))
        return data

    def graph(
            self,
            fig,
            ax,
            x_param,
            y_param,
            x_min = None,
            x_max = None,
            y_min = None,
            y_max = None,
            color = None
    ):
        """
        Plots the data and returns the figure and axis objects.
        fig : figure object
        ax : axes object
            Used for graph drawing.
        x_param : list [str, int]
            Parameter to be displayed on the x axis, and the index of the DMD object (only needed for DMD parameters).
        y_param : str [str, int]
            Parameter to be displayed on the x axis, and the index of the DMD object (only needed for DMD parameters).
        x_min : int
            Minimum x index to be displayed on the graph.
        x_max : int
            Maximum x index to be displayed on the graph.
        y_min : int
            Minimum y index to be displayed on the graph.
        y_max : int
            Maximum y index to be displayed on the graph.
        color : str
            Colour of the line on the graph. Can be a colormap name.
        """
        x = []; y = []
        x_number = x_param[1] if len(x_param) > 1 else 0
        x_param = x_param[0]
        y_number = y_param[1] if len(y_param) > 1 else 0
        y_param = y_param[0]
        for run in self.data:
            x.append(run.find_data(x_param, x_number))
            y.append(run.find_data(y_param, y_number))
        x = [list(item) for item in zip(*x)]
        y = [list(item) for item in zip(*y)]
        print(f"{len(y)} modes")

        x = x[x_min:x_max] if x_min != None and x_max != None else x
        y = y[y_min:y_max] if y_min != None and y_max != None else y

        if color in matplotlib.colormaps:
            index = np.linspace(0, 1, num=(len(x) * len(y))+1)  # Gives each line an index on the spectrum space
            cmap = plt.get_cmap(color)  # Gets the colour map
            norm = clr.Normalize(min(index), max(index))    # Normalises the spectrum indices
            line_colors = cmap(norm(index))     # Assigns each index a colour
        else:
            line_colors = [color] * (len(x) * len(y))

        #index = np.linspace(0, 1, num=(len(x) * len(y)))
        #cmap = plt.get_cmap(color)
        #norm = clr.Normalize(min(index), max(index))
        #line_colors = cmap(norm(index))
        i = 0
        for x_vals in x:
            for y_vals in y:
                ax.plot(x_vals, y_vals, label=None, color=line_colors[i])
                i += 1
        return fig, ax


if True:

    #===================================
    mode = "ITER"    # T, SVD, scan, ITER     <------------------------------------------------------------------
    #===================================


    gs2_path = "~/gs2/bin/gs2"
    #input_path = "FullScan_Tri05/"
    input_file = "cyclone_base_case"

    if mode == "T":
        input_path = "FullScan_Time/"
    if mode == "SVD":
        input_path = "FullScan_SVD/"
    
    #input_path = "Test_1/"

    if mode == "ITER":
        input_path = "FullScan_ITER/"
        input_file = "ITER_case"

    global debug
    debug = [[], []]
    global counter
    counter = 0
    if True:
        fontsize=18
        plt.rc("lines",  marker="", linestyle="-")
        plt.rc("axes", labelsize=fontsize, grid=True)
        plt.rc("grid", alpha=0.5)
        plt.rc("xtick", labelsize=fontsize//(3/2), direction='in', top=True)
        plt.rc("xtick.major", size=fontsize//(3/1))
        plt.rc("xtick.minor", visible=True, size=fontsize//(5/1))
        plt.rc("ytick", labelsize=fontsize//(3/2), direction='in', right=True)
        plt.rc("ytick.major", size=fontsize//(3/1))
        figsize = (12, 8)

    if False:
        print("Single")
        input_file = "input_beta0.05"
        data = GS2_single(input_file=input_file, input_path=input_path)
        data.output_load(output=False)
        data.input_load(output=False)
        print(data.data.phi_t)
        print((data.data.phi_t.isel(ri=0) + 1j*data.data.phi_t.isel(ri=1)).values.shape)
        data.DMD(method="exact", svd_rank=-1, start_crop=0.1, end_crop=0.1, timestep=1, save=False, output=True)
        data.read()


    data = scan(input_file=input_file, input_path=input_path)
    data2 = scan(input_file=input_file, input_path=input_path)
    if False:
        print("Running GS2")
        num = 100
        data.run(gs2_path=gs2_path, parameter_name="beta", processors=4, parameter_values=np.linspace(0, 0.05, num=(num+1))[1:])
    if False:
        print("Loading Data")
        data.scan_load(parameters=["beta"])
        print("Sorting Data")
        #data.sort(parameter="beta")
        print("Running DMD")
        data.DMD("exact", svd_rank=6, start_crop=0.1, end_crop=0.1, timestep=10, save=True, output=False, mode_verification=False, bias=None)
        #data.DMD("exact", svd_rank=8, start_crop=0.1, end_crop=0.0, timestep=10, save=True, output=False, mode_verification=False, bias=None)
        #data.DMD("exact", svd_rank=8, start_crop=0.0, end_crop=0.1, timestep=10, save=True, output=False, mode_verification=False, bias=None)
        #data.DMD("exact", svd_rank=8, start_crop=0.1, end_crop=0.1, timestep=10, save=True, output=False, mode_verification=False, bias=None)
        #data.DMD("exact", svd_rank=8, start_crop=0.2, end_crop=0.2, timestep=10, save=True, output=False, mode_verification=False, bias=None)

    if True:
        #i = 1
        #data.DMD_scan_load(parameters=["beta"], number=i)
        #beta = data.data[0].find_data("beta", i)
        #data.sort(parameter="beta", number=i)
        #data.data[0].read()
        #data.data[-1].read()
        if False:
            print("Loading data")
            data.DMD_scan_load(parameters=["beta"], number=0)
            data.sort(parameter="beta")
            data.mode_detect(bias=1000, number=0)
            print("Graphing data")
            fig, axes = plt.subplots(2, figsize=(10, 10))
            ax1 = axes[0]
            ax2 = axes[1]
            fig, ax1 = data.graph(fig=fig, ax=ax1, x_param="beta", y_param="lambda", color="viridis")
            fig, ax2 = data.graph(fig=fig, ax=ax2, x_param="beta", y_param="omega", color="viridis")
            plt.tight_layout()
            plt.show()

        if mode == "T":
            print("Time Plot")
            x_label = "$\\beta$"
            y_label = ["Growth Rate $\lambda$", "Frequency $\omega$"]
            color = "plasma"
            number = 5
            for i in range(number):
                data.DMD_scan_load(parameters=["beta"], number=i)
                beta = data.data[0].find_data("beta", i)
            data.sort(parameter="beta", number=i)
            data.data[0].read()
            data.data[-1].read()

            fig, axes = plt.subplots(number, figsize=figsize)
            axes[0].set_xlabel(x_label)
            index = np.linspace(0, 1, num=4+1)  # Gives each line an index on the spectrum space
            cmap = plt.get_cmap(color)  # Gets the colour map
            norm = clr.Normalize(min(index), max(index))    # Normalises the spectrum indices
            line_colors = cmap(norm(index))     # Assigns each index a colour
            line_colors = [clr.to_hex(color) for color in line_colors]
            axes[2].set_ylabel(y_label[0])
            starts = [0, 0.1, 0, 0.1, 0.2]
            ends = [0, 0, 0.1, 0.1, 0.2]
            for i in range(number):
                start = starts[i]
                end = ends[i]
                axes[i].text(0.01, 0.8, f"Cropoping = {start, end}", transform=axes[i].transAxes)
                fig, axes[i] = data.graph(fig=fig, ax=axes[i], x_param=["beta"], y_param=["lambda", i], color=color, y_min=None, y_max=None)
            plt.show()

        if mode == "SVD":
            print("SVD Plot")
            x_label = "$\\beta$"
            y_label = ["Growth Rate $\lambda$", "Frequency $\omega$"]
            color = "plasma"
            number = 5
            for i in range(number):
                data.DMD_scan_load(parameters=["beta"], number=i)
            data.sort(parameter="beta", number=i)
            data.data[0].read()
            data.data[-1].read()

            fig, axes = plt.subplots(number, figsize=figsize)
            axes[number-1].set_xlabel(x_label)
            index = np.linspace(0, 1, num=4+1)  # Gives each line an index on the spectrum space
            cmap = plt.get_cmap(color)  # Gets the colour map
            norm = clr.Normalize(min(index), max(index))    # Normalises the spectrum indices
            line_colors = cmap(norm(index))     # Assigns each index a colour
            line_colors = [clr.to_hex(color) for color in line_colors]
            axes[2].set_ylabel(y_label[0])
            for i in range(number):
                svd_rank = data.data[0].find_data("SVD_rank", i)
                axes[i].text(0.01, 0.8, f"SVD_rank = {svd_rank[0]}", transform=axes[i].transAxes)
                fig, axes[i] = data.graph(fig=fig, ax=axes[i], x_param=["beta"], y_param=["lambda", i], color=color, y_min=None, y_max=None)
            plt.show()

        if mode == "ITER":
            print("Loading data")
            bias1, bias2 = 1.2, 1.4
            ymax = 6


            data.DMD_scan_load(parameters=["beta"], number=0)
            data.sort(parameter="beta")
            #data.mode_detect(bias=bias1, number=0)

            data2.DMD_scan_load(parameters=["beta"], number=0)
            data2.sort(parameter="beta")
            data2.mode_detect(bias=bias2, number=0)

            print("Graphing data")
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            ax1 = axes[0, 0]
            ax2 = axes[0, 1]
            ax3 = axes[1, 0]
            ax4 = axes[1, 1]
            x_label = "$\\beta$"
            y_label = ["Growth Rate $\lambda$", "Frequency $\omega$"]
            ax3.set_xlabel(x_label)
            ax4.set_xlabel(x_label)
            ax1.set_ylabel(y_label[0])
            ax3.set_ylabel(y_label[1])
            
            
            color = "plasma"
            fig, ax1 = data.graph(fig=fig, ax=ax1, x_param=["beta"], y_param=["lambda"], color=color, y_min=0, y_max=ymax)
            fig, ax2 = data2.graph(fig=fig, ax=ax2, x_param=["beta"], y_param=["lambda"], color=color, y_min=0, y_max=ymax)
            fig, ax3 = data.graph(fig=fig, ax=ax3, x_param=["beta"], y_param=["omega"], color=color, y_min=0, y_max=ymax)
            fig, ax4 = data2.graph(fig=fig, ax=ax4, x_param=["beta"], y_param=["omega"], color=color, y_min=0, y_max=ymax)
            #plt.legend()
            plt.tight_layout()
            plt.show()
            if False:
                print("Debugging")
                for i in range(len(debug[0])):
                    print(debug[0][i])
                    for j in range(len(debug[1][1])):
                        print(debug[1][i])
                    print("")
            if False:
                print("Debugging")
                print(f"Shape {len(debug[0]), len(debug[0])}")
                for i in range(len(debug[0])):
                    if (debug[0][i] != debug[1][i]).any():
                        flag = "<----"
                    else:
                        flag = ""
                    print(debug[0][i])
                    print(debug[1][i], flag)
                    print("")
            