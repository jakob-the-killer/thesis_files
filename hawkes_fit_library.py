import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import Bounds, minimize, differential_evolution
from scipy.stats import kstest, expon

# define functions for mu and phi
def mu_exp(t, vu, gamma, eta, IDA2, IDA3 = None):
    if 6.75 <= t < 7.25:
        return(vu + gamma * np.exp(eta*t) + IDA2)
    elif 18.75 <= t < 19.25:
        return(vu + gamma * np.exp(eta*t) + IDA3)
    else:
        return(vu + gamma * np.exp(eta*t))

# Note that beta and alpha are in this case going to be 2x1 vectors and phi should return a 2x1 vector
def phi(t, beta, alpha):
    return alpha*np.exp(-beta*t)

########## HAWKES SIMULATION ##########

def sim_NHPP_thinning(T_max,  method, params):
    if method == 'mu_exp':
        vu, gamma, eta = params[0], params[1], params[2]
        IDA2 = params[3]
        IDA3 = params[4]

        # Since mu is an (at least weakly) increasing function 
        mu_max = mu_exp(T_max, vu, gamma, eta, IDA2, IDA3)
        t = 0
        event_times = []
        
        while t < T_max:
            # Generate next arrival as if it was homogenous poisson with max intensity. (time steps are exp distributed)

            t_step = np.random.exponential(1/mu_max)
            t += t_step
            
            if t > T_max:
                break
                
            # Accept or reject the event based on the intensity at time t
            acceptance_probability = mu_exp(t, vu, gamma, eta, IDA2, IDA3) / mu_max

            if  np.random.uniform(0, 1) <= acceptance_probability:
                event_times.append(t)

    if method == 'phi':
        beta, alpha = params[0], params[1]

        # Since phi is a decreasing function 
        phi_max = phi(0, beta, alpha)
        if phi_max == 0:
            return np.array([])
        t = 0
        event_times = []
        
        while t < T_max:
            # Generate next arrival as if it was homogenous poisson with max intensity. (time steps are exp distributed)

            t_step = np.random.exponential(1/phi_max)
            t += t_step
            
            if t > T_max:
                break
                
            # Accept or reject the event based on the intensity at time t
            acceptance_probability = phi(t, beta, alpha) / phi_max

            if  np.random.uniform(0, 1) <= acceptance_probability:
                event_times.append(t)   
    
    return np.array(event_times)

def sim_hawkes(T_max, vu, gamma, eta, alpha, beta, IDA2, IDA3, baseline = 'mu_exp'):
    n = len(vu)
    gen = 0
    next_gen = 0
    event_times_save = [[] for _ in range(n)]

    # Here we loop over the partial processes
    for i in range(n):
        # simulate non_homogenous poisson process to get "generation 0"
        event_times = sim_NHPP_thinning(T_max, baseline, [vu[i], gamma[i], eta[i], IDA2[i], IDA3[i]])
        # If there are any events, then there is a next generation that we need to find offspring for
        if len(event_times) > 0:
            next_gen = 1
            event_times_save[i] = event_times

    # Initialize the event times from the zero'th generation
    event_times_gen = [event_times_save[i] for i in range(n)]

    while next_gen > 0:
        # Clear event times from the next generation
        event_times_next_gen = [[] for _ in range(n)]
        gen += 1
        next_gen = 0
        # Loop over each partial process, to find the offspring from the previous generation
        for i in range(n):
            # Loop over the effects of each partial process to ensure that we count cross excitation (note that self-excitation is also contained in this)
            for j in range(n):
                # The previous events from the partial process j
                tau = event_times_gen[j]

                for k in range(len(tau)):
                    # Simulate the offspring for each point in the process using the phi function as intensity
                    offspring_from_event = tau[k] + sim_NHPP_thinning(T_max - tau[k], 'phi', [beta[i,j], alpha[i,j]])
                    # Save the offspring in the event times for the next generation of process i
                    event_times_next_gen[i] = np.append(event_times_next_gen[i], offspring_from_event)
            
            ### Prepare for the next iteration if there were events in the following generation
            if len(event_times_next_gen[i]) > 0:
                next_gen = 1            
            ### Saving the data            
            # save the event times for the final summary
            event_times_save[i] = np.append(event_times_save[i] , event_times_next_gen[i])
        
        # save the event times of this generation to be used as the current generation
        for i in range(n):
            event_times_gen[i] = sorted(event_times_next_gen[i])

    # Save and sort the event times of all generations
    event_times_save = [sorted(event_times_save[i]) for i in range(n)]
    return event_times_save

##### LOG LIKELIHOOD CALCULATION #####

# Helper function for calculating the integral of phi for use in lambda calculation
def phi_integral(data, beta, alpha, excitation_data = np.array([67])):
    n_data = len(data)
    n_excitation = len(excitation_data)

    if np.array_equal(data, excitation_data) or np.array_equal(excitation_data, np.array([67])):
        dt = np.diff(data, prepend=data[0])
        integral = np.zeros(n_data)
        decays = np.exp(-beta * dt)
        integral[0] = 0.0
        for i in range(1, n_data):
            integral[i] = (integral[i-1]+1)*decays[i]

    else:
        # Combine that data to a single array and save lavels to know which are excitation
        all_times = np.concatenate([data, excitation_data])
        all_labels = np.concatenate([np.zeros(n_data), np.ones(n_excitation)])

        # sort the lists
        sort_indices = np.argsort(all_times)
        sorted_times = all_times[sort_indices]
        sorted_labels = all_labels[sort_indices]

        integral = np.zeros(n_data)
        k = -1 # index variable

        R = 0.0

        dt = np.diff(sorted_times, prepend = sorted_times[0])


        decays = np.exp(-beta * dt)

        for i in range(len(sorted_times)):
            R = R * decays[i]

            # If it is a timepoint of data, then we save the value
            if sorted_labels[i] == 0:
                k += 1
                integral[k] = R
            # If it is a timepoint of the excitation_data add 1 to the process we are integrating
            else:
                R = R + 1
            
    return alpha * np.array(integral)


# Actual negative log likelihood function

def neg_log_likelihood(params, T, data_, excitation = False, excitation_data_ = None):
    # Convert data to numpy array
    data = np.array(data_)

    # Save the parameters for use in this function
    vu, gamma, eta = params[0], params[1], params[2]
    IDA2 = params[3]
    IDA3 = params[4]

    if sum(excitation) > 0: 
        # Convert excitation data to numpy array
        excitation_data = [np.array(d) for d in excitation_data_]
        # Save the alpha and beta parameters
        d = (len(params) - 5) // 2
        alphas = params[5:5+d]
        betas = params[5+d:]

        phi_together = np.zeros(len(data))

        for i in range(len(alphas)):
            phi_together += phi_integral(data, betas[i], alphas[i], excitation_data[i])

        # Calculate the first part of the negative log likelihood:
        first_part = - np.sum([np.log(mu_exp(data[i],vu, gamma, eta, IDA2, IDA3) + phi_together[i]) for i in range(len(data))])
        # Calculate the second part of the negative log likelihood:

        # Calculate integral of mu
        if eta == 0:
            mu_integral = vu * T + gamma * T
        else:
            mu_integral = vu * T + (gamma / eta) * (np.exp(eta * T) - 1)
        
        # Add IDA integrals
        mu_integral += IDA2 * 0.5 if T >= 7.25 else (IDA2 * (T - 6.75) if T > 6.75 else 0)
        mu_integral += IDA3 * 0.5 if T >= 19.25 else (IDA3 * (T - 18.75) if T > 18.75 else 0)

        # Calculate integral of phi
        phi_integral_val = np.sum([np.sum((alphas[i] / betas[i]) * (1 - np.exp(-betas[i] * (T - excitation_data[i])))) for i in range(len(alphas))])

        second_part = mu_integral + phi_integral_val - T

        return first_part + second_part
    
    else: 
        # Save alpha and beta parameters
        alpha = params[5]
        beta = params[6]

        phi_int = phi_integral(data, beta, alpha)
        # Calculate the first part of the negative log likelihood:
        first_part = - np.sum([np.log(mu_exp(data[i],vu, gamma, eta, IDA2, IDA3) + phi_int[i]) for i in range(len(data))])

        # Calculate the second part of the negative log likelihood:

        # Calculate integral of mu
        if eta == 0:
            mu_integral = vu * T + gamma * T
        else:
            mu_integral = vu * T + (gamma / eta) * (np.exp(eta * T) - 1)

        # Add IDA integrals
        mu_integral += IDA2 * 0.5 if T >= 7.25 else (IDA2 * (T - 6.75) if T > 6.75 else 0)
        mu_integral += IDA3 * 0.5 if T >= 19.25 else (IDA3 * (T - 18.75) if T > 18.75 else 0)
        
        # Calculate integral of phi
        phi_integral_val = np.sum((alpha / beta) * (1 - np.exp(-beta * (T - data))))

        second_part = mu_integral + phi_integral_val - T

        return first_part + second_part

def total_nll(params, T, data_list, excitation = False, excitation_data_list = None):
    function_params = params.copy()
    if sum(excitation) == 0: 
        # Scale IDA2 and IDA3 parameters
        function_params[3:5] = np.array(function_params[3:5])*100
        # Scale alpha and beta parameters
        function_params[5:7] = np.array(function_params[5:7])*1000
        return sum(neg_log_likelihood(function_params, T, d) for d in data_list)
    else:
        # Scale IDA2 and IDA3 parameters
        function_params[3:5] = np.array(function_params[3:5])*100
        # Scale alpha and beta parameters        
        function_params[5:] = np.array(function_params[5:])*1000
        return sum(neg_log_likelihood(function_params, T, d, excitation = excitation, excitation_data_ = excitation_data_list[i]) for i,d in enumerate(data_list))


########## HAWKES FITTING ##########

# Helper functions -------------------------------------------------------------------------------

def progress_bar(xk, convergence):
    # xk is the best parameter vector found so far
    # convergence is the fractional value of convergence
    print(f"Generation completed. Current Convergence: {convergence:.4f}")

def get_params0(vu_, gamma_, eta_, IDA2_, IDA3_, alpha_, beta_, index, adjustment = 0.0, excitation = [False]):
    # Copy the parameters to avoid modifying the original arrays
    vu = vu_.copy()
    gamma = gamma_.copy()
    eta = eta_.copy()
    IDA2 = IDA2_.copy()
    IDA3 = IDA3_.copy()
    alpha = alpha_.copy()
    beta = beta_.copy()

    vu, gamma, eta = vu[index], gamma[index], eta[index]
    IDA2, IDA3 = IDA2[index] / 100, IDA3[index] / 100

    num_excitation = sum(excitation)
    
    alpha_ = np.zeros(num_excitation)
    beta_ = np.zeros(num_excitation)

    idx = 0
    for i in range(len(excitation)):
        if excitation[i]:
            alpha_[idx] = alpha[index, i] / 1000
            beta_[idx] = beta[index, i] / 1000
            idx += 1

    params0 = np.array([vu, gamma, eta, IDA2, IDA3] + list(alpha_) + list(beta_)) + adjustment

    return params0

def sol_to_params(sol, excitation = [False]):
    vu = sol.x[0]
    gamma = sol.x[1]
    eta = sol.x[2]
    IDA2 = sol.x[3] * 100
    IDA3 = sol.x[4] * 100

    d = (len(sol.x) - 5) // 2
    alpha_ = np.zeros(d)
    beta_ = np.zeros(d)
    idx = 0
    for i in range(len(excitation)):
        if excitation[i]:
            alpha_[idx] = sol.x[5 + idx] * 1000
            beta_[idx] = sol.x[5 + d + idx] * 1000
            idx += 1

    params = np.array([vu, gamma, eta, IDA2, IDA3] + list(alpha_) + list(beta_))

    return params

def excitation_data_filter(excitation_data, excitation):
        excitation_data_i = []
        # For each simulation
        for k in range(len(excitation_data)):
            # We make an empty list for excitation data for this simulation (would be all 3 if all were true)
            excitation_k = []
            for j in range(len(excitation)):
                # if the excitation is true for the process we add it to the list
                if excitation[j] == True:
                    excitation_k.append(excitation_data[k][j])
            # Then we add the excitation data for this simulation to the list of excitation data for this process
            excitation_data_i.append(excitation_k)
        return excitation_data_i

# Main functions --------------------------------------------------------------------------------------

# A function that fits a single hawkes process
def hawkes_fitter(params0, T, data, excitation = [False], excitation_data = None, type = "", include_results = True, algo = 'SLSQP', workers = -1, popsize = 10, strategy = 'rand1bin'):
    n = len(params0)
    d = (n - 5) // 2

    lb = [0, 1e-4, 0, 0, 0] +  [0 for _ in range(d)] + [1e-4 for _ in range(d)]

    ub = [50] + [10 for _ in range(n - 1)]


    
    if type == 'no_constant':
        lb[0] = 0.0
        ub[0] = 0.0

    bounds = Bounds(lb, ub)
    if algo == 'SLSQP':
        sol = minimize(total_nll, params0, args = (T, data, excitation, excitation_data), method = 'SLSQP', bounds = bounds)


    if algo == 'differential_evolution':
        sol_init = differential_evolution(total_nll, bounds = bounds, args = (T, data, excitation, excitation_data), strategy = strategy, popsize = popsize, tol = 0.05, workers = workers, callback = progress_bar, polish = False)
        print("Differential evolution completed, now polishing with SLSQP...")
        sol = minimize(total_nll, sol_init.x, args = (T, data, excitation, excitation_data), method = 'SLSQP', bounds = bounds)
    
    if not include_results:
        return sol

    if include_results:
        print(sol.success)
        print(sol.message)
        print(f"vu: {sol.x[0]:.4f}")
        print(f"gamma: {sol.x[1]:.4f}")
        print(f"eta: {sol.x[2]:.4f}")
        print(f"IDA2: {sol.x[3] * 100:.4f}")
        print(f"IDA3: {sol.x[4] * 100:.4f}")
        for i in range(d):
            print(f"alpha_{i+1}: {sol.x[5 + i]*1000:.4f}")
        for i in range(d):
            print(f"beta_{i+1}: {sol.x[5 + d + i]*1000:.4f}")
        
        return sol

# A function that loops over the data and fits multiple modes iteratively
def fit_all(vu0, gamma0, eta0, IDA20, IDA30, alpha0, beta0, process_data, excitation_data, T, excitation_list, type_list, algo = 'SLSQP', workers = -1, popsize = 10, strategy = 'rand1bin'):
    results = []
    for i in range(len(process_data)):
        print(f"Fitting model for process {i+1}/{len(process_data)}...")
        params0 = get_params0(vu0, gamma0, eta0, IDA20, IDA30, alpha0, beta0, index = i, excitation = excitation_list[i])
        excitation = excitation_list[i]
        excitation_data_i = excitation_data_filter(excitation_data, excitation)
        type = type_list[i]
        if algo == 'SLSQP':
            sol = hawkes_fitter(params0, T, process_data[i], excitation = excitation, excitation_data = excitation_data_i, type = type, include_results = False, algo = algo)
        elif algo == 'differential_evolution':
            sol = hawkes_fitter(params0, T, process_data[i], excitation = excitation, excitation_data = excitation_data_i, type = type, include_results = False, algo = algo, workers = workers, popsize = popsize, strategy = strategy)
        results.append(sol_to_params(sol, excitation = excitation))
    return results


############ GOODNESS OF FIT AND PLOTS ##########

# Helper functions --------------------------------------------------------------------------------
def Lambda_t(t, eta, vu, gamma, alpha, beta, IDA2, IDA3, excitation_data_, excitation = [False]):
    excitation_data = [np.array(d) for d in excitation_data_]
    if eta == 0:
        mu_integral = vu * t + gamma * t + 0.5*IDA2 + 0.5*IDA3
    else:
        mu_integral = vu * t + (gamma / eta) * (np.exp(eta * t) - 1) + 0.5*IDA2 + 0.5*IDA3

    phi_integral_val = 0
    for i, data_exc in enumerate(excitation_data):
        relevant = data_exc[data_exc < t]
        phi_integral_val += np.sum((alpha[i] / beta[i]) * (1 - np.exp(-beta[i] * (t - relevant))))

    return mu_integral + phi_integral_val

def transformed_data_duration(data, params, excitation = [False], excitation_data = None):
    vu, gamma, eta = params[0], params[1], params[2]
    IDA2, IDA3 = params[3], params[4]

    d = (len(params) - 5) // 2
    idx = 0
    alpha = np.zeros(d)
    beta = np.zeros(d)
    for i in range(len(excitation)):
        if excitation[i] == True:
            alpha[idx] = params[5 + idx]
            beta[idx] = params[5 + d + idx]
            idx += 1

    # Transforming the data using the Lambda function.

    transformed_data = []

    for i in range(len(data)):
        # Apply Lambda(t) to each event time, using the original (unmodified) event history
        exc_data_i = [excitation_data[i][j] for j in range(len(excitation)) if excitation[j]]
        transformed_i = [Lambda_t(t, eta, vu, gamma, alpha, beta, IDA2, IDA3, excitation = excitation, excitation_data_ = exc_data_i) for t in data[i]]
        transformed_data.append(transformed_i)
    
    # Calculating the duration between events in the transformed data
    duration_between_events = []
    for i in range(len(transformed_data)):
        for j in range(len(transformed_data[i]) - 1):
            duration_between_events.append(transformed_data[i][j+1]- transformed_data[i][j])
    
    return duration_between_events

def exponential_test(durations_):
    durations = np.array(durations_)
    # --- 1. Kolmogorov-Smirnov test against Exp(1) ---
    ks_stat, p_value = kstest(durations, 'expon', args=(0, 1))
    print(f"KS statistic: {ks_stat:.4f}")
    print(f"p-value:      {p_value:.4f}")

    # --- 2. Visual check ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram vs Exp(1) pdf
    x = np.linspace(0, min(durations.max(), 10), 200)
    axes[0].hist(durations, bins=50, density=True, alpha=0.6, label='Transformed durations')
    axes[0].plot(x, expon.pdf(x, scale=1), 'r-', lw=2, label='Exp(1) pdf')
    axes[0].set_xlabel('Duration')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Histogram vs Exp(1)')
    axes[0].legend()

    # QQ plot against Exp(1)
    n = len(durations)
    quantiles_empirical = np.sort(durations)
    quantiles_theoretical = expon.ppf(np.arange(1, n + 1) / (n + 1), scale=1)
    axes[1].scatter(quantiles_theoretical, quantiles_empirical, s=1, alpha=0.5)
    axes[1].plot([0, quantiles_theoretical.max()], [0, quantiles_theoretical.max()], 'r--', lw=2, label='y = x')
    axes[1].set_xlabel('Theoretical Exp(1) quantiles')
    axes[1].set_ylabel('Empirical quantiles')
    axes[1].set_title('QQ plot vs Exp(1)')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

# Main functions --------------------------------------------------------------------------------------

# Prints the parameters in a table
def print_results(result, excitation_list, print_it = False):

    results_dict = {}

    for i, params in enumerate(result):
        process_name = f"Process {i+1}"
        results_dict[process_name] = {
            'vu': params[0],
            'gamma': params[1],
            'eta': params[2],
            'IDA2': params[3],
            'IDA3': params[4]
        }
        # Add the alpha and beta parameters
        idx = 5
        for j in range(len(excitation_list[i])):
            if excitation_list[i][j] == True:
                results_dict[process_name][f'alpha_{j+1}'] = params[idx]
                idx += 1
            else:
                results_dict[process_name][f'alpha_{j+1}'] = "N/A"
        
        d = (len(params) - 5) // 2
        idx = 5 + d
        for j in range(len(excitation_list[i])):
            if excitation_list[i][j] == True:
                results_dict[process_name][f'beta_{j+1}'] = params[idx]
                idx += 1
            else:
                results_dict[process_name][f'beta_{j+1}'] = "N/A"
    # Create DataFrame and transpose to get processes as rows
    results_df = pd.DataFrame(results_dict).T
    if print_it:
        print(results_df.to_string(float_format=lambda x: f'{x:.4f}'))
    
    return results_df

# Makes KS test and QQ plot to see if the process is Hawkes.
def test_results(process_data, excitation_data, results, excitation_list):
    for i in range(len(process_data)):
        excitation = excitation_list[i]
        params = results[i]
        durations = transformed_data_duration(process_data[i], params, excitation, excitation_data)
        exponential_test(durations)


# EXTRA HELPER FUNCTIONS ------------------------------------------------------------------------------
def process_data_to_excitation_data(process_data):
    return [list(row) for row in zip(*process_data)]

