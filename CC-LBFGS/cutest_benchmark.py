"""
CUTEst Benchmark Framework for L-BFGS Variants
Compares L-BFGS, LBFGSM, L-BFGS-D, CC-LBFGS and the CC-LBFGS variants used in
the ablation, sensitivity and single-pair baseline experiments.

Performance metrics:
- CPU time
- Number of iterations
- Number of function evaluations
"""

import numpy as np
import time
import pickle
import os
from datetime import datetime

import os
import pathlib

# Old-style CUTEst paths are only used if they exist on this machine;
# otherwise the environment (e.g. a meson install + MASTSIF) is respected.
for _k, _v in {'CUTEST': '/home/my/Desktop/cutest/cutest/',
               'SIFDECODE': '/home/my/Desktop/cutest/sifdecode/',
               'ARCHDEFS': '/home/my/Desktop/cutest/archdefs/'}.items():
    if _k not in os.environ and os.path.isdir(_v):
        os.environ[_k] = _v
os.environ.setdefault('PYCUTEST_CACHE', os.path.expanduser('~/.pycutest_cache/'))

# create the PyCUTEst cache folder
cache_dir = pathlib.Path(os.environ['PYCUTEST_CACHE'])
cache_dir.mkdir(parents=True, exist_ok=True)

# import PyCUTEst
try:
    import pycutest
except ModuleNotFoundError as e:
    print("Please install PyCUTEst first: pip install pycutest")
    raise e

from fminLBFGS_Loop import fminLBFGS_Loop
from fminLBFGSM_Loop import fminLBFGSM_Loop
from fminLBFGSD_Loop import fminLBFGSD_Loop
from fminCCLBFGS_Loop import fminCCLBFGS_Loop


class BenchmarkResult:
    """Store results for a single algorithm on a single problem"""
    def __init__(self, problem_name, algorithm_name, dimension):
        self.problem_name = problem_name
        self.algorithm_name = algorithm_name
        self.dimension = dimension
        self.success = False
        self.cpu_time = np.inf
        self.iterations = np.inf
        self.nfev = np.inf  # Number of function evaluations
        self.final_f = np.inf
        self.final_gnorm = np.inf
        self.message = ''
        self.error = None
        self.converge_flag = False  # solver said 'Converge' (old success rule)
        self.initial_gnorm = np.inf  # ||g(x0)||, for a relative success test


class CUTEstBenchmark:
    """CUTEst benchmark framework for optimization algorithms"""

    def __init__(self, max_dimension=10000, max_iter=1000, time_limit=120,
                 include_extra=False):
        """
        Initialize benchmark framework.

        Parameters
        ----------
        max_dimension : int
            Maximum problem dimension (default: 10000)
        max_iter : int
            Maximum iterations per algorithm run (default: 10000)
        time_limit : float
            Maximum CPU time per problem in seconds (default: 3600 = 1 hour)
        """
        self.max_dimension = max_dimension
        self.max_iter = max_iter
        self.time_limit = time_limit
        self.results = []

        # Algorithm configurations
        self.algorithms = {
            'L-BFGS': {
                'func': fminLBFGS_Loop,
                'opts': {
                    'gtol': 1e-6,
                    'ftol': 1e-16,
                    'xtol': 1e-6,
                    'm': 5,
                    'maxit': max_iter,
                    'record': 0
                }
            },
            'LBFGSM': {
                'func': fminLBFGSM_Loop,
                'opts': {
                    'gtol': 1e-6,
                    'ftol': 1e-16,
                    'xtol': 1e-6,
                    'm': 5,
                    'maxit': max_iter,
                    'c0': 1e-4,
                    'c1': 1,
                    'c2': 1.0 / 13,  # 1/(2m+3) for m=5
                    'linesearch': 'wolfe',
                    'record': 0
                }
            },
            'L-BFGS-D': {
                'func': fminLBFGSD_Loop,
                'opts': {
                    'gtol': 1e-6,
                    'ftol': 1e-16,
                    'xtol': 1e-6,
                    'm': 5,
                    'maxit': max_iter,
                    'linesearch': 'wolfe',
                    'record': 0,
                    'diagModified': True,
                    'diagEta': 1e-1,
                    'diagPhi': 1e-1,
                    'curvTol': 1e-12
                }
            },
            'CC-LBFGS': {
                'func': fminCCLBFGS_Loop,
                'opts': {
                    'gtol': 1e-6,
                    'ftol': 1e-16,
                    'xtol': 1e-6,
                    'm': 5,
                    'maxit': max_iter,
                    'linesearch': 'wolfe',
                    'record': 0,
                    'scaleDecay': 0.85,
                    'scaleEtaMax': 0.25,
                    'scaleFloor': 1e-12,
                    'scaleCeil': 1e12,
                    'curvTol': 1e-12,
                    'curvRule': 'rel',       # line 16 of Algorithm 1: s'y > curvTol*||s||*||y||
                    'cautiousEps': 1e-10     # and s'y >= cautiousEps*||s||^2
                }
            },
        }

        # Variants used only in revision experiments (not in the default run).
        if include_extra:
            base = self.algorithms['CC-LBFGS']
            variants = {
                'CC-eta0':     {'scaleEtaMax': 0.0},     # multi-secant only
                'CC-eta0.1':   {'scaleEtaMax': 0.1},
                'CC-eta0.25':  {'scaleEtaMax': 0.25},
                'CC-eta0.5':   {'scaleEtaMax': 0.5},     # labelled CC-LBFGS in the stage-1 result files
                'CC-eta0.75':  {'scaleEtaMax': 0.75},
                'CC-fix0.25':  {'scaleEtaFixed': 0.25},  # fixed weight at the default cap
                'CC-fix0.5':   {'scaleEtaFixed': 0.5},   # fixed weight
                'CC-LC':       {'scaleEtaFixed': 1.0},   # log-centering only
                'CC-tau0.5':   {'scaleDecay': 0.5},
                'CC-tau1':     {'scaleDecay': 1.0},
                # projection ablation
                'CC-noproj':   {'scaleProject': False},
                # sensitivity: decay tau, memory m, global bounds
                'CC-tau0.7':   {'scaleDecay': 0.7},
                'CC-m3':       {'m': 3},
                'CC-m10':      {'m': 10},
                'CC-m20':      {'m': 20},
                'CC-b6':       {'scaleFloor': 1e-6, 'scaleCeil': 1e6},
                'CC-b3':       {'scaleFloor': 1e-3, 'scaleCeil': 1e3},
                # single-pair scalar rules inside the same algorithm (only gamma_k differs)
                'L-BFGS-C':    {'scaleRule': 'classical'},
                'L-BFGS-BB1':  {'scaleRule': 'bb1'},
                'L-BFGS-GM':   {'scaleRule': 'gm'},
                'L-BFGS-CL':   {'scaleRule': 'cheng-li'},
            }
            for name, extra in variants.items():
                self.algorithms[name] = {'func': base['func'],
                                         'opts': dict(base['opts'], **extra)}
            for src, name, extra in (('L-BFGS', 'L-BFGS-m3', {'m': 3}),
                                     ('L-BFGS', 'L-BFGS-m10', {'m': 10}),
                                     ('L-BFGS', 'L-BFGS-m20', {'m': 20})):
                b = self.algorithms[src]
                self.algorithms[name] = {'func': b['func'], 'opts': dict(b['opts'], **extra)}

    def get_cutest_problems(self, min_dim=2, max_dim=None):
        """
        Get list of unconstrained CUTEst problems within dimension range.

        Parameters
        ----------
        min_dim : int
            Minimum dimension
        max_dim : int
            Maximum dimension (default: self.max_dimension)

        Returns
        -------
        problems : list
            List of problem names
        """
        
        if max_dim is None:
            max_dim = self.max_dimension

        # Find unconstrained problems with variable dimensions
        problems = pycutest.find_problems(
            constraints='unconstrained',
            n=[min_dim, max_dim],
            userN=True  # Variable dimension problems
        )

        # Also get fixed dimension problems in range
        fixed_problems = pycutest.find_problems(
            constraints='unconstrained',
            n=[min_dim, max_dim],
            userN=False  # Fixed dimension problems
        )

        # Combine and remove duplicates
        all_problems = list(set(problems + fixed_problems))
        all_problems.sort()

        return all_problems

    def run_algorithm_on_problem(self, problem, algorithm_name, dimension=None):
        """
        Run a single algorithm on a single CUTEst problem.

        Parameters
        ----------
        problem : str or pycutest problem object
            Problem name or loaded problem
        algorithm_name : str
            Algorithm name (available algorithms in self.algorithms)
        dimension : int, optional
            Problem dimension (for variable-dimension problems)

        Returns
        -------
        result : BenchmarkResult
            Benchmark result object
        """
        if isinstance(problem, str):
            problem_name = problem
            try:
                if dimension is not None:
                    prob = pycutest.import_problem(problem_name, n=dimension)
                else:
                    prob = pycutest.import_problem(problem_name)
            except Exception as e:
                result = BenchmarkResult(problem_name, algorithm_name, dimension)
                result.error = str(e)
                result.message = f'Failed to load problem: {e}'
                return result
        else:
            prob = problem
            problem_name = prob.name

        actual_dim = prob.n
        result = BenchmarkResult(problem_name, algorithm_name, actual_dim)

        # Get algorithm and options
        algo_config = self.algorithms[algorithm_name]
        algo_func = algo_config['func']
        opts = algo_config['opts'].copy()

        # Define objective function wrapper
        def objective(x):
            """Wrapper that returns (f, g) tuple"""
            f = prob.obj(x, gradient=False)
            g = prob.obj(x, gradient=True)[1]
            return f, g

        # Run algorithm with timeout
        try:
            x0 = prob.x0
            try:
                result.initial_gnorm = float(np.linalg.norm(prob.obj(x0, gradient=True)[1]))
            except Exception:  # noqa: BLE001
                pass

            # Record start time
            start_time = time.time()

            # Run optimization
            x_opt, f_opt, g_opt, Out = algo_func(x0, objective, opts)

            # Record end time
            end_time = time.time()
            cpu_time = end_time - start_time

            # Store results. Success = finite final gradient norm <= gtol,
            # measured at the returned point (not the solver's own flag).
            gnorm = float(np.linalg.norm(np.asarray(g_opt, dtype=float)))
            result.converge_flag = (Out.msg == 'Converge')
            result.success = bool(np.isfinite(gnorm) and gnorm <= opts.get('gtol', 1e-6))
            result.cpu_time = cpu_time
            result.iterations = Out.iter
            result.nfev = Out.nfe
            result.final_f = f_opt
            result.final_gnorm = gnorm
            result.message = Out.msg

        except Exception as e:
            result.error = str(e)
            result.message = f'Algorithm error: {e}'

        return result

    def run_benchmark(self, problem_list=None, dimensions=None, save_results=True):
        """
        Run complete benchmark on all algorithms and problems.

        Parameters
        ----------
        problem_list : list, optional
            List of problem names. If None, automatically selects problems.
        dimensions : dict, optional
            Dictionary mapping problem names to dimensions (for variable-dim problems).
            If None, uses default dimensions.
        save_results : bool
            Whether to save results to file (default: True)

        Returns
        -------
        results : list
            List of BenchmarkResult objects
        """
        # Get problem list if not provided
        if problem_list is None:
            print(f"Searching for unconstrained CUTEst problems (dimension <= {self.max_dimension})...")
            problem_list = self.get_cutest_problems(min_dim=2, max_dim=self.max_dimension)
            print(f"Found {len(problem_list)} problems")

        total_runs = len(problem_list) * len(self.algorithms)
        current_run = 0

        print(f"\nStarting benchmark: {len(problem_list)} problems x {len(self.algorithms)} algorithms = {total_runs} runs")
        print("=" * 80)

        # Run each problem with each algorithm
        for prob_idx, prob_name in enumerate(problem_list):
            print(f"\n[{prob_idx+1}/{len(problem_list)}] Problem: {prob_name}")

            # Determine dimension
            if dimensions and prob_name in dimensions:
                dim = dimensions[prob_name]
            else:
                dim = None  # Use default dimension

            # Run each algorithm
            for algo_name in self.algorithms.keys():
                current_run += 1
                print(f"  [{current_run}/{total_runs}] Running {algo_name}...", end=' ', flush=True)

                result = self.run_algorithm_on_problem(prob_name, algo_name, dim)
                self.results.append(result)

                # Print summary
                if result.success:
                    print(f"  Success | Time: {result.cpu_time:.3f}s | Iter: {result.iterations} | Nfev: {result.nfev}")
                else:
                    print(f"  Failed | {result.message}")

        print("\n" + "=" * 80)
        print("Benchmark completed!")
        self.print_problem_dimensions()

        # Save results
        if save_results:
            self.save_results()

        return self.results

    def print_problem_dimensions(self):
        """Print tested CUTEst problem names and their actual dimensions."""
        if not self.results:
            print("No problem dimensions to report")
            return

        problem_dims = {}
        for result in self.results:
            if result.problem_name not in problem_dims:
                problem_dims[result.problem_name] = None
            if result.dimension is not None:
                problem_dims[result.problem_name] = result.dimension

        print("\n" + "=" * 80)
        print("TESTED CUTEst PROBLEMS AND DIMENSIONS")
        print("=" * 80)
        for idx, problem_name in enumerate(sorted(problem_dims), 1):
            dim = problem_dims[problem_name]
            dim_text = "unknown" if dim is None else str(int(dim))
            print(f"  {idx:3d}. {problem_name:<30s} n = {dim_text}")
        print("=" * 80)

    def save_results(self, filename=None):
        """Save benchmark results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"cutest_benchmark_results_{timestamp}.pkl"

        filepath = os.path.join(os.path.dirname(__file__), filename)

        with open(filepath, 'wb') as f:
            pickle.dump({
                'results': self.results,
                'max_dimension': self.max_dimension,
                'max_iter': self.max_iter,
                'time_limit': self.time_limit,
                'algorithms': list(self.algorithms.keys()),
                'timestamp': datetime.now().isoformat()
            }, f)

        print(f"\nResults saved to: {filepath}")
        return filepath

    def load_results(self, filename):
        """Load benchmark results from file"""
        filepath = os.path.join(os.path.dirname(__file__), filename)

        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.results = data['results']
        self.max_dimension = data['max_dimension']
        self.max_iter = data['max_iter']
        self.time_limit = data['time_limit']

        print(f"Loaded {len(self.results)} results from {filepath}")
        return self.results

    def print_summary(self):
        """Print summary statistics"""
        if not self.results:
            print("No results to summarize")
            return

        # Organize results by algorithm
        algo_results = {name: [] for name in self.algorithms.keys()}
        for result in self.results:
            algo_results[result.algorithm_name].append(result)

        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)

        for algo_name, results in algo_results.items():
            successes = [r for r in results if r.success]
            failures = [r for r in results if not r.success]

            print(f"\n{algo_name}:")
            print(f"  Total runs:        {len(results)}")
            print(f"  Successful:        {len(successes)} ({100*len(successes)/len(results):.1f}%)")
            print(f"  Failed:            {len(failures)} ({100*len(failures)/len(results):.1f}%)")

            if successes:
                cpu_times = [r.cpu_time for r in successes]
                iterations = [r.iterations for r in successes]
                nfevs = [r.nfev for r in successes]

                print(f"  Avg CPU time:      {np.mean(cpu_times):.3f}s (median: {np.median(cpu_times):.3f}s)")
                print(f"  Avg iterations:    {np.mean(iterations):.1f} (median: {np.median(iterations):.0f})")
                print(f"  Avg func evals:    {np.mean(nfevs):.1f} (median: {np.median(nfevs):.0f})")

        print("\n" + "=" * 80)


if __name__ == '__main__':
    # Example usage
    if not PYCUTEST_AVAILABLE:
        print("Please install pycutest first: conda install -c conda-forge pycutest")
    else:
        # Create benchmark
        benchmark = CUTEstBenchmark(max_dimension=10000, max_iter=10000)

        # Get first 10 problems for testing
        problems = benchmark.get_cutest_problems()[:10]

        # Run benchmark
        benchmark.run_benchmark(problem_list=problems)

        # Print summary
        benchmark.print_summary()
