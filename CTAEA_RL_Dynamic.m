function [PF, results] = CTAEA_RL_Dynamic(varargin)
%CTAEA_RL_DYNAMIC Run the QPMaOEA algorithm.
%
%   PF = CTAEA_RL_Dynamic() runs the default experiment and returns the
%   final archive objective matrix.
%   [PF, RESULTS] = CTAEA_RL_Dynamic('Problem','D1_C1_DTLZ1','Seed',1)
%   returns the final convergence archive and a struct with run metadata.

opts = parseOptions(varargin{:});
if ~isempty(opts.Seed)
    rng(opts.Seed, 'twister');
end

format long;
N = opts.N;
t = opts.InitialTime;
Problem = opts.Problem;

% Q-learning parameters.
Q_table = 0.01 * rand(4, 5);
alpha = opts.Alpha;
gamma = opts.Gamma;
epsilon = opts.Epsilon;

% Dynamic-environment parameters.
change_interval = opts.ChangeInterval;
t_step = opts.TimeStep;

elite_history = [];
action_history = [];
reward_history = [];
environment_counter = 0;

%% Initialization
[iniPopulation, boundary, W, M, D, maxFE, ProblemClass, ProblemName] = ...
    Initialization(Problem, N, t);
if ~isempty(opts.MaxFE)
    maxFE = opts.MaxFE;
end
N = size(W, 1);

FE = length(iniPopulation);
[CA, FE] = UpdateCA([], iniPopulation, W, D, M, boundary, t, FE, maxFE, ProblemClass);
DA = UpdateDA(CA, [], iniPopulation, W, ProblemClass);

generation = 0;
last_IGD = inf;
current_IGD = inf;
feasible_count = 0;
feasible_ratio = 0;
max_generations = max(ceil(maxFE / max(N, 1)) + change_interval + 5, change_interval + 5);
IGD_history = nan(max_generations, 1);
HV_history = [];
feasible_history = nan(max_generations, 1);
environment_history = t;

while FE < maxFE
    generation = generation + 1;
    if generation > numel(IGD_history)
        IGD_history(end + max_generations, 1) = nan;
        feasible_history(end + max_generations, 1) = nan;
    end

    if mod(generation, change_interval) == 0
        true_pf = feval([ProblemName '.GetOptimum'], 500, M, t);
        current_IGD = IGD(CA.objs, true_pf);
        IGD_history(generation) = current_IGD;

        CV_CA = sum(max(0, CA.cons), 2);
        feasible_count = sum(CV_CA <= 0);
        feasible_ratio = feasible_count / max(length(CA), 1);
        feasible_history(generation) = feasible_ratio;

        t = t + t_step;
        environment_counter = environment_counter + 1;
        environment_history = [environment_history; t]; %#ok<AGROW>
        CA = ProblemClass(CA.decs, M, boundary, t);
        DA = ProblemClass(DA.decs, M, boundary, t);

        current_state = environment_counter;
        if current_state > size(Q_table, 2)
            new_cols = current_state - size(Q_table, 2);
            Q_table = [Q_table, 0.01 * rand(4, new_cols)]; %#ok<AGROW>
            logf(opts.Verbose, ...
                '   Q-table expanded by %d state columns; size is 4 x %d\n', ...
                new_cols, size(Q_table, 2));
        end

        CV_CA = sum(max(0, CA.cons), 2);
        feasible_count = sum(CV_CA <= 0);
        feasible_ratio = feasible_count / max(length(CA), 1);
        feasible_history(generation) = feasible_ratio;
        diversity = std(CA.decs, 0, 'all');

        if isinf(last_IGD)
            IGD_improvement = 0;
        else
            IGD_improvement = (last_IGD - current_IGD) * 100;
        end

        reward = 0.6 * IGD_improvement + ...
                 0.3 * feasible_ratio + ...
                 0.1 * diversity;
        reward_history = [reward_history; reward]; %#ok<AGROW>

        TD_error = 0;
        if ~isempty(action_history)
            last_action = action_history(end);
            last_state = max(1, current_state - 1);
            if last_state > size(Q_table, 2)
                Q_table = [Q_table, 0.01 * rand(4, last_state - size(Q_table, 2))]; %#ok<AGROW>
            end

            TD_error = reward + gamma * max(Q_table(:, current_state)) - ...
                       Q_table(last_action, last_state);
            Q_table(last_action, last_state) = Q_table(last_action, last_state) + ...
                alpha * TD_error;
        end

        if rand() < epsilon
            action = randi(4);
        else
            [~, action] = max(Q_table(:, current_state));
        end

        epsilon = max(opts.MinEpsilon, epsilon * opts.EpsilonDecay);
        action_history = [action_history; action]; %#ok<AGROW>

        logf(opts.Verbose, ...
            'Performance: IGD=%.6f | feasible=%d/%d (%.1f%%) | diversity=%.4f\n', ...
            current_IGD, feasible_count, length(CA), feasible_ratio * 100, diversity);
        logf(opts.Verbose, ...
            'Q-learning: state=%d | action=%d | reward=%.4f | epsilon=%.3f | TD error=%.4f\n', ...
            current_state, action, reward, epsilon, TD_error);

        %% Execute the response action selected by Q-learning.
        switch action
            case 1
                logf(opts.Verbose, '   Action 1: reinitialize DA for exploration\n');
                new_decs = randomDecs(N, boundary);
                new_pop = ProblemClass(new_decs, M, boundary, t);
                FE = FE + length(new_pop);
                DA = UpdateDA(CA, [], new_pop, W, ProblemClass);

            case 2
                logf(opts.Verbose, '   Action 2: elite perturbation\n');
                [FrontNo, ~] = NDSort(CA.objs, inf);
                elite_idx = find(FrontNo == 1);

                if numel(elite_idx) >= 5
                    elite_decs = CA(elite_idx).decs;
                    sigma = 0.05 + 0.1 * exp(-0.2 * environment_counter);
                    perturbed = clipDecs(elite_decs + sigma * randn(size(elite_decs)), boundary);

                    new_pop = ProblemClass(perturbed, M, boundary, t);
                    FE = FE + length(new_pop);
                    [CA, FE] = UpdateCA(CA, new_pop, W, D, M, boundary, t, FE, maxFE, ProblemClass);
                    logf(opts.Verbose, '      sigma=%.4f | generated=%d\n', sigma, length(elite_idx));
                else
                    logf(opts.Verbose, '      skipped because fewer than 5 elites are available\n');
                end

            case 3
                logf(opts.Verbose, '   Action 3: historical elite reuse\n');
                if size(elite_history, 1) >= 20
                    n_reuse = min(50, size(elite_history, 1));
                    idx = randperm(size(elite_history, 1), n_reuse);
                    reused_pop = ProblemClass(elite_history(idx, :), M, boundary, t);
                    FE = FE + length(reused_pop);
                    [CA, FE] = UpdateCA(CA, reused_pop, W, D, M, boundary, t, FE, maxFE, ProblemClass);
                    logf(opts.Verbose, '      reused=%d historical elites\n', n_reuse);
                else
                    logf(opts.Verbose, ...
                        '      skipped because historical elites are insufficient: %d\n', ...
                        size(elite_history, 1));
                end

            case 4
                logf(opts.Verbose, '   Action 4: hybrid response\n');
                n_random = floor(N * 0.3);
                random_decs = randomDecs(n_random, boundary);

                n_perturb = floor(N * 0.3);
                [FrontNo, ~] = NDSort(CA.objs, inf);
                elite_idx = find(FrontNo == 1);
                if ~isempty(elite_idx)
                    n_select = min(n_perturb, numel(elite_idx));
                    selected = CA(elite_idx(randperm(numel(elite_idx), n_select))).decs;
                    perturb_decs = clipDecs(selected + 0.1 * randn(size(selected)), boundary);
                else
                    perturb_decs = randomDecs(n_perturb, boundary);
                end

                n_history = floor(N * 0.4);
                if size(elite_history, 1) >= n_history
                    idx = randperm(size(elite_history, 1), n_history);
                    history_decs = elite_history(idx, :);
                elseif ~isempty(elite_history)
                    history_decs = elite_history(randperm(size(elite_history, 1)), :);
                    n_remain = n_history - size(history_decs, 1);
                    history_decs = [history_decs; randomDecs(n_remain, boundary)]; %#ok<AGROW>
                else
                    history_decs = randomDecs(n_history, boundary);
                end

                mixed_decs = [random_decs; perturb_decs; history_decs];
                if size(mixed_decs, 1) < N
                    mixed_decs = [mixed_decs; randomDecs(N - size(mixed_decs, 1), boundary)]; %#ok<AGROW>
                end
                mixed_pop = ProblemClass(mixed_decs, M, boundary, t);
                FE = FE + length(mixed_pop);
                [CA, FE] = UpdateCA(CA, mixed_pop, W, D, M, boundary, t, FE, maxFE, ProblemClass);
                logf(opts.Verbose, ...
                    '      generated: random=%d | perturb=%d | history=%d | total=%d\n', ...
                    size(random_decs, 1), size(perturb_decs, 1), size(history_decs, 1), size(mixed_decs, 1));
        end

        [FrontNo, ~] = NDSort(CA.objs, inf);
        elite_idx = find(FrontNo == 1);
        if ~isempty(elite_idx)
            elite_history = [elite_history; CA(elite_idx).decs]; %#ok<AGROW>
            if size(elite_history, 1) > opts.MaxEliteHistory
                elite_history = elite_history(end - opts.MaxEliteHistory + 1:end, :);
            end
        end

        last_IGD = current_IGD;
        current_HV = HV(CA.objs, true_pf);
        HV_history = [HV_history; current_HV]; %#ok<AGROW>
    end

    Hm = [CA, DA];
    [FrontNo, ~] = NDSort(Hm.objs, inf);

    Pc = sum(FrontNo(1:length(CA)) == 1) / (length(CA) + eps);
    Pd = sum(FrontNo(length(CA)+1:end) == 1) / (length(DA) + eps);

    Q = zeros(size(W, 1), D);
    for i = 1:size(W, 1)
        if Pc > Pd
            P1 = MatingSelection(CA);
        else
            P1 = MatingSelection(DA);
        end

        if rand() < Pc / (Pc + Pd + eps)
            P2 = MatingSelection(CA);
        else
            P2 = MatingSelection(DA);
        end

        Q(i, :) = OperatorGAhalf([P1, P2]);
    end

    Q = ProblemClass(Q, M, boundary, t);
    FE = FE + length(Q);

    [CA, FE] = UpdateCA(CA, Q, W, D, M, boundary, t, FE, maxFE, ProblemClass);
    DA = UpdateDA(CA, DA, Q, W, ProblemClass);

    if mod(generation, 10) == 0
        logf(opts.Verbose, ...
            '[Gen %3d] FE:%6d/%6d | t=%.2f | IGD:%.6f | feasible:%3d/%3d (%.1f%%)\n', ...
            generation, FE, maxFE, t, current_IGD, feasible_count, length(CA), feasible_ratio * 100);
    end
end

%% Results
o_population = CA.objs;
true_pf = feval([ProblemName '.GetOptimum'], 500, M, t);
final_IGD = IGD(o_population, true_pf);
final_HV = HV(o_population, true_pf);

IGD_history = IGD_history(1:generation);
feasible_history = feasible_history(1:generation);
IGD_history_rounded = round(IGD_history, 6);
HV_history_rounded = round(HV_history, 6);
Q_table_rounded = round(Q_table, 6);
reward_history_rounded = round(reward_history, 6);
environment_history_rounded = round(environment_history, 6);
feasible_history_rounded = round(feasible_history, 6);
o_population_rounded = round(o_population, 6);
CA_decs_rounded = round(CA.decs, 6);
CA_cons_rounded = round(CA.cons, 6);

results = struct();
results.problem = ProblemName;
results.N = N;
results.M = M;
results.D = D;
results.maxFE = maxFE;
results.FE = FE;
results.seed = opts.Seed;
results.finalIGD = final_IGD;
results.finalHV = final_HV;
results.environmentChanges = environment_counter;
results.finalTime = t;
results.feasibleSolutions = sum(sum(max(0, CA.cons), 2) <= 1e-6);
results.archiveSize = length(CA);
results.archiveObjectives = o_population;
results.archiveDecisions = CA.decs;
results.archiveConstraints = CA.cons;
results.IGDHistory = IGD_history_rounded;
results.HVHistory = HV_history_rounded;
results.QTable = Q_table_rounded;
results.actionHistory = action_history;
results.rewardHistory = reward_history_rounded;
results.environmentHistory = environment_history_rounded;
results.feasibleHistory = feasible_history_rounded;

logf(opts.Verbose, '\n========== Optimization completed ==========\n');
logf(opts.Verbose, 'Final IGD: %.6f\n', final_IGD);
logf(opts.Verbose, 'Final HV: %.6f\n', final_HV);
logf(opts.Verbose, 'Environment changes: %d\n', environment_counter);
logf(opts.Verbose, 'Final time: t=%.2f\n', t);
logf(opts.Verbose, 'Final feasible solutions: %d/%d\n', results.feasibleSolutions, length(CA));

if opts.SaveResults
    if ~exist(opts.OutputDir, 'dir')
        mkdir(opts.OutputDir);
    end
    output_paths = makeOutputPaths(opts.OutputDir, ProblemName, opts.Seed);
    results.outputFiles = output_paths;

    save(output_paths.resultsMat, 'IGD_history_rounded', 'HV_history_rounded', ...
        'Q_table_rounded', 'action_history', 'reward_history_rounded', ...
        'environment_history_rounded', 'feasible_history_rounded', ...
        'o_population_rounded', 'CA_decs_rounded', 'CA_cons_rounded', 'results');

    writeNumericMatrix(output_paths.paretoFront, o_population_rounded, '\t');

    n_changes = numel(HV_history_rounded);
    env_change_gens = (change_interval:change_interval:(change_interval * n_changes))';
    if n_changes > 0
        time_points = environment_history_rounded(1:n_changes);
        IGD_data = [time_points, IGD_history_rounded(env_change_gens)];
    else
        IGD_data = zeros(0, 2);
    end
    writeNumericMatrix(output_paths.igdHistory, IGD_data, ',');

    logf(opts.Verbose, 'Saved results to %s\n', output_paths.resultsMat);
    logf(opts.Verbose, 'Saved Pareto front to %s\n', output_paths.paretoFront);
    logf(opts.Verbose, 'Saved IGD history to %s\n', output_paths.igdHistory);
end

PF = o_population;
end

function opts = parseOptions(varargin)
p = inputParser;
p.FunctionName = 'CTAEA_RL_Dynamic';
validProblems = {'D1_C1_DTLZ1','D1_C2_DTLZ2','D2_C1_DTLZ1','D2_C2_DTLZ2', ...
    'D3_C1_DTLZ1','D3_C2_DTLZ2','PortfolioOptimization'};

addParameter(p, 'Problem', 'D1_C1_DTLZ1', ...
    @(x) ischar(x) || isstring(x));
addParameter(p, 'N', 100, ...
    @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'Seed', 1, ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x)));
addParameter(p, 'InitialTime', 0, ...
    @(x) isnumeric(x) && isscalar(x));
addParameter(p, 'ChangeInterval', 50, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 1);
addParameter(p, 'TimeStep', 0.25, ...
    @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'MaxFE', [], ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x > 0));
addParameter(p, 'OutputDir', fullfile(fileparts(mfilename('fullpath')), 'results'), ...
    @(x) ischar(x) || isstring(x));
addParameter(p, 'SaveResults', true, ...
    @(x) islogical(x) || (isnumeric(x) && isscalar(x)));
addParameter(p, 'Verbose', true, ...
    @(x) islogical(x) || (isnumeric(x) && isscalar(x)));
addParameter(p, 'Alpha', 0.1, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 0);
addParameter(p, 'Gamma', 0.9, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 0);
addParameter(p, 'Epsilon', 0.5, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 0 && x <= 1);
addParameter(p, 'MinEpsilon', 0.05, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 0 && x <= 1);
addParameter(p, 'EpsilonDecay', 0.95, ...
    @(x) isnumeric(x) && isscalar(x) && x > 0 && x <= 1);
addParameter(p, 'MaxEliteHistory', 200, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 1);

parse(p, varargin{:});
opts = p.Results;
opts.Problem = char(opts.Problem);
if ~ismember(opts.Problem, validProblems)
    error('CTAEA_RL_Dynamic:UnknownProblem', ...
        'Unknown problem "%s". Valid problems are: %s.', ...
        opts.Problem, strjoin(validProblems, ', '));
end
opts.N = round(opts.N);
opts.ChangeInterval = round(opts.ChangeInterval);
opts.MaxEliteHistory = round(opts.MaxEliteHistory);
opts.OutputDir = char(opts.OutputDir);
opts.SaveResults = logical(opts.SaveResults);
opts.Verbose = logical(opts.Verbose);
end

function decs = randomDecs(n, boundary)
if n <= 0
    decs = zeros(0, numel(boundary.lower));
    return;
end
decs = boundary.lower + rand(n, numel(boundary.lower)) .* ...
    (boundary.upper - boundary.lower);
end

function decs = clipDecs(decs, boundary)
decs = min(max(decs, boundary.lower), boundary.upper);
end

function output_paths = makeOutputPaths(outputDir, problemName, seed)
if isempty(seed)
    seed_part = 'seed_none';
else
    seed_part = regexprep(num2str(seed), '[^A-Za-z0-9]+', '_');
    seed_part = ['seed_' seed_part];
end
prefix = sprintf('%s_%s', problemName, seed_part);
output_paths = struct();
output_paths.resultsMat = fullfile(outputDir, [prefix '_results.mat']);
output_paths.paretoFront = fullfile(outputDir, [prefix '_PF.txt']);
output_paths.igdHistory = fullfile(outputDir, [prefix '_IGD.csv']);
end

function logf(verbose, varargin)
if verbose
    fprintf(varargin{:});
end
end

function writeNumericMatrix(filename, data, delimiter)
if isempty(data)
    fid = fopen(filename, 'w');
    if fid < 0
        error('CTAEA_RL_Dynamic:FileOpenFailed', 'Cannot open %s for writing.', filename);
    end
    fclose(fid);
else
    dlmwrite(filename, data, 'delimiter', delimiter, 'precision', '%.6f'); %#ok<DLMWT>
end
end
