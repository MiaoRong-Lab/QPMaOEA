classdef QPMaOEA_PlatEMO < ALGORITHM
% <2026> <multi/many> <real> <constrained> <dynamic>
% QPMaOEA adapter for PlatEMO
% alpha --- 0.1 --- Q-learning learning rate
% gamma --- 0.9 --- Q-learning discount factor
% epsilon --- 0.5 --- Initial exploration rate
% changeInterval --- 50 --- Generations between environmental changes
% timeStep --- 0.25 --- Time increment after each environmental change

    methods
        function main(Algorithm, Problem)
            assert(exist('UpdateCA', 'file') == 2 && exist('UpdateDA', 'file') == 2, ...
                ['QPMaOEA standalone files are not on the MATLAB path. ', ...
                 'Add the repository root before running this PlatEMO adapter.']);

            [alpha, gamma, epsilon, change_interval, t_step] = ...
                Algorithm.ParameterSet(0.1, 0.9, 0.5, 50, 0.25);

            t = 0;
            setProblemTime(Problem, t);
            [W, Problem.N] = UniformPoint(Problem.N, Problem.M);
            boundary.lower = Problem.lower;
            boundary.upper = Problem.upper;
            M = Problem.M;
            D = Problem.D;
            N = size(W, 1);
            maxFE = Problem.maxFE;
            weight_class = getWeightClass(Problem);
            evaluator = @(Dec,~,~,~) Problem.Evaluation(Dec);

            Q_table = 0.01 * rand(4, 5);
            min_epsilon = 0.05;
            epsilon_decay = 0.95;
            elite_history = [];
            action_history = [];
            environment_counter = 0;
            generation = 0;
            last_IGD = inf;

            Population = Problem.Initialization(N);
            FE = Problem.FE;
            [CA, FE] = UpdateCA([], Population, W, D, M, boundary, t, FE, maxFE, weight_class, evaluator);
            Problem.FE = max(Problem.FE, FE);
            DA = UpdateDA(CA, [], Population, W, weight_class, t);

            while Algorithm.NotTerminated(CA)
                generation = generation + 1;

                if mod(generation, change_interval) == 0
                    true_pf = Problem.GetOptimum(500);
                    current_IGD = localIGD(CA.objs, true_pf);

                    CV_CA = sum(max(0, CA.cons), 2);
                    feasible_ratio = sum(CV_CA <= 0) / max(length(CA), 1);

                    t = t + t_step;
                    environment_counter = environment_counter + 1;
                    setProblemTime(Problem, t);
                    CA = evaluateWithoutCounting(Problem, CA.decs);
                    DA = evaluateWithoutCounting(Problem, DA.decs);

                    current_state = environment_counter;
                    if current_state > size(Q_table, 2)
                        Q_table = [Q_table, 0.01 * rand(4, current_state - size(Q_table, 2))]; %#ok<AGROW>
                    end

                    diversity = std(CA.decs, 0, 'all');
                    if isinf(last_IGD)
                        IGD_improvement = 0;
                    else
                        IGD_improvement = (last_IGD - current_IGD) * 100;
                    end

                    reward = 0.6 * IGD_improvement + ...
                             0.3 * feasible_ratio + ...
                             0.1 * diversity;

                    if ~isempty(action_history)
                        last_action = action_history(end);
                        last_state = max(1, current_state - 1);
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
                    epsilon = max(min_epsilon, epsilon * epsilon_decay);
                    action_history = [action_history; action]; %#ok<AGROW>

                    switch action
                        case 1
                            new_pop = Problem.Evaluation(randomDecs(N, boundary));
                            DA = UpdateDA(CA, [], new_pop, W, weight_class, t);

                        case 2
                            [FrontNo, ~] = NDSort(CA.objs, inf);
                            elite_idx = find(FrontNo == 1);
                            if numel(elite_idx) >= 5
                                sigma = 0.05 + 0.1 * exp(-0.2 * environment_counter);
                                perturbed = clipDecs(CA(elite_idx).decs + sigma * randn(numel(elite_idx), D), boundary);
                                new_pop = Problem.Evaluation(perturbed);
                                FE = Problem.FE;
                                [CA, FE] = UpdateCA(CA, new_pop, W, D, M, boundary, t, FE, maxFE, weight_class, evaluator);
                                Problem.FE = max(Problem.FE, FE);
                            end

                        case 3
                            if size(elite_history, 1) >= 20
                                n_reuse = min(50, size(elite_history, 1));
                                idx = randperm(size(elite_history, 1), n_reuse);
                                reused_pop = Problem.Evaluation(elite_history(idx, :));
                                FE = Problem.FE;
                                [CA, FE] = UpdateCA(CA, reused_pop, W, D, M, boundary, t, FE, maxFE, weight_class, evaluator);
                                Problem.FE = max(Problem.FE, FE);
                            end

                        case 4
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
                                history_decs = [history_decs; randomDecs(n_history - size(history_decs, 1), boundary)]; %#ok<AGROW>
                            else
                                history_decs = randomDecs(n_history, boundary);
                            end

                            mixed_decs = [random_decs; perturb_decs; history_decs];
                            if size(mixed_decs, 1) < N
                                mixed_decs = [mixed_decs; randomDecs(N - size(mixed_decs, 1), boundary)]; %#ok<AGROW>
                            end
                            mixed_pop = Problem.Evaluation(mixed_decs);
                            FE = Problem.FE;
                            [CA, FE] = UpdateCA(CA, mixed_pop, W, D, M, boundary, t, FE, maxFE, weight_class, evaluator);
                            Problem.FE = max(Problem.FE, FE);
                    end

                    [FrontNo, ~] = NDSort(CA.objs, inf);
                    elite_idx = find(FrontNo == 1);
                    if ~isempty(elite_idx)
                        elite_history = [elite_history; CA(elite_idx).decs]; %#ok<AGROW>
                        if size(elite_history, 1) > 200
                            elite_history = elite_history(end-199:end, :);
                        end
                    end

                    last_IGD = current_IGD;
                end

                Hm = [CA, DA];
                [FrontNo, ~] = NDSort(Hm.objs, inf);
                Pc = sum(FrontNo(1:length(CA)) == 1) / (length(CA) + eps);
                Pd = sum(FrontNo(length(CA)+1:end) == 1) / (length(DA) + eps);

                Q = [];
                for i = 1:size(W, 1)
                    if Pc > Pd
                        P1 = selectParent(CA);
                    else
                        P1 = selectParent(DA);
                    end
                    if rand() < Pc / (Pc + Pd + eps)
                        P2 = selectParent(CA);
                    else
                        P2 = selectParent(DA);
                    end
                    Q = [Q, generateOffspring(Problem, [P1, P2])]; %#ok<AGROW>
                end
                FE = Problem.FE;

                [CA, FE] = UpdateCA(CA, Q, W, D, M, boundary, t, FE, maxFE, weight_class, evaluator);
                Problem.FE = max(Problem.FE, FE);
                DA = UpdateDA(CA, DA, Q, W, weight_class, t);
            end
        end
    end
end

function weight_class = getWeightClass(Problem)
if ismethod(Problem, 'SourceName')
    weight_class = Problem.SourceName();
else
    weight_class = class(Problem);
end
end

function setProblemTime(Problem, t)
if ismethod(Problem, 'SetTime')
    Problem.SetTime(t);
elseif isprop(Problem, 'time')
    Problem.time = t;
end
end

function Population = evaluateWithoutCounting(Problem, PopDec)
if ismethod(Problem, 'EvaluationWithoutCounting')
    Population = Problem.EvaluationWithoutCounting(PopDec);
else
    PopDec = Problem.CalDec(PopDec);
    Population = SOLUTION(PopDec, Problem.CalObj(PopDec), Problem.CalCon(PopDec));
end
end

function P = selectParent(S)
number = length(S);
rnd = randi(number, 1, 2);
x_1 = rnd(1);
x_2 = rnd(2);
CV1 = sum(max(0, S(x_1).con), 2);
CV2 = sum(max(0, S(x_2).con), 2);
if CV1 > 0 && CV2 > 0
    P = S(randi(number, 1));
elseif CV1 <= 0 && CV2 > 0
    P = S(x_1);
elseif CV1 > 0 && CV2 <= 0
    P = S(x_2);
else
    [FrontNo, ~] = NDSort(S(rnd).objs, inf);
    if FrontNo(1) <= FrontNo(2)
        P = S(x_1);
    else
        P = S(x_2);
    end
end
end

function Offspring = generateOffspring(Problem, Parent)
[proC, disC, proM, disM] = deal(1, 20, 1, 20);
Parent = Parent.decs;
Parent1 = Parent(1:floor(end/2), :);
Parent2 = Parent(floor(end/2)+1:floor(end/2)*2, :);
[N, D] = size(Parent1);
beta = zeros(N, D);
mu = rand(N, D);
beta(mu <= 0.5) = (2 * mu(mu <= 0.5)).^(1 / (disC + 1));
beta(mu > 0.5) = (2 - 2 * mu(mu > 0.5)).^(-1 / (disC + 1));
beta = beta .* (-1).^randi([0, 1], N, D);
beta(rand(N, D) < 0.5) = 1;
beta(repmat(rand(N, 1) > proC, 1, D)) = 1;
PopDec = (Parent1 + Parent2) / 2 + beta .* (Parent1 - Parent2) / 2;

Lower = repmat(Problem.lower, N, 1);
Upper = repmat(Problem.upper, N, 1);
Site = rand(N, D) < proM / D;
mu = rand(N, D);
temp = Site & mu <= 0.5;
PopDec = min(max(PopDec, Lower), Upper);
PopDec(temp) = PopDec(temp) + (Upper(temp) - Lower(temp)) .* ...
    ((2 .* mu(temp) + (1 - 2 .* mu(temp)) .* ...
    (1 - (PopDec(temp) - Lower(temp)) ./ (Upper(temp) - Lower(temp))).^(disM + 1)).^(1 / (disM + 1)) - 1);
temp = Site & mu > 0.5;
PopDec(temp) = PopDec(temp) + (Upper(temp) - Lower(temp)) .* ...
    (1 - (2 .* (1 - mu(temp)) + 2 .* (mu(temp) - 0.5) .* ...
    (1 - (Upper(temp) - PopDec(temp)) ./ (Upper(temp) - Lower(temp))).^(disM + 1)).^(1 / (disM + 1)));
Offspring = Problem.Evaluation(PopDec);
end

function decs = randomDecs(n, boundary)
if n <= 0
    decs = zeros(0, numel(boundary.lower));
else
    decs = boundary.lower + rand(n, numel(boundary.lower)) .* ...
        (boundary.upper - boundary.lower);
end
end

function decs = clipDecs(decs, boundary)
decs = min(max(decs, boundary.lower), boundary.upper);
end

function score = localIGD(PopObj, PF)
if isempty(PopObj) || isempty(PF)
    score = inf;
else
    score = mean(min(pdist2(real(PF), real(PopObj)), [], 2));
end
end
