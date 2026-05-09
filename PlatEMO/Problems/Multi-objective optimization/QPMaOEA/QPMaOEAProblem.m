classdef QPMaOEAProblem < PROBLEM
%QPMaOEAProblem - Base PlatEMO adapter for QPMaOEA benchmark problems.

    properties
        time = 0;
    end

    methods
        function name = SourceName(obj) %#ok<MANU>
            name = '';
        end

        function Setting(obj)
            name = obj.SourceName();
            if isempty(name)
                error('QPMaOEAProblem:MissingSourceName', ...
                    'Subclasses must override SourceName().');
            end
            try
                [~, boundary, ~, M, D, defaultMaxFE] = Initialization(name, obj.N, obj.time);
            catch err
                error('QPMaOEAProblem:MissingStandaloneCode', ...
                    ['Cannot initialize %s. Add the QPMaOEA repository root ', ...
                     'to the MATLAB path before using the PlatEMO adapter.\n%s'], ...
                    name, err.message);
            end

            if isempty(obj.M)
                obj.M = M;
            end
            if isempty(obj.D)
                obj.D = D;
            end
            if obj.maxFE == 10000
                obj.maxFE = defaultMaxFE;
            end
            obj.lower = boundary.lower(1:obj.D);
            obj.upper = boundary.upper(1:obj.D);
            obj.encoding = ones(1, obj.D);
        end

        function Population = EvaluationWithoutCounting(obj, PopDec)
            PopDec = obj.CalDec(PopDec);
            Population = SOLUTION(PopDec, obj.CalObj(PopDec), obj.CalCon(PopDec));
        end

        function PopObj = CalObj(obj, PopDec)
            Population = obj.EvaluateBySource(PopDec);
            PopObj = Population.objs;
        end

        function PopCon = CalCon(obj, PopDec)
            Population = obj.EvaluateBySource(PopDec);
            PopCon = Population.cons;
        end

        function SetTime(obj, time)
            obj.time = time;
            obj.optimum = obj.GetOptimum(10000);
            obj.PF = obj.GetPF();
        end

        function R = GetOptimum(obj, N)
            R = feval([obj.SourceName() '.GetOptimum'], N, obj.M, obj.time);
        end

        function R = GetPF(obj)
            R = feval([obj.SourceName() '.GetPF'], 100, obj.M, obj.time);
        end
    end

    methods(Access = private)
        function Population = EvaluateBySource(obj, PopDec)
            boundary.lower = obj.lower;
            boundary.upper = obj.upper;
            ProblemClass = str2func(obj.SourceName());
            Population = ProblemClass(PopDec, obj.M, boundary, obj.time);
        end
    end
end
