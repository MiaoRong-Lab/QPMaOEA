function [Population,boundary,W,M,D,maxFE,ProblemClass,ProblemName]=Initialization(Problem,N,t)
switch Problem
    case 'D1_C1_DTLZ1'
        ProblemClass = @D1_C1_DTLZ1;  
        ProblemName = 'D1_C1_DTLZ1';  
        M=3;
        D=M+4;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 500*N;
            case 5,  maxFE = 800*N;
            case 8,  maxFE = 1000*N;
        end
    case 'D1_C2_DTLZ2'
        ProblemClass = @D1_C2_DTLZ2;  
        ProblemName = 'D1_C2_DTLZ2';   
        M=8;
        D=M+9;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 300*N;
            case 5,  maxFE = 480*N;
            case 8,  maxFE = 600*N;
        end
    case 'D2_C1_DTLZ1'
        ProblemClass = @D2_C1_DTLZ1;  
        ProblemName = 'D2_C1_DTLZ1'; 
        M=8;
        D=M+4;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 500*N;
            case 5,  maxFE = 800*N;
            case 8,  maxFE = 1000*N;
        end
    case 'D2_C2_DTLZ2'
        ProblemClass = @D2_C2_DTLZ2;  
        ProblemName = 'D2_C2_DTLZ2';   
        M=8;
        D=M+9;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 300*N;
            case 5,  maxFE = 480*N;
            case 8,  maxFE = 600*N;
        end
    case 'D3_C1_DTLZ1'
        ProblemClass = @D3_C1_DTLZ1;  
        ProblemName = 'D3_C1_DTLZ1';   
        M=8;
        D=M+4;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 500*N;
            case 5,  maxFE = 800*N;
            case 8,  maxFE = 1000*N;
        end
    case 'D3_C2_DTLZ2'
        ProblemClass = @D3_C2_DTLZ2;  
        ProblemName = 'D3_C2_DTLZ2';   
        M=8;
        D=M+9;
        [W,N] = UniformPoint(N,M);
        boundary.lower  = zeros(1,D);
        boundary.upper  = ones(1,D);
        Dec=boundary.lower+rand(N,D).*(boundary.upper-boundary.lower);
        Population=ProblemClass(Dec,M,boundary,t);
        switch M
            case 3,  maxFE = 300*N;
            case 5,  maxFE = 480*N;
            case 8,  maxFE = 600*N;
        end
    case 'PortfolioOptimization'
        ProblemClass = @PortfolioOptimization;
        ProblemName = 'PortfolioOptimization';
        M = 4;          
        D = 7;          
        [W,N] = UniformPoint(N,M);
        boundary.lower = zeros(1, D);
        boundary.upper = ones(1, D);
        Dec = boundary.lower + rand(N,D) .* (boundary.upper - boundary.lower);
        Population = ProblemClass(Dec, M, boundary, t);
        maxFE = 180*N; 
end