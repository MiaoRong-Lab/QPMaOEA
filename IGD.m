function score = IGD(PopObj, PF)
%IGD Inverted generational distance for minimization problems.
%
%   SCORE = IGD(POPOBJ, PF) returns the average Euclidean distance from
%   each reference Pareto-front point in PF to its nearest solution in
%   POPOBJ.

PopObj = real(PopObj);
PF = real(PF);

if isempty(PopObj) || isempty(PF)
    score = inf;
    return;
end

score = mean(min(pdist2(PF, PopObj), [], 2));
end
