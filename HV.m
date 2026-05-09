function score = HV(PopObj, PF, nSamples)
%HV Deterministic approximate hypervolume for minimization problems.
%
%   SCORE = HV(POPOBJ, PF) estimates normalized hypervolume using a
%   deterministic low-discrepancy sample set. The estimate is intended for
%   comparable experiment logging across many objectives.

if nargin < 3 || isempty(nSamples)
    nSamples = 10000;
end

PopObj = real(PopObj);
PF = real(PF);

if isempty(PopObj) || isempty(PF)
    score = 0;
    return;
end

zmin = min(PF, [], 1);
zmax = max(PF, [], 1);
span = zmax - zmin;
span(span == 0) = 1;

PopObj = (PopObj - zmin) ./ span;
ref = ones(1, size(PopObj, 2)) * 1.1;
PopObj = PopObj(all(PopObj <= ref, 2), :);

if isempty(PopObj)
    score = 0;
    return;
end

samples = deterministicSamples(nSamples, size(PopObj, 2)) .* ref;
dominated = false(size(samples, 1), 1);
for i = 1:size(PopObj, 1)
    dominated = dominated | all(samples >= PopObj(i, :), 2);
end

score = prod(ref) * mean(dominated);
end

function samples = deterministicSamples(nSamples, nDim)
prime_pool = primes(200);
bases = sqrt(prime_pool(1:nDim));
samples = mod((1:nSamples)' .* bases, 1);
end
