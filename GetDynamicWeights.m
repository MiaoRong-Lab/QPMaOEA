function weights = GetDynamicWeights(ProblemClass, M, t)
%GETDYNAMICWEIGHTS Return objective weights used by dynamic test problems.
%
%   D1 and D3 problem classes expose constant w_amp and w_freq properties.
%   D2 and engineering problems keep fixed objective directions, so the
%   returned vector is uniform.

w_amp = 0;
w_freq = 0;

class_name = '';
if nargin >= 1 && ~isempty(ProblemClass)
    if isa(ProblemClass, 'function_handle')
        class_name = func2str(ProblemClass);
    elseif ischar(ProblemClass) || isstring(ProblemClass)
        class_name = char(ProblemClass);
    end
end

if ~isempty(class_name)
    meta_class = meta.class.fromName(class_name);
    if ~isempty(meta_class)
        property_names = {meta_class.PropertyList.Name};
        if ismember('w_amp', property_names) && ismember('w_freq', property_names)
            w_amp = eval([class_name '.w_amp']);
            w_freq = eval([class_name '.w_freq']);
        end
    end
end

weights = zeros(1, M);
for i = 1:M
    phase_shift = (i - 1) * pi / M;
    weights(i) = 0.5 + w_amp * sin(2 * pi * w_freq * t + phase_shift);
end
end
