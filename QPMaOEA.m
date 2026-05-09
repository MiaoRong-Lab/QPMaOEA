function varargout = QPMaOEA(varargin)
%QPMAOEA Paper-name entry point for the Q-learning prediction algorithm.
%
%   PF = QPMaOEA(...) returns the final archive objective matrix and
%   forwards all options to CTAEA_RL_Dynamic(...).

if nargout == 0
    CTAEA_RL_Dynamic(varargin{:});
else
    [varargout{1:nargout}] = CTAEA_RL_Dynamic(varargin{:});
end
end
