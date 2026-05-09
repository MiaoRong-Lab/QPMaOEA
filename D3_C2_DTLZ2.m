classdef D3_C2_DTLZ2 < handle
    properties(SetAccess = private)
        obj;
        dec;
        con;
        add;
        time;
    end
    properties(Constant)
        % 本测试问题：目标与约束均随时间变化
        % 目标动态参数（DTLZ2：动态中心与权重）
        f = 0.1;        % 动态中心幅度
        n = 0.1;        % 动态中心频率
        w_amp = 0.3;    % 目标权重幅度
        w_freq = 0.08;  % 目标权重频率
        % 约束动态半径参数
        c_amp  = 0.2;   % 半径相对幅度（建议 0~0.5）
        c_freq = 0.10;  % 半径变化频率
    end
    methods
        %% 计算目标值与约束违反值（与 C1_DTLZ1 风格一致）
        function obj = D3_C2_DTLZ2(Dec,M,boundary,t)
            if nargin>0
                [N,D]=size(Dec);
                obj(1,N) = D3_C2_DTLZ2();
                PopDec = Dec;
                lower=boundary.lower;
                upper=boundary.upper;
                % 设置时间步（可选，向后兼容）
                if nargin >= 4
                    [obj.time] = deal(t);
                else
                    [obj.time] = deal(0);
                    t = 0;
                end
                % 边界处理
                PopDec = max(min(PopDec,repmat(upper,size(PopDec,1),1)),repmat(lower,size(PopDec,1),1));
                % 计算动态 g（中心随 t 变化）
                g = zeros(size(PopDec,1),1);
                for k = M:D
                    phase_shift = (k - M) * pi / (D - M + 1);
                    center_k = 0.5 + D3_C2_DTLZ2.f * sin(2*pi*D3_C2_DTLZ2.n*t + phase_shift);
                    g = g + (PopDec(:,k) - center_k).^2;
                end
                % 目标函数（原始空间）
                PopObj_original = repmat(1+g,1,M) ...
                    .* fliplr(cumprod([ones(size(PopDec,1),1),cos(PopDec(:,1:M-1)*pi/2)],2)) ...
                    .* [ones(size(PopDec,1),1),sin(PopDec(:,M-1:-1:1)*pi/2)];

                % 在原始空间计算约束（避免可行域不匹配）
                if M == 3, r0 = 0.2; else, r0 = 0.3; end
                r = r0 * (1 + D3_C2_DTLZ2.c_amp * sin(2*pi*D3_C2_DTLZ2.c_freq*t));
                PopCon = min( ...
                    min((PopObj_original-1).^2 + repmat(sum(PopObj_original.^2,2),1,M) - PopObj_original.^2 - r^2,[],2), ...
                    sum((PopObj_original-1/sqrt(M)).^2,2) - r^2 ...
                );

                % 应用动态权重到目标函数（实现PF随时间变化，支持预测）
                weights = zeros(1,M);
                for i = 1:M
                    phase_shift = (i - 1) * pi / M;
                    weights(i) = 0.5 + D3_C2_DTLZ2.w_amp * sin(2*pi*D3_C2_DTLZ2.w_freq*t + phase_shift);
                end
                PopObj = PopObj_original .* repmat(weights,size(PopDec,1),1);

                % 构造对象数组
                for i = 1:N
                    obj(i).obj = PopObj(i,:);
                    obj(i).con = PopCon(i,:);
                    obj(i).dec = PopDec(i,:);
                    obj(i).time = t;
                end
            end
        end
        function value = decs(obj)
            value = cat(1, obj.dec);
        end
        function value = objs(obj)
            value = cat(1, obj.obj);
        end
        function value = cons(obj)
            value = cat(1, obj.con);
        end
        function value = times(obj)
            value = cat(1, obj.time);
        end
    end
    methods(Static)
        %% 在帕累托前沿上生成点（原始空间动态约束筛选后加权）
        function R = GetOptimum(N,M,t)
            R_original = UniformPoint(N,M);
            R_original = R_original./repmat(sqrt(sum(R_original.^2,2)),1,M);
            
            % 计算动态约束半径（与测试问题一致）
            if M == 3, r0 = 0.2; else, r0 = 0.3; end
            if nargin >= 3
                r = r0 * (1 + D3_C2_DTLZ2.c_amp * sin(2*pi*D3_C2_DTLZ2.c_freq*t));
            else
                r = r0;
            end
            
            % 在原始空间进行约束筛选
            infea = min( ...
                min((R_original-1).^2 + repmat(sum(R_original.^2,2),1,M) - R_original.^2 - r^2,[],2), ...
                sum((R_original-1/sqrt(M)).^2,2) - r^2 ...
            ) > 0;
            R_original = R_original(~infea,:);
            
            % 应用动态权重（当提供 t 时）
            if nargin >= 3
                weights = zeros(1,M);
                for i = 1:M
                    phase_shift = (i - 1) * pi / M;
                    weights(i) = 0.5 + D3_C2_DTLZ2.w_amp * sin(2*pi*D3_C2_DTLZ2.w_freq*t + phase_shift);
                end
                R = R_original .* repmat(weights,size(R_original,1),1);
            else
                R = R_original;
            end
        end
        %% 生成 PF 图像（原始空间动态约束筛选后加权）
        function R = GetPF(N,M,t)
            if M == 2
                % 2目标问题：直接调用GetOptimum（已包含约束筛选）
                R = D3_C2_DTLZ2.GetOptimum(100,M,t);
            elseif M == 3
                % 3目标问题：生成网格化的帕累托前沿
                a = linspace(0,pi/2,30)';
                x = sin(a)*cos(a');
                y = sin(a)*sin(a');
                z = cos(a)*ones(size(a'));
                R_original = [x(:),y(:),z(:)];
                
                % 计算动态约束半径（与测试问题一致）
                r0 = 0.2;
                r = r0 * (1 + D3_C2_DTLZ2.c_amp * sin(2*pi*D3_C2_DTLZ2.c_freq*t));
                
                % 在原始空间进行约束筛选
                fes = min( ...
                    min((R_original-1).^2 + repmat(sum(R_original.^2,2),1,3) - R_original.^2 - r^2,[],2), ...
                    sum((R_original-1/sqrt(3)).^2,2) - r^2 ...
                ) <= 0;
                R_original = R_original(fes,:);
                
                % 应用动态权重
                weights = zeros(1, 3);
                for i = 1:3
                    phase_shift = (i - 1) * pi / 3;
                    weights(i) = 0.5 + D3_C2_DTLZ2.w_amp * sin(2*pi*D3_C2_DTLZ2.w_freq*t + phase_shift);
                end
                R = R_original .* repmat(weights,size(R_original,1),1);
            else
                R = [];
            end
        end
    end
end