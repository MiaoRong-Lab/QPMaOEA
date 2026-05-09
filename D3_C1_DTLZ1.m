classdef D3_C1_DTLZ1 < handle
    properties(SetAccess = private)
        obj;
        dec;
        con;
        add;
        time;
    end
    properties(Constant)
        % 本测试问题：目标与约束均随时间变化
        % 目标动态参数（DTLZ1：动态中心与权重）
        f = 0.1;        % 动态中心幅度
        n = 0.1;        % 动态中心频率
        w_amp = 0.3;    % 目标权重幅度
        w_freq = 0.08;  % 目标权重频率
        % 约束动态阈值参数
        c_amp  = 0.2;   % 阈值幅度（建议 0~0.5）
        c_freq = 0.10;  % 阈值频率
    end
    methods
        %% 问题的默认设置 - Default settings of the problem
        %% 计算目标函数值和约束违反值 - Calculate objective values and constraint violations
        function obj = D3_C1_DTLZ1(Dec,M,boundary,t)
            % 评估函数：计算种群的目标函数值和约束违反值
            % 输入参数:
            %   varargin{1} - 决策变量矩阵
            %   varargin{2:end} - 其他参数
            % 返回: 包含目标函数值和约束违反值的种群对象
            if nargin>0
                [N,D]=size(Dec);
                obj(1,N) = D3_C1_DTLZ1();
                PopDec = Dec;  % 获取决策变量矩阵
                lower=boundary.lower;
                upper=boundary.upper;
                % 设置时间步（可选，向后兼容）
                if nargin >= 4
                    [obj.time] = deal(t);
                else
                    [obj.time] = deal(0);
                    t = 0;
                end

                % 边界处理：将决策变量限制在上下界范围内
                PopDec = max(min(PopDec,repmat(upper,size(PopDec,1),1)),repmat(lower,size(PopDec,1),1));

                % 计算动态 g 函数值（动态中心与多峰项随 t 变化）
                g = zeros(size(PopDec,1),1);
                for k = M:D
                    phase_shift = (k - M) * pi / (D - M + 1);
                    center_k = 0.5 + D3_C1_DTLZ1.f * sin(2*pi*D3_C1_DTLZ1.n*t + phase_shift);
                    g = g + (PopDec(:,k) - center_k).^2 - cos(20*pi*(PopDec(:,k) - center_k));
                end
                g = 100 * (D - M + 1 + g);

                % 计算目标函数值（原始空间）
                % 使用DTLZ1的目标函数公式：f_i = 0.5 * (1+g) * product(x_1:x_{i-1}) * (1-x_i)
                PopObj_original = 0.5*repmat(1+g,1,M).*fliplr(cumprod([ones(size(PopDec,1),1),PopDec(:,1:M-1)],2)).*[ones(size(PopDec,1),1),1-PopDec(:,M-1:-1:1)];

                % 在原始空间计算约束违反值（避免可行域不匹配）
                % 形式：f_M/0.6 + sum(f_1:M-1/0.5) - T(t) <= 0
                % 其中 T(t) = 1 + c_amp*sin(2*pi*c_freq*t)
                T_t = 1 + D3_C1_DTLZ1.c_amp * sin(2*pi*D3_C1_DTLZ1.c_freq*t);
                PopCon = PopObj_original(:,end)/0.6 + sum(PopObj_original(:,1:end-1)/0.5,2) - T_t;

                % 应用动态目标权重（实现PF随时间变化）
                weights = zeros(1,M);
                for i = 1:M
                    phase_shift = (i - 1) * pi / M;
                    weights(i) = 0.5 + D3_C1_DTLZ1.w_amp * sin(2*pi*D3_C1_DTLZ1.w_freq*t + phase_shift);
                end
                PopObj = PopObj_original .* repmat(weights,size(PopDec,1),1);

                % 创建种群对象并更新函数评估次数
                % 预分配对象数组以避免"输入参数的数目不足"错误
                % 预分配对象数组
                % 为每个对象设置属性
                for i = 1:N
                    obj(i).obj = PopObj(i,:);
                    obj(i).con = PopCon(i,:);
                    obj(i).dec = PopDec(i,:);           % 决策变量
                    obj(i).time = t;
    %                 obj(i).add = AddProper(i,:);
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
            % 生成帕累托前沿上的均匀分布点
            % 输入参数:
            %   N - 需要生成的点数
            % 返回: 帕累托前沿上的参考点
            R_original = UniformPoint(N,M)/2;  % 生成均匀分布点并缩放
            
            % 计算动态约束阈值（与测试问题一致）
            if nargin >= 3
                T_t = 1 + D3_C1_DTLZ1.c_amp * sin(2*pi*D3_C1_DTLZ1.c_freq*t);
            else
                T_t = 1;
            end
            
            % 在原始空间进行约束筛选
            lin_con = R_original(:,end)/0.6 + sum(R_original(:,1:end-1)/0.5,2) - T_t;
            R_original = R_original(lin_con <= 0,:);
            
            % 应用动态权重（当提供 t 时）
            if nargin >= 3
                weights = zeros(1,M);
                for i = 1:M
                    phase_shift = (i - 1) * pi / M;
                    weights(i) = 0.5 + D3_C1_DTLZ1.w_amp * sin(2*pi*D3_C1_DTLZ1.w_freq*t + phase_shift);
                end
                R = R_original .* repmat(weights,size(R_original,1),1);
            else
                R = R_original;
            end
        end

        %% 生成帕累托前沿的图像（原始空间动态约束筛选后加权）
        function R = GetPF(N,M,t)
            % 根据目标函数数量生成帕累托前沿
            % 返回: 帕累托前沿的表示

            if M == 2
                % 2目标问题：直接调用GetOptimum（已包含约束筛选）
                R = D3_C1_DTLZ1.GetOptimum(100,M,t);
            elseif M == 3
                % 3目标问题：生成网格化的帕累托前沿
                a = linspace(0,1,10)';  % 在[0,1]区间上生成10个点
                base_R = {a*a'/2,a*(1-a')/2,(1-a)*ones(size(a'))/2};  % 生成3D帕累托前沿
                R_original = [base_R{1}(:), base_R{2}(:), base_R{3}(:)];
                
                % 计算动态约束阈值（与测试问题一致）
                T_t = 1 + D3_C1_DTLZ1.c_amp * sin(2*pi*D3_C1_DTLZ1.c_freq*t);
                
                % 在原始空间进行约束筛选
                lin_con = R_original(:,end)/0.6 + sum(R_original(:,1:end-1)/0.5,2) - T_t;
                R_original = R_original(lin_con <= 0,:);
                
                % 应用动态权重
                weights = zeros(1, 3);
                for i = 1:3
                    phase_shift = (i - 1) * pi / 3;
                    weights(i) = 0.5 + D3_C1_DTLZ1.w_amp * sin(2*pi*D3_C1_DTLZ1.w_freq*t + phase_shift);
                end
                R = R_original .* repmat(weights,size(R_original,1),1);
            else
                % 与当前 C1_DTLZ3 一致：返回空数组
                R = [];
            end
        end
    end
end