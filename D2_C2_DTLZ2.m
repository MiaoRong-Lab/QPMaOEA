classdef D2_C2_DTLZ2 < handle
    properties(SetAccess = private)
        obj;
        dec;
        con;
        add;
        time;
    end
    properties(Constant)
        % 本测试问题：目标不随时间变化，约束随时间变化
        % 通过让约束半径 r(t) 随时间变化来实现动态性
        c_amp  = 0.2;   % 半径相对幅度（建议 0~0.5）
        c_freq = 0.10;  % 半径变化频率
    end
    methods
        %% 计算目标值与约束违反值（与 C1_DTLZ1 风格一致）
        function obj = D2_C2_DTLZ2(Dec,M,boundary,t)
            if nargin>0
                [N,D]=size(Dec);
                obj(1,N) = D2_C2_DTLZ2();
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
                % 计算静态 g（不随时间变化）
                g = sum((PopDec(:,M:end)-0.5).^2,2);
                % 目标函数（静态）
                PopObj = repmat(1+g,1,M) ...
                    .* fliplr(cumprod([ones(size(PopDec,1),1),cos(PopDec(:,1:M-1)*pi/2)],2)) ...
                    .* [ones(size(PopDec,1),1),sin(PopDec(:,M-1:-1:1)*pi/2)];

                % 计算“随时间变化”的约束违反值：r(t) = r0 * (1 + c_amp*sin(2*pi*c_freq*t))
                if M == 3, r0 = 0.2; else, r0 = 0.3; end
                r = r0 * (1 + D2_C2_DTLZ2.c_amp * sin(2*pi*D2_C2_DTLZ2.c_freq*t));
                PopCon = min( ...
                    min((PopObj-1).^2 + repmat(sum(PopObj.^2,2),1,M) - PopObj.^2 - r^2,[],2), ...
                    sum((PopObj-1/sqrt(M)).^2,2) - r^2 ...
                );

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
        %% 在帕累托前沿上生成点（目标静态，约束动态）
        function R = GetOptimum(N,M,t)
            R = UniformPoint(N,M);
            R = R./repmat(sqrt(sum(R.^2,2)),1,M);
            if nargin >= 3
                if M == 3, r0 = 0.2; else, r0 = 0.3; end
                r = r0 * (1 + D2_C2_DTLZ2.c_amp * sin(2*pi*D2_C2_DTLZ2.c_freq*t));
                infea = min( ...
                    min((R-1).^2 + repmat(sum(R.^2,2),1,M) - R.^2 - r^2,[],2), ...
                    sum((R-1/sqrt(M)).^2,2) - r^2 ...
                ) > 0;
                R = R(~infea,:);
            else
                if M == 3, r = 0.2; else, r = 0.3; end
                infea = min( ...
                    min((R-1).^2 + repmat(sum(R.^2,2),1,M) - R.^2 - r^2,[],2), ...
                    sum((R-1/sqrt(M)).^2,2) - r^2 ...
                ) > 0;
                R(infea,:) = [];
            end
        end
        %% 生成 PF 图像（矩阵形式，使用动态约束）
        function R = GetPF(N,M,t)
            if M == 2
                R = D2_C2_DTLZ2.GetOptimum(100,M,t);
            elseif M == 3
                a = linspace(0,pi/2,30)';
                x = sin(a)*cos(a');
                y = sin(a)*sin(a');
                z = cos(a)*ones(size(a'));
                R = [x(:),y(:),z(:)];
                if M == 3, r0 = 0.2; else, r0 = 0.3; end
                r = r0 * (1 + D2_C2_DTLZ2.c_amp * sin(2*pi*D2_C2_DTLZ2.c_freq*t));
                fes = min( ...
                    min((R-1).^2 + repmat(sum(R.^2,2),1,3) - R.^2 - r^2,[],2), ...
                    sum((R-1/sqrt(3)).^2,2) - r^2 ...
                ) <= 0;
                R = R(fes,:);
            else
                R = [];
            end
        end
    end
end