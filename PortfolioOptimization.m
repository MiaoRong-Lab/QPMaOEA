classdef PortfolioOptimization < handle
    properties(SetAccess = private)
        obj;
        dec;
        con;
        add;
        time;
    end
    
    methods
        function obj = PortfolioOptimization(Dec, M, boundary, t)   
            if nargin > 0
                [N, D] = size(Dec);
                obj(1,N) = PortfolioOptimization();
                PopDec = Dec;
                
                % 边界处理
                lower = boundary.lower;
                upper = boundary.upper;
                PopDec = max(min(PopDec, repmat(upper, N, 1)), repmat(lower, N, 1));
                [Returns, Costs, Uncertainties, Risks, Liquidity, x_prev] = PortfolioOptimization.GetMarketData(t, D);
                
                R_mid = mean(Returns, 2)';        
                U_mid = mean(Uncertainties, 2)';  
                L_mid = mean(Liquidity, 2)';     
                PopObj = zeros(N, M);
                PopCon = zeros(N, 1);
                
                for i = 1:N
                    x = PopDec(i, :);
                    sum_x = sum(x);
                    if sum_x == 0
                        x_norm = ones(1, D) / D;
                    else
                        x_norm = x / sum_x;
                    end
                    gross_return = sum(x_norm .* R_mid);
                    trans_cost = sum(Costs .* abs(x_norm - x_prev));
                    net_return = gross_return - trans_cost;
                    
                    PopObj(i, 1) = -net_return;
                    PopObj(i, 2) = sum(x_norm .* U_mid);
                    PopObj(i, 3) = sum(x_norm .* Risks);
                    PopObj(i, 4) = -sum(x_norm .* L_mid);
                    PopCon(i) = abs(sum_x - 1) - 1e-4; % 允许 1e-4 的误差
                end
                for i = 1:N
                    obj(i).obj = PopObj(i, :);
                    obj(i).con = PopCon(i, :);
                    obj(i).dec = PopDec(i, :);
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
    end
    
    methods(Static)
        %% 生成动态市场数据
        function [Returns, Costs, Uncertainties, Risks, Liquidity, x_prev] = GetMarketData(t, D)
            period = floor(t) + 1; 
            
            % === 初始化矩阵 ===
            Returns = zeros(D, 2);
            Costs = zeros(1, D);
            Uncertainties = zeros(D, 2);
            Risks = zeros(1, D);
            Liquidity = zeros(D, 2);
            r_free = 0.04; 
            Returns(7, :) = [r_free, r_free]; 
            r_high_base = 0.08 + (period - 1) * 0.01;
            Returns(4, :) = [r_high_base - 0.02, r_high_base + 0.02];
            Returns(1, :) = [0.05, 0.06];
            Returns(2, :) = [0.06, 0.07];
            Returns([3,5,6], :) = repmat([0.055, 0.075], 3, 1);
            Uncertainties(7, :) = [0, 0];
            Uncertainties(1, :) = [0.02, 0.04];
            Uncertainties(4, :) = [0.15, 0.25];
            dynamic_assets = [2, 3, 5, 6];
            asset_phase = (1:numel(dynamic_assets))';
            Uncertainties(dynamic_assets, :) = 0.05 + 0.1 * [ ...
                0.5 + 0.5 * sin(0.73 * period + asset_phase), ...
                0.5 + 0.5 * cos(0.61 * period + asset_phase)];
            Risks(7) = 0;
            Risks(1) = 0.02;
            Risks(4) = 0.12;
            Risks(dynamic_assets) = 0.05 + 0.03 * ...
                (0.5 + 0.5 * sin(0.47 * period + asset_phase'));
            Costs(:) = 0.002;
            Liquidity(2, :) = [0.9, 1.0];
            Liquidity(7, :) = [0.8, 0.9];
            Liquidity(4, :) = [0.3, 0.5];
            Liquidity([1,3,5,6], :) = repmat([0.5, 0.7], 4, 1);
            
            if period == 1
                x_prev = ones(1, D) / D;
            else
                prev_alloc = ones(1, D) * ((1 - 0.05 - 0.2) / 5); % 剩余分给其他
                prev_alloc(7) = 0.05; % Risk-free 保持低位
                prev_alloc(4) = 0.2 + (period - 2) * 0.02; % Asset 4 逐渐增加
                x_prev = prev_alloc / sum(prev_alloc);
            end
        end
        
        function R = GetOptimum(N, M, ~)
            [W, N] = UniformPoint(N, M);
            ideal = [-0.20, 0.05, 0.01, -1.0];
            nadir = [0.00, 0.20, 0.15, -0.1];
            R = W .* repmat(nadir - ideal, N, 1) + repmat(ideal, N, 1);
        end
        function R = GetPF(N, M, t)
             R = PortfolioOptimization.GetOptimum(N, M, t);
        end
    end
end
