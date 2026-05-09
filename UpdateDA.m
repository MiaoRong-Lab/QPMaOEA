function UpdatedDA=UpdateDA(CA,DA,Q,W,ProblemClass,t)
% Update DA
% CA is the Archive that has  been updated.
% DA is the Archive that has not been updated
% Q  is the set of offspring
% W  is the set of weight vectors
% ProblemClass is the function handle of the problem class (optional).
% 关键修改：参考点W与目标函数同步加权，解决方向不匹配问题

%------------------------------- Copyright --------------------------------
% Copyright (c) 2023 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    %% 计算动态权重并对参考点加权（关键修改！）
    % 从CA获取当前时间步
    if nargin < 6 || isempty(t)
        t = [];
    end
    if isempty(t) && ~isempty(CA) && isprop(CA(1), 'time')
        t = CA(1).time;
    elseif isempty(t)
        t = 0;
    end
    M = size(W, 2);
    
    % 从问题类动态获取权重参数（适配D1/D2/D3类问题）
    if nargin < 5
        ProblemClass = [];
    end
    weights = GetDynamicWeights(ProblemClass, M, t);
    % 参考点同步加权，保持方向匹配
    W = W .* repmat(weights, size(W,1), 1);
    W = W ./ repmat(sqrt(sum(W.^2, 2)), 1, M);  % 重新归一化

    S=[];                                                       % S is the set used for output
    Hd=[DA,Q];
    N=size(W,1);
    [~,Region_Hd] = max(1-pdist2(real(Hd.objs),W,'cosine'),[],2);
    [~,Region_CA] = max(1-pdist2(CA.objs,W,'cosine'),[],2);     % associat the individuals in Hd and CA with their corresponding subregions
    itr=1;
    while length(S)<N && ~isempty(Hd)
        added_this_round = false;
        for i=1:N                                               % here i denotes the order of the subregion
            current_c=find(Region_CA==i);                       % current_c denotes that the current_c_th individual is/are already in the ith region
            if length(current_c)<itr 
                for j=1:itr-length(current_c)                   % j denotes the number of solutions from Hd that need to join into the region(i)
                    current_d=find(Region_Hd==i);
                    if isempty(current_d)~=1
                        [FrontNO,~]=NDSort(Hd(current_d).objs,inf);
                        O=Hd(current_d(FrontNO==1));            % O is the set of nondominated solutions from region(i) in Hd
                        [~,Region_O] = max(1-pdist2(real(O.objs),W,'cosine'),[],2);
                        Z = min(O.objs,[],1);
                        g_tch=max(abs(O.objs-repmat(Z,length(O),1))./W(Region_O,:),[],2);
                        [~,order]=min(g_tch);
                        x_best=O(order); 

                        Hd(current_d(Hd(current_d)==x_best))=[];% update Region_Hd
                        if isempty(Hd)==1
                            Region_Hd=[];
                        else
                            [~,Region_Hd] = max(1-pdist2(real(Hd.objs),W,'cosine'),[],2);
                        end    
                        if length(S)<N                          % add the best individual into S
                            S=cat(2,S,x_best);
                            added_this_round = true;
                        end
                    else
                        break;
                    end
               end
            end
            if length(S)==N
                break;
            end
        end
        if ~added_this_round
            break;
        end
        itr=itr+1;
    end
    if length(S)<N
        fallback=[S,CA];
        if isempty(fallback)
            UpdatedDA=[];
            return;
        end
        S=fallback(1:min(N,length(fallback)));
    end
    UpdatedDA=S;
end
