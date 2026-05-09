function [UpdatedCA,FE]=UpdateCA(CA,Q,W,D,M,boundary,t,FE,maxFE,ProblemClass,Evaluator)
% Update CA
% CA is the Archive that has not been updated.
% Q is the set of offspring.
% ProblemClass is the function handle of the problem class.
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
if nargin < 11 || isempty(Evaluator)
    Evaluator = @(Dec,M,boundary,t) ProblemClass(Dec,M,boundary,t);
end
weights = GetDynamicWeights(ProblemClass, M, t);
% 参考点同步加权，保持方向匹配
W = W .* repmat(weights, size(W,1), 1);
W = W ./ repmat(sqrt(sum(W.^2, 2)), 1, M);  % 重新归一化

S=[];       %输出
Sc=[];% Sc is used to collect feasible solutions
N=size(W,1);
Hc=[CA,Q];
CV = sum(max(0, Hc.cons), 2);
Sc=[Sc,Hc(CV==0)];
if length(Sc)==N
    UpdatedCA=Sc;
elseif length(Sc)>N
    [FrontNO,MaxNO]=NDSort(Sc.objs,inf);
    for i=1:MaxNO
        S=cat(2,S,Sc(FrontNO==i));
        if length(S)>=N
            break;
        end
    end
    while length(S)>N
        %normalization
        Zmax=max(S.objs,[],1);
        Zmin=min(S.objs,[],1);
        SPopObj=(S.objs-repmat(Zmin,size(S.objs,1),1))./(repmat(Zmax,size(S.objs,1),1)-repmat(Zmin,size(S.objs,1),1));

        [~,Region] = max(1-pdist2(SPopObj,W,'cosine'),[],2);% associate each solution in S with their corresponding subregion
        [value,~]=sort(Region,'ascend');
        flag=max(value);
        counter=histcounts(value,1:flag+1);                        % counter denotes the number of indiviudals in each subregion
        [~,most_crowded]=max(counter);
        S_crowdest=S(Region==most_crowded);                 % S_crowdest is the set of individuals from the most crowded subregion
        dist=pdist2(S_crowdest.objs,S_crowdest.objs);
        dist(dist==0)=inf;
        [row,~]=find(min(min(dist))==dist);
        St=S_crowdest(row);                                 % St is the set of individuals having the smallest distance in S_crowdest
        [~,Region_St] = max(1-pdist2(St.objs,W,'cosine'),[],2);
        Z = min(St.objs,[],1);
        g_tch=max(abs(St.objs-repmat(Z,length(St),1))./W(Region_St,:),[],2);
        [~,order]=max(g_tch);
        x_wrost=St(order);
        S=setdiff(S,x_wrost);
    end
    UpdatedCA=S;

elseif length(Sc)<N
    SI=setdiff(Hc,Sc);
    if length(Sc)<N/4
        if isempty(Sc)
            DS = [];
        else
            [FrontNO_sc, ~] = NDSort(Sc.objs, inf);
            DS = Sc(FrontNO_sc == 1);  % 取第一层非支配解
        end
        if ~isempty(DS)
            SI_position = SI.decs;  % 获取不可行解的决策变量
            % 随机选择引导解并生成新解
            new_SI_position = zeros(size(SI_position));
            for i = 1:size(SI_position,1)
                x = SI_position(i,:);
                x_guide = DS(randi(length(DS))).decs;  % 随机选一个引导解
                new_x = x + rand*(x_guide - x);       % 公式(7)
                for j=1:D
                    if(new_x(j)>boundary.upper(j))
                        new_x(j)=boundary.upper(j);
                    elseif(new_x(j)<boundary.lower(j))
                        new_x(j)=boundary.lower(j);
                    end
                end
                new_SI_position(i,:)=new_x;
            end
            new_SI=Evaluator(new_SI_position,M,boundary,t);
            FE = FE + length(new_SI);    % 评估计数
            if FE >= maxFE
                UpdatedCA = CA; return;
            end
            new_CV=sum(max(0,new_SI.cons),2);
            SI=[SI,new_SI(new_CV>0)];
            Sc=[Sc, new_SI(new_CV == 0)];
            if length(Sc)==N
                UpdatedCA=Sc;
            elseif length(Sc)>N
                [FrontNO,MaxNO]=NDSort(Sc.objs,inf);
                for i=1:MaxNO
                    S=cat(2,S,Sc(FrontNO==i));
                    if length(S)>=N
                        break;
                    end
                end
                while length(S)>N
                    %normalization
                    Zmax=max(S.objs,[],1);
                    Zmin=min(S.objs,[],1);
                    SPopObj=(S.objs-repmat(Zmin,size(S.objs,1),1))./(repmat(Zmax,size(S.objs,1),1)-repmat(Zmin,size(S.objs,1),1));

                    [~,Region] = max(1-pdist2(SPopObj,W,'cosine'),[],2);% associate each solution in S with their corresponding subregion
                    [value,~]=sort(Region,'ascend');
                    flag=max(value);
                    counter=histcounts(value,1:flag+1);                        % counter denotes the number of indiviudals in each subregion
                    [~,most_crowded]=max(counter);
                    S_crowdest=S(Region==most_crowded);                 % S_crowdest is the set of individuals from the most crowded subregion
                    dist=pdist2(S_crowdest.objs,S_crowdest.objs);
                    dist(dist==0)=inf;
                    [row,~]=find(min(min(dist))==dist);
                    St=S_crowdest(row);                                 % St is the set of individuals having the smallest distance in S_crowdest
                    [~,Region_St] = max(1-pdist2(St.objs,W,'cosine'),[],2);
                    Z = min(St.objs,[],1);
                    g_tch=max(abs(St.objs-repmat(Z,length(St),1))./W(Region_St,:),[],2);
                    [~,order]=max(g_tch);
                    x_wrost=St(order);
                    S=setdiff(S,x_wrost);
                end
                UpdatedCA=S;
            elseif length(Sc)<N
                f1=sum(max(0,SI.cons),2);
                [~,Region_SI] = max(1-pdist2(SI.objs,W,'cosine'),[],2);
                Z = min(SI.objs,[],1) ;
                f2=max(abs(SI.objs-repmat(Z,length(SI),1))./W(Region_SI,:),[],2);
                PopObj=[f1,f2];
                [FrontNO,MaxNO]=NDSort(PopObj,inf);
                S=[S,Sc];
                for i=1:MaxNO
                    S=cat(2,S,SI(FrontNO==i));
                    if length(S)>=N
                        last=i;
                        break;
                    end
                end
                F_last=SI(FrontNO==last);	% find the individuals in the last front joined into S
                delete_n=size(S,2)-N;
                CV=sum(max(0,F_last.cons),2);
                [~,index]=sort(CV,'descend');
                x_wrost=F_last(index(1:delete_n));
                S=setdiff(S,x_wrost);
                UpdatedCA=S;
            end
        elseif isempty(DS)
             f1=sum(max(0,vertcat(SI.cons)),2);
        [~,Region_SI] = max(1-pdist2(vertcat(SI.objs),W,'cosine'),[],2);
        Z = min(vertcat(SI.objs),[],1) ;
        f2=max(abs(vertcat(SI.objs)-repmat(Z,length(SI),1))./W(Region_SI,:),[],2);
        PopObj=[f1,f2];
        [FrontNO,MaxNO]=NDSort(PopObj,inf);
        S=[S,Sc];
        for i=1:MaxNO
            S=cat(2,S,SI(FrontNO==i));
            if length(S)>=N
                last=i;
                break;
            end
        end
        F_last=SI(FrontNO==last);	% find the individuals in the last front joined into S
        delete_n=size(S,2)-N;
        CV=sum(max(0,vertcat(F_last.cons)),2);
        [~,index]=sort(CV,'descend');
        x_wrost=F_last(index(1:delete_n));
        if ~isempty(x_wrost)
            S=setdiff(S,x_wrost);
        end
        UpdatedCA=S;
        end
    else
        f1=sum(max(0,SI.cons),2);
        [~,Region_SI] = max(1-pdist2(SI.objs,W,'cosine'),[],2);
        Z = min(SI.objs,[],1) ;
        f2=max(abs(SI.objs-repmat(Z,length(SI),1))./W(Region_SI,:),[],2);
        PopObj=[f1,f2];
        [FrontNO,MaxNO]=NDSort(PopObj,inf);
        S=[S,Sc];
        for i=1:MaxNO
            S=cat(2,S,SI(FrontNO==i));
            if length(S)>=N
                last=i;
                break;
            end
        end
        F_last=SI(FrontNO==last);	% find the individuals in the last front joined into S
        delete_n=size(S,2)-N;
        CV=sum(max(0,F_last.cons),2);
        [~,index]=sort(CV,'descend');
        x_wrost=F_last(index(1:delete_n));
        S=setdiff(S,x_wrost);
        UpdatedCA=S;
    end
end
end
