clc
clear
close all;

%% -------------------- Problem Definition --------------------
CostFunction=@(x) fitness(x); % Cost(Objective) Function
VarSize = [5,4];             % Number Of Decision Variables

VarMin = 0*ones(VarSize(1),VarSize(2));    % Lower Bound
VarMax = 1*ones(VarSize(1),VarSize(2));    % Upper Bound

%% -------------------- GWO Parameters --------------------
MaxIt = 50;   % Number of Maximum Iterations
nPop = 300;   % Population Size (Pack Size)

%% -------------------- Initialization --------------------
empty_Gwo.Position = [];
empty_Gwo.Cost = inf;

Gwo = repmat(empty_Gwo,nPop,1);
Alpha = empty_Gwo;
Beta  = empty_Gwo;
Delta = empty_Gwo;

for i = 1:nPop
    Gwo(i).Position = unifrnd(VarMin,VarMax,VarSize);
    [Gwo(i).Cost,Gwo(i).sol]=CostFunction(Gwo(i).Position);

    % Update Alpha, Beta, Delta
    if Gwo(i).Cost < Alpha.Cost
        Alpha = Gwo(i);
        if Gwo(i).Cost < Beta.Cost
            Beta = Gwo(i);
            if Gwo(i).Cost < Delta.Cost
                Delta = Gwo(i);
            end
        end
    end
end

BestCost = zeros(1,MaxIt);
NFE = 0;

%% -------------------- GWO Main Loop --------------------
for it = 1:MaxIt
    a = 2 - it*(2/MaxIt);  % linearly decreasing

    for i = 1:nPop
        % ----------------- Alpha Part -----------------
        r1 = rand(); r2 = rand();
        A = 2*a*r1 - a; C = 2*r2;
        D = abs(C.*Alpha.Position - Gwo(i).Position);
        X1 = Alpha.Position - A.*D;

        % ----------------- Beta Part -----------------
        r1 = rand(); r2 = rand();
        A = 2*a*r1 - a; C = 2*r2;
        D = abs(C.*Beta.Position - Gwo(i).Position);
        X2 = Beta.Position - A.*D;

        % ----------------- Delta Part -----------------
        r1 = rand(); r2 = rand();
        A = 2*a*r1 - a; C = 2*r2;
        D = abs(C.*Delta.Position - Gwo(i).Position);
        X3 = Delta.Position - A.*D;

        % Update position
        Gwo(i).Position = (X1 + X2 + X3)/3;
        Gwo(i).Position = max(Gwo(i).Position, VarMin);
        Gwo(i).Position = min(Gwo(i).Position, VarMax);

        % Evaluate
        [Gwo(i).Cost,Gwo(i).sol]=CostFunction(Gwo(i).Position);

        % Update Alpha, Beta, Delta
        if Gwo(i).Cost < Alpha.Cost
            Alpha = Gwo(i);
            if Gwo(i).Cost < Beta.Cost
                Beta = Gwo(i);
                if Gwo(i).Cost < Delta.Cost
                    Delta = Gwo(i);
                end
            end
        end
    end

    NFE = NFE + nPop;
    BestCost(it) = -1*Alpha.Cost;
    disp(['Iteration ',num2str(it),': NFE = ',num2str(NFE),', Best Cost = ',num2str(BestCost(it))]);
end

%% -------------------- Plot GWO Trend --------------------
figure
plot(1:MaxIt,BestCost,'LineWidth',2);
xlabel('Iteration')
ylabel('Best Cost')
title('Trend Of GWO');
disp(Alpha.sol)

%% -------------------- Train Final Model --------------------
kernel_Type = Alpha.sol.kernel_Type;
kernel_Param = Alpha.sol.kernel_Param;
Regularization_coefficient = Alpha.sol.Regularization_coefficient;

TrainingData_File = 'Predicttraindata';
TestingData_File  = 'Predicttestdata';
Elm_Type = 0; % regression

[~,~,realTrain,predictedTrain,realTest,predictedTest] = ...
    elm_kernel(TrainingData_File, TestingData_File, Elm_Type, ...
               Regularization_coefficient, kernel_Type, kernel_Param);

realTrain      = realTrain(:);
predictedTrain = predictedTrain(:);
realTest       = realTest(:);
predictedTest  = predictedTest(:);

%% -------------------- Prediction Intervals --------------------
level = 0.90; % desired coverage
alpha = 1 - level;
mode  = 'asym';

r = realTrain - predictedTrain;

switch lower(mode)
    case 'asym'
        q_low  = prctile(r, 100*(alpha/2));
        q_high = prctile(r, 100*(1 - alpha/2));
        L_test = predictedTest + q_low;
        U_test = predictedTest + q_high;

    case 'sym'
        q_abs = prctile(abs(r), 100*level);
        L_test = predictedTest - q_abs;
        U_test = predictedTest + q_abs;

    case 'normal'
        mu = mean(r);
        sigma = std(r,1);
        z = -sqrt(2) * erfcinv(2*(1-alpha/2));
        h = z*sigma;
        L_test = predictedTest + mu - h;
        U_test = predictedTest + mu + h;

    otherwise
        error('Unknown mode: %s', mode);
end

%% -------------------- Interval Metrics --------------------
inside_mask = (realTest >= L_test) & (realTest <= U_test);
PICP  = mean(inside_mask);
MPIW  = mean(U_test - L_test);
rangeY = max(realTest) - min(realTest);
NMPIW = MPIW / rangeY;

fprintf('\n--- Prediction Interval Results ---\n');
fprintf('Mode  : %s\n', mode);
fprintf('Level : %.2f\n', level);
fprintf('PICP  : %.4f\n', PICP);
fprintf('MPIW  : %.4f\n', MPIW);
fprintf('NMPIW : %.4f\n\n', NMPIW);

%% -------------------- Save to Excel --------------------
try
    headers = {'y_train','yhat_train','y_test','yhat_test','L_test','U_test','Inside'};
    dataOut = [realTrain, predictedTrain, nan(size(realTrain)), nan(size(predictedTrain)), nan(size(realTrain)), nan(size(realTrain)), nan(size(realTrain))]; % fill train row with NaN for L/U/inside
    testOut = [nan(size(realTest)), nan(size(predictedTest)), realTest, predictedTest, L_test, U_test, double(inside_mask)];
    xlswrite('Result.xlsx', headers, 1, 'A1');
    xlswrite('Result.xlsx', [dataOut; testOut], 1, 'A2');

    summaryHeaders = {'PICP','MPIW','NMPIW','Level','Mode'};
    summaryVals    = {PICP, MPIW, NMPIW, level, mode};
    xlswrite('Result.xlsx', summaryHeaders, 1, 'J1');
    xlswrite('Result.xlsx', summaryVals, 1, 'J2');
catch ME
    warning('Could not write to Excel: %s', ME.message);
end

%% -------------------- Plot Forecast vs Observed --------------------
figure;
hold on; grid on;
nTest = numel(realTest);
xIdx = 1:nTest;

Xband = [xIdx, fliplr(xIdx)];
Yband = [L_test', fliplr(U_test')];
fill(Xband, Yband, [0.9 0.9 1], 'EdgeColor', 'none', 'FaceAlpha', 0.5);

plot(xIdx, realTest, '-k', 'LineWidth', 1.2);
plot(xIdx, predictedTest, '--r', 'LineWidth', 1.2);

legend('Prediction Interval','Observed','Forecast','Location','Best');
xlabel('Sample');
ylabel('Value');
title(sprintf('Prediction Intervals (%s, %.0f%%) | PICP=%.3f | NMPIW=%.4f', mode, 100*level, PICP, NMPIW));
hold off;
