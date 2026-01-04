function Intervals(Ytrain, YhatTrain, Ytest, YhatTest, fname)
% Intervals.m
% Build conformal prediction intervals for GWO-KELM forecasts
% and compute PICP, NMPIW, MPIW
%
% Inputs:
%   Ytrain, YhatTrain : training observed & predicted
%   Ytest,  YhatTest  : testing observed & predicted
%   fname             : output Excel filename (string)
%
% Example:
%   Intervals(trainY, trainPred, testY, testPred, 'Results.xlsx')

    % === Settings ===
    level = 0.90;    % target coverage
    mode  = 'asym';  % 'sym' | 'asym' | 'normal'

    % === Build intervals ===
    [L, U] = conformalIntervalsFromResiduals(Ytrain, YhatTrain, Ytest, YhatTest, level, mode);

    % === Metrics ===
    [PICP, NMPIW, MPIW] = intervalMetrics(Ytest, L, U);

    % === Print to console ===
    fprintf('--- Prediction Interval Results ---\n');
    fprintf('Coverage level (target) : %.2f\n', level);
    fprintf('Mode                    : %s\n', mode);
    fprintf('PICP                    : %.3f\n', PICP);
    fprintf('NMPIW                   : %.3f\n', NMPIW);
    fprintf('MPIW                    : %.3f\n', MPIW);

    % === Save to Excel ===
    headers = {'Observed','Forecast','Lower_PI','Upper_PI','Inside'};
    inside = (Ytest >= L) & (Ytest <= U);
    dataOut = [Ytest(:), YhatTest(:), L(:), U(:), inside(:)];

    xlswrite(fname, headers, 1, 'A1');
    xlswrite(fname, dataOut, 1, 'A2');

    % summary block
    summaryHeaders = {'Level','Mode','PICP','NMPIW','MPIW'};
    summaryVals    = {level, mode, PICP, NMPIW, MPIW};
    xlswrite(fname, summaryHeaders, 1, 'H1');
    xlswrite(fname, summaryVals,    1, 'H2');

    % === Plot ===
    figure;
    hold on;
    % interval band
    fill([1:length(Ytest), fliplr(1:length(Ytest))], ...
         [L', fliplr(U')], [0.9 0.9 1], 'EdgeColor','none','FaceAlpha',0.5);
    plot(Ytest,'k','LineWidth',1.2);      % observed
    plot(YhatTest,'r--','LineWidth',1.2); % forecast
    legend('Prediction Interval','Observed','Forecast','Location','Best');
    xlabel('Sample');
    ylabel('Value');
    title(sprintf('Prediction Intervals (%.0f%%, %s)', level*100, mode));
    grid on;
end


%% --- Helper: Conformal intervals ---
function [L, U] = conformalIntervalsFromResiduals(Ytrain, YhatTrain, Ytest, YhatTest, level, mode)
    res = Ytrain - YhatTrain; % residuals

    switch lower(mode)
        case 'sym'
            q = quantile(abs(res), level);
            L = YhatTest - q;
            U = YhatTest + q;

        case 'asym'
            qLow  = quantile(res, (1 - level)/2);
            qHigh = quantile(res, 1 - (1 - level)/2);
            L = YhatTest + qLow;
            U = YhatTest + qHigh;

        case 'normal'
            mu = mean(res);
            sigma = std(res);
            k = norminv(1 - (1 - level)/2, 0, 1);
            L = YhatTest + mu - k*sigma;
            U = YhatTest + mu + k*sigma;

        otherwise
            error('Unknown mode. Use sym | asym | normal');
    end
end


%% --- Helper: Metrics ---
function [PICP, NMPIW, MPIW] = intervalMetrics(Y, L, U)
    N = length(Y);
    inside = (Y >= L) & (Y <= U);
    PICP = mean(inside);

    MPIW = mean(U - L);
    rangeY = max(Y) - min(Y);
    NMPIW = MPIW / rangeY;
end
