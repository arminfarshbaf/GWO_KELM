
function [fit,sol] = fitness(X)

% % Load data
TrainingData_File = 'Predicttraindata';   % Train data's name
TestingData_File = 'Predicttestdata';     % Test data's name

% % Decode Parameters
[kernel_Type,kernel_Param,Regularization_coefficient] =Decode(X);

Elm_Type = 0;     % 1 for classification and 0 for prediction

% % Predicat
[~,~,realTrain,predictedTrain,realTest,predictedTest] =...
     elm_kernel(TrainingData_File, TestingData_File, Elm_Type,...
     Regularization_coefficient,kernel_Type,kernel_Param);
 
 [R_test,~,~] = regression(realTrain,predictedTrain);
 [R_train,~,~] = regression(realTest,predictedTest);
 
 RMSEtrain=sqrt(mean((predictedTrain-realTrain).^2,2));
 NSEtrain=1-RMSEtrain.^2./var(realTrain,1,2);
 RMSEtest=sqrt(mean((predictedTest-realTest).^2,2));
 NSEtest=1-RMSEtest.^2./var(realTest,1,2);
% % Return results
if NSEtest>NSEtrain
    fit = 0.9*(NSEtest)+0.1*(NSEtrain)-0.3;
else
fit = 0.6*(NSEtest)+0.4*(NSEtrain);
% fit = (RMSEtest)+(RMSEtrain);
end

fit = -1*fit;
sol.kernel_Type = kernel_Type;
sol.kernel_Param = kernel_Param;
sol.Regularization_coefficient = Regularization_coefficient;

end
