function [kernel_Type,kernel_Param,Regularization_coefficient] = Decode(X)

x1 = X(1,:);
[~,~] = sort(x1);

switch 2
    case 1
     kernel_Type = 'lin_kernel';
     kernel_Param = [];
     Regularization_coefficient = 200*X(5,1)+1;
%      min(floor(201*X(5,1)),200);
    case 2
     kernel_Type = 'RBF_kernel';
     kernel_Param = 10*X(2,1);    
     Regularization_coefficient = 200*X(5,1)+1;
%      min(floor(201*X(5,1)),200);
    case 3
     kernel_Type = 'poly_kernel';
     kernel_Param = 10*X(3,1:2); 
     Regularization_coefficient = 200*X(5,1)+1;
%      min(floor(201*X(5,1)),200);
    case 4
     kernel_Type = 'wav_kernel';
     kernel_Param = 10*X(4,1:3);
     Regularization_coefficient = 200*X(5,1)+1;
% min(floor(501*X(5,1)),500); %
end

% kernel_Type = 'RBF_kernel';   % Type of Kernels:
%                        'RBF_kernel' for RBF Kernel
%                        'lin_kernel' for Linear Kernel
%                        'poly_kernel' for Polynomial Kernel
%                        'wav_kernel' for Wavelet Kernel
% kernel_Param = 1.5;         A number or vector of Kernel Parameters. eg. 1, [0.1,10]... 
end