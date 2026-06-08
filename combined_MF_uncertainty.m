
clc
clearvars
close all

%% =====================================================================
%% =====================================================================
%%                           CASE SETUP
%% =====================================================================
%% =====================================================================

%% ---------------------------------------------------------------------
%% Fixed case parameters

% Noise level (MF levels 1, 2)
NoiseMF = [0.15, 1.5]
Noise2  = NoiseMF(2) ; % temporary

% Random number seat
rnumber = 0;

% Base name for saved figures
strnoise = strcat(num2str(NoiseMF(1)),'_',num2str(NoiseMF(2)))
casename=strcat('LS_cv2r_s',strnoise(3:end),'_rng',num2str(rnumber))

% Problem dimension
D = 1;

%% ---------------------------------------------------------------------
%% User-defined default uncertainty parameters

% Estimated half-peak width
r0 = 0.25;

% Power kernel for noise filtering fittings
tau = 3;

%% ---------------------------------------------------------------------
%% Training set

% Training set coordinates (LF)
x_in = [0.0002 .1 .15 .2 .22 .3 .31 .35 .4 .47 .48 .49 .5 .54 .6 .66 .7 .75 .8 .9 .95 .9999]';

% Training set coordinates (HF)  
x_inHF = [.15 .4 .6 .7 .8 .95]';

% Creation of LF / HF combined array:
x_in(:,2) = x_in(:,1);
x_in(:,1) = 0.0;
x_in(1:length(x_inHF),1) = x_inHF;

% Non-noisy function values
 f_in = ((6.0.*x_in-2.0).^2.0).*sin(12.0.*x_in-4.0); %Forrester

% LF non-noisy function values
f_in(:,2) = 1.0.*((6.0.*x_in(:,2)-2.0).^2.0).*sin(12.0.*x_in(:,2)-4.0)+10.0*(x_in(:,2)-0.5) - 5.0; %Forrester L4 (LF)

% Noisy training set data
rng(rnumber)
s_noise      = randn(size(x_in(:,2)))*NoiseMF(2);
s_noise(:,2) = s_noise;
s_noise(:,1) = randn(size(x_in(:,1)))*NoiseMF(1);
s_in = f_in+s_noise;

% Number of training set data
J_MF = [length(x_inHF),length(x_in)]

%% ---------------------------------------------------------------------
%% Visualisation data (init.) -- only for test purposes

xvis = [0:0.001:1];

fvis = ((6.0.*xvis-2.0).^2.0).*sin(12.0.*xvis-4.0); %Forrester
fvisLF = 1.0.*((6.0.*xvis-2.0).^2.0).*sin(12.0.*xvis-4.0)+10.0*(xvis-0.5)-5.0; %Forrester LF

figure(3)
plot(xvis,fvis,'r')
hold on
plot(xvis,fvisLF,'b')
hold off

%% ---------------------------------------------------------------------
%% Initialisation of variables

% Interpolation
J = max(J_MF);

% Tables for visualization
favg   = zeros(length(fvis),2);
U_srbf = zeros(length(fvis),2);
U_f    = zeros(length(fvis),2);
fsigma = zeros(length(fvis),2);
w_2ptcorrel = zeros(length(fvis),2); % (MFUE)

%% =====================================================================
%% =====================================================================
%%                           NOISE FILTERING
%% =====================================================================
%% =====================================================================

%% ---------------------------------------------------------------------
%% Select the training points for which we can use cross-validation

% Estimation if there is enough data for cross-validation
% in each point : count the number of training points that are closer
% than r0. Since this is for CV, the point itself should not be counted

nb_neighbour = zeros(size(x_in));
w_cv = zeros(size(x_in));

% Loop over the fidelity levels (LF to HF)
for l = 2:-1:1
   J = J_MF(l)
   % Loop over the training points
   for i = 1:J
      % discount the point itself
      icount = -1; 

      % count the neighbour points
      for i2=1:J 
         if abs(x_in(i,l)-x_in(i2,l)) < r0 % HPW
            icount = icount+1;
         end 
      end

      % count the boundaries (count as 1 point)
      if abs(x_in(i,l)-0.0) < r0
          icount = icount+1;
      end
      if abs(x_in(i,l)-1.0) < r0
          icount = icount+1;
      end   
      nb_neighbour(i,l)=icount;

      % CV weight for training point i
      if nb_neighbour(i,l) >= 2*D+1
         w_cv(i,l) = 1;
      end
   end
end

% Number of points suitable for CV, for division when the training
% point data is weighted with wl
n_cv(1) = max(sum(w_cv(:,1)),1); % HF
n_cv(2) = max(sum(w_cv(:,2)),1)  % LF

%% ---------------------------------------------------------------------
%% Main loop over the noise-filtering parameter: the number of RBF 
%% centers,J,J

% Default noise (for the mean-value uncertainty)
noise_default = (max(s_in)-min(s_in))/2; % level-by-level

% Multi-fidelity loop (LF to HF) =======================================
for l = 2:-1:1

% Initialisation    
J = J_MF(l);
f_bar = zeros(J,J);
res_sig = zeros(J,J);
h_i = zeros(J,J);
RMSE2 = zeros(J,1);
sd_noise2_m=zeros(J,1);
distK_i=zeros(J,J);

% Main loop: this starts with a minimum number of centers that is 
% proportional to the dimension and the maximum is J-1 since LOOCV will 
* be done and we cannot have more centers than training points
for M = 2*D : J-1

    %% -----------------------------------------------------------------
    %% LOOCV: loop over the training points, which will be left out one 
    %% by one
    for i = 1:J
        
        % Reduced training set: s_in(i,l) is removed
        x2 = x_in(1:J,l); %reduced set of sample
        s2 = s_in(1:J,l);
        x2(i) = []
        s2(i) = []

        % K-means clustering to get M centres
        [idx,xc] = kmeans(x2,M) 

        % RBF Coefficient matrix
        A = zeros(J-1,M);
        for i2 = 1:J-1
            for j = 1:M
                A(i2,j) = (abs(x2(i2)-xc(j)))^tau;
            end
        end

        % Coefficients
        C = (A'*A)\(A'*s2)

        % CV prediction of the function in x_in(i,l)
        for j = 1:M
            h_i(i,M) = h_i(i,M) +C(j)*abs(x_in(i,l)-xc(j))^tau;       
        end
        h_i(:,M)

        % Global CV error, used for CV-likelihood noise level  
        % (w_cv: disregard points that are not suitable for CV)
        RMSE2(M) = RMSE2(M) + w_cv(i,l)*(h_i(i,M)-s_in(i,l))^2;
 
    end % CV loop

    %% -----------------------------------------------------------------
    %% The actual fit with M centers

    % K-means clustering to get M centres
    [idx,xc] = kmeans(x_in(1:J,l),M);

    % RBF Coefficient matrix
    for i = 1:J
        for j = 1:M
            A(i,j)=(abs(x_in(i,l)-xc(j)))^tau;
        end
    end

    % Coefficients
    C = (A'*A)\(A'*s_in(1:J,l));

    % Fitted function values in the datapoints
    for i = 1:J
        for j = 1:M
            f_bar(i,M) = f_bar(i,M) + C(j)*abs(x_in(i,l)-xc(j))^tau;
        end
    end
    
     figure(l)
     hold on
     plot(x_in(1:J,l),f_bar(1:J,M),'color',[0 (M-1)/(length(x_in)) 1-(M-1)/(length(x_in))]);
     hold on 
     plot(x_in(1:J,l),s_in(1:J,l),'rd')
     title(strcat('Level: ',int2str(l)))

    %% -----------------------------------------------------------------
    %% Mean-value uncertainty for M centers

    % Count the number of points for each RBF center (for mean-value 
    % uncertainty)
    ipts_per_center=[];
    for i = 1:J
        ipts_per_center(i) = sum(idx==idx(i));
    end
        
    % Noise estimation on this level: for mean-value uncertainty
    if n_cv > 0
        sd_noise2_m(M) = min(sqrt(sum(w_cv(1:J,l).*(f_bar(1:J,M)-s_in(1:J,l)).^2)/chi2inv(0.025,n_cv(l))),noise_default(l));
    else
        sd_noise2_m(M) = noise_default(l);
    end

    % Local mean-value uncertainty
    res_sig(1:J,M) = sd_noise2_m(M)./sqrt(ipts_per_center)';

    %% -----------------------------------------------------------------
    %% Minimum center-to-center distance (MFUE)

    % Only on the lower level
    if l > 1

        % Compute the minimum distance from each SRBF kernel to the closest 
        % neighbour kernel
        distK_j=10000*ones(1,J);
        for j = 1:M
            for j2 = j+1:M
                r= abs(xc(j)-xc(j2)); 
                distK_j(j)  = min(distK_j(j), r);
                distK_j(j2) = min(distK_j(j2),r);
            end        
        end
        
        % Copy these distances to the datapoints
        for i = 1:J
            distK_i(i,M)=distK_j(idx(i));
        end
    end

end % loop over the different M

%% ---------------------------------------------------------------------
%% Computation of the likelihood for each M

% Noise level for the likelihood estimation:
if n_cv(l) > 0
    % Compute average LOOCV error per point
    RMSE = sqrt(RMSE2/n_cv(l)) % Estimation L2 
    % Compute minimum value of LOOCV error and estimate noise level
    sigma_n_cv = min(RMSE(2*D:J-1));
else
    RMSE = zeros(size(RMSE2));
    sigma_n_cv = 0;
end

% Combined point-value likelihood
likelihood2 = ones(J,1);
for M = 2*D:J-1

   % Prior: fewer centers are supposed to be more likely, to reduce the
   % risk of overfitting
   likelihood2(M) = M^-2.0; 

   % Posterior: how likely are the ((h_i(i,M)-s_in(i,l)) as the realisations
   % of a normal variable with standard deviation sigma_n_cv?
   for i = 1:J
       if w_cv(i,l) > 0
          likelihood2(M) = likelihood2(M) * 1/(sigma_n_cv*sqrt(2*pi))*exp(-1/2*((h_i(i,M)-s_in(i,l))/sigma_n_cv)^2); 
       end
   end
end

% Padding and normalisation of the likelihood
likelihood2(1:2*D-1) = 0;
likelihood2(J) = 0;
likelihood2 = likelihood2/sum(likelihood2);

%% ---------------------------------------------------------------------
%% Estimation of noise-filtered data and uncertainties

% Noise-filtered data (weighted with likelihood)
mean_f_bar = zeros(J,1);
for M = 2*D:J-1
   mean_f_bar = mean_f_bar+ likelihood2(M)*f_bar(1:J,M);
end

% Noise-filtering uncertainty (weighted with likelihood)
variance_i = zeros(J,1);
for M = 2*D:J-1
   variance_i = variance_i+ likelihood2(M)*(f_bar(1:J,M)-mean_f_bar).^2;
end
mean_sigma_i = sqrt(variance_i);

% Mean-value uncertainty (weighted with likelihood)
mean_sigma_m = zeros(J,1);
for M = 2*D:J-1
   mean_sigma_m = mean_sigma_m+ likelihood2(M)*res_sig(1:J,M);
end

% Local corrections for points where LOOCV is not possible
for i = 1:J
    mean_f_bar(i) = w_cv(i,l)*mean_f_bar(i)+(1-w_cv(i,l))*s_in(i,l);
    mean_sigma_i(i) = w_cv(i,l)*mean_sigma_i(i);
end

% The standard deviation of the total noise-canceling uncertainty 
mean_sigma = sqrt(mean_sigma_i.^2+mean_sigma_m.^2);

%% =====================================================================
%% =====================================================================
%%                        LF TO HF PROLONGATION
%% =====================================================================
%% =====================================================================

% Only for the lowest level
if l == 2

    % LF nodes that have HF equivalents (init.)
    is_also_HF = zeros(J,1);
    
    % Search the equivalent LF node for each HF node
    for i = 1:J_MF(1)
    
        % Search the closest LF node
        distmin = 1e99;
        for j = 1:J
           dist = abs(x_in(j,2)-x_in(i,1));
           if dist < distmin
               j2 = j;
               distmin = dist;
           end 
        end
        
        % Indicate that j2 is also a HF node
        is_also_HF(j2) = 1;
        
        % Subtract the LF surrogate from the HF data so that the HF
        % model becomes an error surrogate model
        s_in(i,1) = s_in(i,1)-mean_f_bar(j2);
    end

    % Weighting of node-based kernel-to-kernel distances (MFUE)
    % weighted with likelihood)
    mean_distK = zeros(J,1);
    for M = 2*D:J-1
        mean_distK = mean_distK+ likelihood2(M)*distK_i(1:J,M);
    end
    mean_distK

end

%% =====================================================================
%% =====================================================================
%%                      INTERPOLATION UNCERTAINTY
%% =====================================================================
%% =====================================================================

%% ---------------------------------------------------------------------
%% Initialisation of variables
U_0 = (max(mean_f_bar)-min(mean_f_bar));
fmax = -100000.0*ones(size(fvis));
fmin = 100000.0*ones(size(fvis));
adj_U_def = zeros(size(fvis));
w = zeros(size(fvis));
d_bar= zeros(size(fvis));
k = 0;

% Six different tau values for SRBF (this number is usually higher, it 
% is chosen low here to speed up testing).
for tau = 1:2/5:3

    % SRBF Coefficient matrix
    for i = 1:J
        for i2 = 1:J
            A(i,i2) = (abs(x_in(i,l)-x_in(i2,l)))^tau;
        end
    end

    % Coefficients to compute g(x) 
    C = A\mean_f_bar;

    % SRBF 
    g = 0.0*fvis;

    % SRBF predictions for whole domain
    for i = 1:length(xvis)
        r = 10000;
        % Counter for defining the available training point in the neighborhood of r0
        data = 0;
        for i2 = 1:J
            g(i) = g(i)+C(i2)*abs(xvis(i)-x_in(i2,l))^tau;
            % The distance to the closest training point
            r = min(r,abs(xvis(i)-x_in(i2,l)));
            % The distance between the prediction location and training point
            dist = abs(xvis(i)-x_in(i2,l));
            % Counting the points in the neighborhood of r0
            data = data+heaviside_count(dist/r0);
        end        

        % Adjustment of default uncertainty 
        adj_U_def(i) = U_def(r/r0,U_0);
        % The validity of available training point to define a peak of a
        % function 
        d_bar(i) = data/(2*D+1);
        % Weighting for modified uncertainty (U_f)
        w(i) = heaviside_adj(d_bar(i));   
    end    

    % SRBF Uncertainty (U_srbf)
    for i = 1:length(xvis)
        favg(i,l) = favg(i,l)+g(i);
        fmax(i) = max(fmax(i),g(i));
        fmin(i) = min(fmin(i),g(i));
    end

%% ---------------------------------------------------------------------
%% SRBF to propogate training point uncertainty to whole domain

    % Coefficients for mean value uncertainty
    Csig = A\mean_sigma;

    % Initialization
    g_sigma = 0.0*fvis;
    
    % SRBF 
    for i = 1:length(xvis)
        for i2 = 1:J
            g_sigma(i) = g_sigma(i)+Csig(i2)*abs(xvis(i)-x_in(i2,l))^tau;
        end
    end    

    % Interpolation uncertainty mean_sigma_i(i)
    for i = 1:length(xvis)
        fsigma(i,l) = fsigma(i,l)+g_sigma(i);
    end

    k = k+1;
end

% % Initialization of modified uncertainty
%U_f(:) = length(xvis);

% Average of the SRBF metamodels
favg(:,l) = favg(:,l)/k;

% SRBF Uncertainty estimation
U_srbf(:,l) = fmax-fmin;

% The modification of uncertainty estimation
for i = 1:length(xvis)
    U_f(i,l) = (U_srbf(i,l)*(1-w(i))+w(i)*adj_U_def(i));
end

% Average of the SRBF metamodels for training point uncertainty
fsigma(:,l) = fsigma(:,l)/k;

%% ---------------------------------------------------------------------
%% Weighting of LF datapoint uncertainty, based on two-point correlation
%% with respect to the HF points (MFUE)

% Default: no reduced weight (used for HF) 
w_2ptcorrel(:,l) = 1;

if l > 1
    % For all the visualisation points, compute the highest two-point
    % correlation with the surrounding LF points which are also 
    % HF points
    for i = 1:length(xvis)
        tpc=0;
        for i2 = 1:J
            if is_also_HF(i2)
                tpc = max(tpc,Two_Point_Correl(abs(xvis(i)-x_in(i2,l))/ ...
                    mean_distK(i2))); 
            end
        end
        w_2ptcorrel(i,l) = 1-tpc;
    end
end

%% =====================================================================
%% =====================================================================
%%                           VISUALISATION
%% =====================================================================
%% =====================================================================
% Explicit error computations and visualisation - only for testing
% purposes

% Errors with respect to the true solution: noise-filtered data
err_L1 = sum(abs(mean_f_bar - f_in(1:J,l)))/J;

% Actual amount of noise
err_noise = sum(abs(s_noise(:,l)))/J;

% Error in each M-fit
for M = 2*D:J-1
   err_f_bar(M) = sum(abs(f_bar(1:J,M)-f_in(1:J,l)))/J;
end
% ------------------
% Output figures

h = figure(l+2);
inb = find(nb_neighbour(1:J,l)<2*D+1);
hold off
plot(x_in(1:J,l),s_in(1:J,l),'rd','MarkerFaceColor','r','MarkerSize',5)
axis auto
xlabel('x')
ylabel('y')
title(strcat('Level: ',num2str(l),' L1 err: ',num2str(err_L1),' L1 noise:',num2str(err_noise)));
hold on
plot(x_in(1:J,l),mean_f_bar(1:J),'kx')
Noise2 = NoiseMF(l);
nn=Noise2*ones(size(mean_sigma_i)); 
if l==1 
   plot(xvis,fvis-fvisLF+2*Noise2,'y')
   plot(xvis,fvis-fvisLF-2*Noise2,'y')
   plot(xvis,fvis-fvisLF,'r')
else
   plot(xvis,fvisLF+2*Noise2,'y')
   plot(xvis,fvisLF-2*Noise2,'y')
   plot(xvis,fvisLF,'r')
   yyaxis right
   plot(x_in(1:J,l),mean_distK(1:J),'c')
   yyaxis left
end
errorbar(x_in(1:J,l),mean_f_bar(1:J),2*sqrt(mean_sigma_i(1:J).^2+mean_sigma_m(1:J).^2),'m',"LineStyle","none")
errorbar(x_in(1:J,l),mean_f_bar(1:J),2*mean_sigma_i(1:J),'b',"LineStyle","none")
plot(x_in(inb),s_in(inb),'kd','MarkerFaceColor','k','MarkerSize',5)
plot(xvis,fvis,'b:')
legend({'Data','$\hat{f}(x)_{avg}$',...
'Noise band','Noise band','$f(x)$','$U_{\hat{f}(i)}$'},'Interpreter','latex','Location','northwest');
figname = strcat(casename,'_xy');
print(h,figname,'-depsc');

h = figure(l+4);
hold off
vecm = 2*D:J-1;
plot(vecm,RMSE(2*D:J-1),'kd-')
hold on
plot(vecm,err_f_bar(2*D:J-1),'c-')
plot(vecm,sd_noise2_m(2*D:J-1),'color',[1 0.9 0])
title(strcat('Level: ',int2str(l),' sigma estim ',num2str(sigma_n_cv) ));
xlabel('m')
ylabel('LOOCV, error, noise')
yyaxis right
plot(vecm,likelihood2(2*D:J-1),'mx-')
ylabel('likelihood')
legend({'CV','True error','Noise','likelihood'},'Interpreter','latex','Location','northeast');
figname = strcat(casename,'_LOOCV');
print(h,figname,'-depsc');

figure(l+6)
hold off
if l == 1
    plot(xvis,fvis-fvisLF,'r')
else
    plot(xvis,fvisLF,'r')
end 
hold on
plot(xvis,favg(:,l),'g')
hold on
plot(xvis,favg(:,l)+U_srbf(:,l),'b')
plot(xvis,favg(:,l)-U_srbf(:,l),'b')
hold on
plot(xvis,favg(:,l)-U_f(:,l),'k')
plot(xvis,favg(:,l)+U_f(:,l),'k')
hold on
plot(xvis,favg(:,l)+U_f(:,l)+2*fsigma(:,l),'m')
if l > 1
    plot(xvis,favg(:,l)+U_f(:,l)+2*fsigma(:,l).*w_2ptcorrel(:,l),'y')
    plot(xvis,favg(:,l)-U_f(:,l)-2*fsigma(:,l).*w_2ptcorrel(:,l),'y')
    hold on
end
plot(xvis,favg(:,l)-U_f(:,l)-2*fsigma(:,l),'m')
hold on
plot(x_in(1:J,l),s_in(1:J,l),'rd')
hold on
plot(x_in(1:J,l),mean_f_bar(1:J),'bd')
axis auto
xlabel('x')
ylabel('y')
if l > 1
    legend({'$f(x)$','$\tilde{f}(x)$','$U_{\tilde{f}}^{srbf}$','', ...
    '$U_{\tilde{f}}$','','$U$','$U \cdot w_{MF}$'},'Interpreter','latex', ...
    'NumColumns',2,'Location','northwest');
else
    legend({'$f(x)$','$\tilde{f}(x)$','$U_{\tilde{f}}^{srbf}$','', ...
    '$U_{\tilde{f}}$','','$U$'},'Interpreter','latex', ...
    'NumColumns',2,'Location','northwest');
end

end % MF loop ==========================================================

%% =====================================================================
%% =====================================================================
%%                         MF VISUALISATION
%% =====================================================================
%% =====================================================================

% Weighting of LF datapoint uncertainty (MFUE)
fsigma(:,2) = fsigma(:,2).*w_2ptcorrel(:,2);

% MF surrogate model
favg(:,1) = favg(:,1)+favg(:,2);

% MF uncertainties
U_srbf(:,1) = sqrt(U_srbf(:,1).^2+U_srbf(:,2).^2);
U_f(:,1) = sqrt(U_f(:,1).^2+U_f(:,2).^2);
fsigma(:,1) = sqrt(fsigma(:,1).^2+fsigma(:,2).^2);

figure(9)
hold off
plot(xvis,fvis,'r')
hold on
plot(xvis,favg(:,1),'g')
hold on
plot(xvis,favg(:,1)+U_srbf(:,1),'b')
plot(xvis,favg(:,1)-U_f(:,1),'k')
plot(xvis,favg(:,1)+U_f(:,1)+2*fsigma(:,1),'m')
hold on
plot(xvis,favg(:,1)-U_srbf(:,1),'b')
plot(xvis,favg(:,1)+U_f(:,1),'k')
plot(xvis,favg(:,1)-U_f(:,1)-2*fsigma(:,1),'m')
hold on
plot(x_in(1:J,1),f_in(1:J,1)+s_noise(1:J,1),'rd')
hold on
%plot(x_in(1:J,l),mean_f_bar(1:J),'bd')
axis auto
xlabel('x')
ylabel('y')
legend({'$f(x)$','$\hat{f}(x)$','$U_{\hat{f}}^{srbf}$', ...
    '$U_{\hat{f}}^{interp}$','$U_{\hat{f}}$'}, 'Interpreter','latex', ...
    'NumColumns',2,'Location','northwest');


% ========================= Adjustment functions ==========================
function f = heaviside_adj(d_bar)
f = 1-(1/(1+exp(-25*(d_bar-0.8))));
end

function f=heaviside_count(r)
f = (1-1/(1+exp(-12.5*(r-1.1))));
end

function f = U_def(r,U_0)
if r>1
    f = U_0;
else
    f = (1-(r-1)^2)*U_0;
end
end

function f = Two_Point_Correl(r) % MFUE
if r > 1
    f = 0;
else
    f = (r-1)^2;
end
end
