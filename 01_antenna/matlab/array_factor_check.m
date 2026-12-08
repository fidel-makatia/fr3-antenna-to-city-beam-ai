% Cross-check: 8x8 array gain = embedded element pattern x array factor (MATLAB, no toolbox needed)
% Compare with HFSS full-array results at 0 / 30 / 60 deg scan, and with 06_figures/fig1_antenna.png.
%
% Input: the same CSV the Python pipeline uses (Sionna frame: boresight +x, z up).
% Run from the project root:  run('01_antenna/matlab/array_factor_check.m')

csvFile = fullfile('01_antenna','hfss','element_pattern_7p5GHz_radome.csv');
eff = 0.74;              % keep equal to config.yaml antenna.efficiency
f0  = 7.5e9; c0 = 299792458; lam = c0/f0;

T = readtable(csvFile, 'VariableNamingRule','preserve');
names = T.Properties.VariableNames;
col = @(pat) T{:, find(~cellfun(@isempty, regexpi(names, pat)), 1)};
th = col('^Theta'); ph = col('^Phi');
Et = col('^re\(rETheta') + 1i*col('^im\(rETheta');
Ep = col('^re\(rEPhi')   + 1i*col('^im\(rEPhi');

thv = unique(th); phv = unique(ph);
[TT, PP] = ndgrid(thv, phv);
U = zeros(size(TT));
for k = 1:numel(th)
    U(thv==th(k), phv==ph(k)) = abs(Et(k))^2 + abs(Ep(k))^2;
end
dth = deg2rad(thv(2)-thv(1)); dph = deg2rad(phv(2)-phv(1));
P = sum(sum(U .* sind(TT))) * dth * dph;
G = 4*pi*eff * U / P;                                 % element gain (linear)

% horizontal cut (theta = 90)
it = find(abs(thv-90) < 1e-6);
az = phv; Gel = G(it, :);
fprintf('Element peak gain %.2f dBi, boresight %.2f dBi\n', 10*log10(max(G(:))), 10*log10(Gel(az==0)));

n = 0:7; d = lam/2; k0 = 2*pi/lam;
figure('Color','w'); hold on;
for scan = [0 30 60]
    AF = zeros(size(az));
    for a = 1:numel(az)
        AF(a) = abs(sum(exp(1j*k0*d*n*(sind(az(a)) - sind(scan)))))^2 / 8;
    end
    Gtot = 10*log10(AF .* Gel * 8);                  % x8 for the 8 rows at broadside elevation
    plot(az, Gtot, 'LineWidth', 1.8, 'DisplayName', sprintf('Scan %d deg', scan));
    [pk, ipk] = max(Gtot);
    fprintf('Scan %2d deg: peak %.2f dBi at %.1f deg\n', scan, pk, az(ipk));
end
xlim([-90 90]); ylim([-10 30]); grid on; xlabel('Azimuth (deg)'); ylabel('Gain (dBi)');
title('8x8 array: embedded element x array factor (simulation)'); legend('Location','south');
