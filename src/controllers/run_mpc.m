function run_mpc(Tsim, enable_realtime, enable_video, enable_plot_save, initial_theta_deg)
    % Task 1: MPC Based Control Runner
    % Inputs: Tsim, realtime, video_save, plot_save, initial_theta
    
    if nargin < 5; initial_theta_deg = -20; end % Default -20 degrees
    if nargin < 4; enable_plot_save = false; end
    if nargin < 3; enable_video = false; end
    if nargin < 2; enable_realtime = true; end

    %% 1. Parameters & Model
    params.M = 1.0; params.m = 0.2; params.l = 0.5; params.g = 9.81;
    M = params.M; m = params.m; l = params.l; g = params.g;
    
    A = [0 1 0 0; 0 0 (m*g)/M 0; 0 0 0 1; 0 0 g*(M+m)/(M*l) 0];
    B = [0; 1/M; 0; 1/(M*l)];
    Ts = 0.01;
    sys_d = c2d(ss(A,B,[],[]), Ts);
    Ad = sys_d.A; Bd = sys_d.B;
    [nx, nu] = size(Bd);

    %% 2. MPC Setup
    Np = 100;
    Q = diag([10, 1, 50, 1]); R = eye(nu) * 1.0;
    
    % Dense matrices generation (Simplified for brevity)
    Q_bar = kron(eye(Np), Q); R_bar = kron(eye(Np), R);
    A_bar = cell(Np, 1); B_bar_cell = cell(Np, Np);
    pow_A = eye(nx);
    for i = 1:Np, pow_A = Ad * pow_A; A_bar{i} = pow_A; end
    A_bar = cell2mat(A_bar);
    for r=1:Np, for c=1:r, B_bar_cell{r,c}=Ad^(r-c)*Bd; end; for c=r+1:Np, B_bar_cell{r,c}=zeros(nx,nu); end; end
    B_bar = cell2mat(B_bar_cell);
    
    H = B_bar' * Q_bar * B_bar + R_bar; H = (H + H')/2;
    eigH = eig(H); L_lip = max(eigH); mu_sc = min(eigH);
    beta_fgm = (sqrt(L_lip) - sqrt(mu_sc)) / (sqrt(L_lip) + sqrt(mu_sc));
    Fmax = 12; Umin = -Fmax * ones(Np*nu, 1); Umax = Fmax * ones(Np*nu, 1);

    %% 3. Simulation Init
    Nsteps = round(Tsim / Ts);
    t = (0:Nsteps-1)*Ts;
    
    % Initial Condition Override
    if isempty(initial_theta_deg), initial_theta_deg = -20; end
    x_real = [0; 0; deg2rad(initial_theta_deg); 0];
    fprintf('MPC Initial Theta: %.1f degrees\n', initial_theta_deg);
    
    x_history = zeros(nx, Nsteps); u_history = zeros(nu, Nsteps);
    U_warm = zeros(Np*nu, 1);

    %% 4. Animation & Video
    f = figure('Name', 'MPC Visualization', 'Color', 'w'); hold on;
    h_patch = patch(0,0,'b','FaceColor',[0.2 0.5 0.9]);
    h_pole  = line([0 0],[0 0],'LineWidth',4,'Color',[0.8 0.2 0.2]);
    h_pivot = plot(0,0,'ko','MarkerSize',8,'MarkerFaceColor','k');
    plot([-10 10],[0 0],'k--');
    grid on; xlim([-2 2]); ylim([-0.1 0.8]);
    xlabel('Position [m]'); title('Task 1: MPC Control');
    cart_w = 0.4; cart_h = 0.2;
    
    if enable_video
        resultsDir = 'results';
        if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
        videoPath = fullfile(resultsDir, 'MPC_Simulation.mp4');
        fprintf('Video recording started: %s\n', videoPath);
        v = VideoWriter(videoPath, 'MPEG-4'); v.FrameRate = 1/Ts; open(v);
    end

    %% 5. Loop
    for k = 1:Nsteps
        if ~isvalid(f), break; end
        timer_start = tic;
        
        % MPC Step
        f_grad = B_bar' * Q_bar * A_bar * x_real;
        [U_opt, ~] = fgm_qp_box_warm_local(H, f_grad, Umin, Umax, L_lip, beta_fgm, 150, U_warm);
        u_mpc = U_opt(1:nu);
        U_warm = [U_opt(nu+1:end); U_opt(end-nu+1:end)];
        
        % Plant Update (RK4)
        y = x_real; h = Ts;
        k1 = dynamics_local(y, u_mpc, params); k2 = dynamics_local(y + 0.5*h*k1, u_mpc, params);
        k3 = dynamics_local(y + 0.5*h*k2, u_mpc, params); k4 = dynamics_local(y + h*k3, u_mpc, params);
        x_real = y + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4);
        
        x_history(:, k) = x_real; u_history(:, k) = u_mpc;
        
        % Visuals
        pos = x_real(1); th = x_real(3);
        xp = [pos-cart_w/2, pos+cart_w/2, pos+cart_w/2, pos-cart_w/2];
        yp = [0, 0, cart_h, cart_h];
        set(h_patch, 'XData', xp, 'YData', yp);
        tip_x = pos - 0.5 * sin(th); tip_y = cart_h + 0.5 * cos(th);
        set(h_pole, 'XData', [pos, tip_x], 'YData', [cart_h, tip_y]);
        set(h_pivot,'XData', pos,'YData', cart_h);
        title(sprintf('MPC | Time: %.2fs | Angle: %.2f deg', t(k), rad2deg(th)));
        
        if enable_video
            frame = getframe(f); writeVideo(v, frame);
        end
        
        comp_time = toc(timer_start);
        if enable_realtime && comp_time < Ts
            pause(Ts - comp_time);
        else
            drawnow limitrate;
        end
    end
    
    if enable_video, close(v); fprintf('MPC video saved.\n'); end
    if isvalid(f), close(f); end % Close simulation window
    
    % Plot & Save
    plot_and_save_results(x_history, u_history, Ts, 'MPC_Results', enable_plot_save, Fmax);
end

% --- HELPER FUNCTIONS ---
function [U, k] = fgm_qp_box_warm_local(H, f, Umin, Umax, L, beta, max_iter, U_init)
    U = U_init; Y = U_init; invL = 1/L;
    for k = 1:max_iter
        grad = H*Y + f;
        U_new = max(Umin, min(Umax, Y - invL * grad));
        Y = U_new + beta * (U_new - U);
        U = U_new;
    end
end
function dxdt = dynamics_local(state, u, p)
    x_dot = state(2); th = state(3); th_dot = state(4);
    M = p.M; m = p.m; l = p.l; g = p.g;
    sin_th = sin(th); cos_th = cos(th);
    denom = M + m - m * (cos_th^2);
    dx_ddot = (-l*m*(th_dot^2)*sin_th + u + m*g*cos_th*sin_th) / denom;
    th_ddot = (-l*m*(th_dot^2)*cos_th*sin_th + u*cos_th + (M+m)*g*sin_th) / (l * denom);
    dxdt = [x_dot; dx_ddot; th_dot; th_ddot];
end
function plot_and_save_results(x, u, Ts, name, save_plot, Fmax)
    t = (0:length(u)-1) * Ts;
    f = figure('Name', name, 'Color', 'w');
    subplot(3,1,1); plot(t, rad2deg(x(3,:)), 'LineWidth', 2, 'Color', [0.85 0.32 0.1]);
    ylabel('Angle [deg]'); grid on; title('Pole Angle'); yline(20,'r--'); yline(-20,'r--');
    subplot(3,1,2); plot(t, x(1,:), 'LineWidth', 2, 'Color', [0 0.4470 0.7410]);
    ylabel('Pos [m]'); grid on; title('Cart Position');
    subplot(3,1,3); stairs(t, u(1,:), 'LineWidth', 1.5, 'Color', 'k');
    ylabel('Force [N]'); xlabel('Time [s]'); grid on; title('Control Input');
    yline(Fmax,'r--'); yline(-Fmax,'r--');
    
    if save_plot
        resultsDir = 'results';
        if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
        saveas(f, fullfile(resultsDir, [name '.png']));
        saveas(f, fullfile(resultsDir, [name '.fig']));
        fprintf('Results plot saved to "%s".\n', resultsDir);
    end
end