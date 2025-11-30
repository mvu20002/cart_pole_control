function run_rl(Tsim, modelPath, enable_realtime, enable_video, enable_plot_save, initial_theta_deg)
    % Task 2: RL Based Control Runner
    % Inputs:
    %   Tsim:              Simulation duration (s)
    %   modelPath:         Path to the .mat file
    %   enable_realtime:   true/false (Real-time visualization)
    %   enable_video:      true/false (Video recording .mp4)
    %   enable_plot_save:  true/false (Result plot save .png/.fig)
    %   initial_theta_deg: (Optional) Initial angle [degrees]
    
    % --- ARGUMENT HANDLING (Defaults) ---
    if nargin < 6; initial_theta_deg = []; end
    if nargin < 5; enable_plot_save = false; end
    if nargin < 4; enable_video = false; end
    if nargin < 3; enable_realtime = true; end

    % --- GENERIC AGENT LOADER ---
    fprintf('Loading RL Agent from: %s ...\n', modelPath);
    if ~isfile(modelPath)
        error('ERROR: Model file not found: %s', modelPath);
    end
    
    loadedData = load(modelPath);
    if isfield(loadedData, 'agent')
        agent = loadedData.agent;
    elseif isfield(loadedData, 'saved_agent')
        agent = loadedData.saved_agent;
    else
        varNames = fieldnames(loadedData);
        if ~isempty(varNames)
            targetVar = varNames{1};
            fprintf('WARNING: Loading variable "%s" as agent.\n', targetVar);
            agent = loadedData.(targetVar);
        else
            error('ERROR: Model file is empty!');
        end
    end
    
    % Environment setup
    env = CartPoleEnv(); 
    
    % Visualization
    plot(env);
    
    % --- INITIAL CONDITION ---
    obs = reset(env);
    if ~isempty(initial_theta_deg)
        fprintf('Initial Theta Override: %.1f degrees\n', initial_theta_deg);
        env.State(3) = deg2rad(initial_theta_deg);
        obs(3) = deg2rad(initial_theta_deg);
    end
    
    % --- VIDEO SETUP ---
    if enable_video
        resultsDir = 'results';
        if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
        videoPath = fullfile(resultsDir, 'RL_Simulation.mp4');
        
        fprintf('Video recording started: %s\n', videoPath);
        v = VideoWriter(videoPath, 'MPEG-4');
        v.FrameRate = 1 / env.Ts; 
        open(v);
    end
    
    % Simulation
    MaxSteps = round(Tsim / env.Ts);
    rec_obs = []; rec_action = [];
    FilterAlpha = 1.0; last_action = 0;
    
    fprintf('RL Simulation Started...\n');
    
    for k = 1:MaxSteps
        cycleStart = tic;
        currentTime = (k-1) * env.Ts;
        
        % Action
        raw_action = getAction(agent, obs);
        if iscell(raw_action), raw_action = raw_action{1}; end
        action = FilterAlpha * raw_action + (1 - FilterAlpha) * last_action;
        last_action = action;
        
        % Step
        [obs, ~, isDone, ~] = step(env, action);
        rec_obs = [rec_obs, obs];
        rec_action = [rec_action, action];
        
        % Title Update
        figHandle = findobj('Name', 'RL Visualization');
        if ~isempty(figHandle)
            ax = gca(figHandle);
            title(ax, sprintf('RL | Time: %.2fs | Angle: %.2f deg', currentTime, rad2deg(obs(3))));
            
            % Video Frame
            if enable_video
                frame = getframe(figHandle);
                writeVideo(v, frame);
            end
        end
        
        % Timing
        compTime = toc(cycleStart);
        if enable_realtime
            waitTime = env.Ts - compTime;
            if waitTime > 0, pause(waitTime); else, drawnow limitrate; end
        else
            drawnow limitrate;
        end
        
        if isDone, break; end
        if ~isvalid(env), break; end
    end
    
    if enable_video
        close(v);
        fprintf('Video saved.\n');
    end
    
    % Close animation
    simFig = findobj('Name', 'RL Visualization');
    if ~isempty(simFig), close(simFig); end
    
    % --- RESULT PLOTS & SAVING ---
    if ~isempty(rec_obs)
        plot_and_save_results(rec_obs, rec_action, env.Ts, 'RL_Results', enable_plot_save, 12);
    end
    fprintf('RL Simulation Completed.\n');
end

function plot_and_save_results(obs, action, Ts, name, save_plot, Fmax)
    t = (0:length(action)-1) * Ts;
    f = figure('Name', name, 'Color', 'w');
    
    subplot(3,1,1); plot(t, rad2deg(obs(3,:)), 'LineWidth', 2, 'Color', [0.85 0.32 0.1]);
    ylabel('Angle [deg]'); grid on; title('Pole Angle'); yline(20,'r--'); yline(-20,'r--');
    
    subplot(3,1,2); plot(t, obs(1,:), 'LineWidth', 2, 'Color', [0 0.4470 0.7410]);
    ylabel('Pos [m]'); grid on; title('Cart Position');
    
    subplot(3,1,3); stairs(t, action, 'LineWidth', 1.5, 'Color', 'k');
    ylabel('Force [N]'); xlabel('Time [s]'); grid on; title('Control Input');
    yline(Fmax,'r--'); yline(-Fmax,'r--');
    
    if save_plot
        resultsDir = 'results';
        if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
        saveas(f, fullfile(resultsDir, [name '.png']));
        saveas(f, fullfile(resultsDir, [name '.fig']));
        fprintf('Plot saved to "%s".\n', resultsDir);
    end
end