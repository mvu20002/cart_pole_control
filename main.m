%% Cart-Pole Control Challenge - Main Runner
% This script manages Task 1 (MPC) and Task 2 (RL) executions.
% It allows selecting the operation mode, controller type, and simulation settings.

clear; clc; close all;
currentFile = mfilename('fullpath');
[pathstr, ~, ~] = fileparts(currentFile);
cd(pathstr);
fprintf('Working Directory set to: %s\n', pathstr);

%% --- USER SETTINGS ---

% 1. Operation Mode
% 'TEST'  -> Run the MPC controller or a pre-trained RL agent (Demo Mode)
% 'TRAIN' -> Train a new RL agent from scratch (Time consuming!)
OPERATION_MODE = 'TEST'; 

% 2. Controller Type (Only applicable in TEST mode)
% 'MPC' -> Task 1: Model Predictive Control
% 'RL'  -> Task 2: Reinforcement Learning (PPO)
CONTROLLER_TYPE = 'MPC'; 

% Model Name (load or create a model in path models/MODEL_NAME.mat)
MODEL_NAME = "DefaultAgent";

% 3. Simulation Settings
SIM_TIME = 10.0;         % Duration in seconds
ENABLE_REALTIME = false;  % true: Real-time animation | false: Max speed
ENABLE_VIDEO = false;     % true: Save simulation as .mp4 | false: No video recording
ENABLE_PLOT_SAVE = false; % Save result plot (.png/.fig)
INITIAL_THETA = -20;


%% --- SYSTEM SETUP ---
% Add subfolders to MATLAB path
addpath(genpath('src'));
addpath(genpath('models'));

fprintf('==================================================\n');
fprintf('   Cart-Pole Control System Initialized\n');
fprintf('==================================================\n');
fprintf('Mode: %s | Controller: %s | Real-Time: %d | Video: %d\n', ...
    OPERATION_MODE, CONTROLLER_TYPE, ENABLE_REALTIME, ENABLE_VIDEO);
fprintf('--------------------------------------------------\n');

%% --- EXECUTION LOGIC ---

if strcmp(OPERATION_MODE, 'TRAIN')
    % Training Mode
    fprintf('WARNING: Training mode selected.\n');
    prompt = 'Do you want to proceed with training a new agent? (Y/N): ';
    str = input(prompt,'s');
    if strcmpi(str, 'Y')
        % Call training function with parallel option
        train_agent(MODEL_NAME); 
    else
        fprintf('Training canceled.\n');
    end

elseif strcmp(OPERATION_MODE, 'TEST')
    % Test / Demo Mode
    switch CONTROLLER_TYPE
        case 'MPC'
            fprintf('Task 1: Starting MPC Controller...\n');
            % Updated function call with video option
            run_mpc(SIM_TIME, ENABLE_REALTIME, ENABLE_VIDEO,ENABLE_PLOT_SAVE,INITIAL_THETA);
            
        case 'RL'
            fprintf('Task 2: Starting RL (PPO) Agent...\n');
            modelFile = fullfile('models', strcat(MODEL_NAME, '.mat'));
            
            % Check if model exists
            if isfile(modelFile)
                % Updated function call with video option
                run_rl(SIM_TIME, modelFile, ENABLE_REALTIME, ENABLE_VIDEO,ENABLE_PLOT_SAVE,INITIAL_THETA);
            else
                error('ERROR: "%s" not found! Please train an agent first or place a valid model file.', modelFile);
            end
            
        otherwise
            error('Invalid Controller Type! Please select "MPC" or "RL".');
    end
end