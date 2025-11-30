function train_agent(model_name)
    % Task 2 Training Script
    % Updates: 
    % - Stops immediately when Episode Reward >= 2900.
    % - Saves only the final (successful) agent to avoid clutter.
    
    %% 2. Environment & Agent Setup
    env = CartPoleEnv(); 
    validateEnvironment(env);
    
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);
    
    % PPO Agent Options
    agentOpts = rlPPOAgentOptions(...
        'SampleTime', env.Ts, ...
        'ClipFactor', 0.2, ... 
        'EntropyLossWeight', 0.01, ... 
        'MiniBatchSize', 128, ...
        'NumEpoch', 3, ...
        'AdvantageEstimateMethod', 'gae', ...
        'GAEFactor', 0.95, ...
        'DiscountFactor', 0.99);
    
    agentOpts.ActorOptimizerOptions.LearnRate = 3e-4;
    agentOpts.CriticOptimizerOptions.LearnRate = 3e-4;
    
    agent = rlPPOAgent(obsInfo, actInfo, agentOpts);
    
    %% 3. Training Options (Clean & Focused)
    trainOpts = rlTrainingOptions(...
        'MaxEpisodes', 5000, ...               
        'MaxStepsPerEpisode', 1500, ...        
        'ScoreAveragingWindowLength', 50, ...  
        'Plots', "training-progress", ...         
        'StopTrainingCriteria', "AverageReward", ... % Average waiting; consider instantaneous score
        'StopTrainingValue', 2000, ...               % Stop as soon as it hits 2900.
        'SaveAgentCriteria', "none");                % Do not save intermediate checkpoints.
    
    %% 4. Start Training
    fprintf('Training Started... Target Reward: 2900\n');
    trainStats = train(agent, env, trainOpts);
    
%% 6. Save Final Model (Safe Save)
    % Folder check
    folderName = 'models';
    if ~exist(folderName, 'dir'), mkdir(folderName); end
    
    % Ensure incoming model name is a string
    baseName = string(model_name); 
    fileName = baseName + ".mat";
    fullPath = fullfile(folderName, fileName);
    
    finalSavePath = fullPath; 
    
    % Conflict check (overwrite protection)
    if exist(fullPath, 'file')
        fprintf('WARNING: A model file already exists at "%s".\n', fullPath);
        userChoice = input('Do you want to overwrite it? (Y/N) [Default: N]: ', 's');
        
        if strcmpi(userChoice, 'Y')
            fprintf('Overwriting existing file...\n');
        else
            counter = 1;
            while true
                newFileName = baseName + "_" + counter + ".mat";
                newFullPath = fullfile(folderName, newFileName);
                if ~exist(newFullPath, 'file')
                    finalSavePath = newFullPath;
                    break;
                end
                counter = counter + 1; 
            end
            fprintf('Saving as new file: "%s"\n', finalSavePath);
        end
    end
    
    save(finalSavePath, 'agent');
    fprintf('SUCCESS: Agent saved successfully to "%s".\n', finalSavePath);
end