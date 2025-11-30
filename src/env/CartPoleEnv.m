classdef CartPoleEnv < rl.env.MATLABEnvironment
    % CARTPOLEENV: Custom Cart-Pole Environment for RL
    % Goal: Smooth, low-oscillation, and stable control.
    
    properties
        % Physical parameters (same)
        Gravity = 9.81
        CartMass = 1.0
        PoleMass = 0.2
        PoleLength = 0.5
        MaxForce = 12.0
        Ts = 0.01
        
        % Termination criteria
        AngleThreshold = 24 * pi/180
        DisplacementThreshold = 2.4
        
        % --- ADVANCED PRECISION REWARD SYSTEM ---
        % 1. Survival bonus: Increased to make staying alive beneficial.
        RewardForSurvival = 2.0;    % OLD: 1.0 -> NEW: 2.0
        
        PenaltyForFalling = -20.0;  % Can remain the same
        
        % 2. Position and angle penalties (good settings, can remain)
        WeightPosition = 2.0;       % 5.0 was a bit harsh; 2.0 is ideal
        WeightAngle = 10.0;         
        
        % 3. Velocity penalties (needed for damping; keep low)
        WeightVelocity = 0.1;       
        WeightAngleVelocity = 0.5;  % 2.0 was too high; it locked the agent
        
        % 4. CRITICAL CHANGE: Action penalty
        % Reduce the cost of using the actuator.
        % Let the agent learn stabilization first; efficiency later.
        WeightAction = 0.001;       % OLD: 0.05 -> NEW: 0.001
    end
    
    properties
        State = zeros(4,1)
    end
    
    properties(Access = protected)
        IsDone = false
        Figure
    end
    
    methods
        function this = CartPoleEnv()
            ObservationInfo = rlNumericSpec([4 1]);
            ObservationInfo.Name = 'CartPole States';
            ObservationInfo.Description = 'x, dx, theta, dtheta';
            
            ActionInfo = rlNumericSpec([1 1], 'LowerLimit', -12, 'UpperLimit', 12);
            ActionInfo.Name = 'Force (N)';
            
            this = this@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo);
        end
        
        function InitialObservation = reset(this)
            T0 = (rand - 0.5) * 2 * deg2rad(20);
            InitialObservation = [0; 0; T0; 0];
            this.State = InitialObservation;
            this.IsDone = false;
            notifyEnvUpdated(this);
        end
        
        function [Observation, Reward, IsDone, Info] = step(this, Action)
            Info = [];
            
            Force = max(-this.MaxForce, min(this.MaxForce, Action));
            
            % --- RK4 ENTEGRASYONU ---
            y = this.State;
            h = this.Ts;
            k1 = this.systemDynamics(y, Force);
            k2 = this.systemDynamics(y + 0.5 * h * k1, Force);
            k3 = this.systemDynamics(y + 0.5 * h * k2, Force);
            k4 = this.systemDynamics(y + h * k3, Force);
            this.State = y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4);
            % ------------------------
            
            Observation = this.State;
            
            x = Observation(1);
            x_dot = Observation(2);     % Velocity
            theta = Observation(3);
            theta_dot = Observation(4); % Angular velocity
            
            IsDone = abs(x) > this.DisplacementThreshold || abs(theta) > this.AngleThreshold;
            this.IsDone = IsDone;
            
            % --- FULL CUSTOM REWARD COMPUTATION ---
            if IsDone
                Reward = this.PenaltyForFalling;
            else
                % Q-matrix terms (state penalties)
                cost_state = (this.WeightPosition * x^2) + ...
                             (this.WeightVelocity * x_dot^2) + ...
                             (this.WeightAngle * theta^2) + ...
                             (this.WeightAngleVelocity * theta_dot^2);
                             
                % R-matrix term (action penalty)
                cost_action = this.WeightAction * Force^2;
                
                % Total reward: Survival bonus minus total cost
                Reward = this.RewardForSurvival - (cost_state + cost_action);
            end
            
            notifyEnvUpdated(this);
        end
        
        function plot(this)
            if isempty(this.Figure) || ~isvalid(this.Figure)
                this.Figure = figure('Color','w', 'Name', 'RL Visualization', 'Toolbar', 'none', 'Visible', 'on');
                axes('Parent', this.Figure, 'XLim', [-2.5 2.5], 'YLim', [-0.1 0.8], 'NextPlot', 'add');
                grid on; xlabel('Position [m]'); title('RL Control);
                plot([-10 10], [0 0], 'k--', 'Tag', 'track');
                cart_w = 0.4; cart_h = 0.2;
                patch([-cart_w/2 cart_w/2 cart_w/2 -cart_w/2], [0 0 cart_h cart_h], [0.2 0.5 0.9], 'Tag', 'cart_patch');
                line([0 0], [cart_h, cart_h + 0.5], 'LineWidth', 4, 'Color', [0.8 0.2 0.2], 'Tag', 'pole_line');
                plot(0, cart_h, 'ko', 'MarkerSize', 8, 'MarkerFaceColor', 'k', 'Tag', 'pivot_marker');
            end
            envUpdatedCallback(this);
        end
        
        function dxdt = systemDynamics(this, state, u)
            x_dot = state(2); theta = state(3); theta_dot = state(4);
            M = this.CartMass; m = this.PoleMass; l = this.PoleLength; g = this.Gravity;
            sin_th = sin(theta); cos_th = cos(theta);
            denom = M + m - m * (cos_th^2);
            dx_ddot = (-l*m*(theta_dot^2)*sin_th + u + m*g*cos_th*sin_th) / denom;
            theta_ddot = (-l*m*(theta_dot^2)*cos_th*sin_th + u*cos_th + (M+m)*g*sin_th) / (l * denom);
            dxdt = [x_dot; dx_ddot; theta_dot; theta_ddot];
        end
    end
    
    methods (Access = protected)
        function envUpdatedCallback(this)
            if ~isempty(this.Figure) && isvalid(this.Figure)
                ax = gca(this.Figure);
                x = this.State(1); th = this.State(3); l = this.PoleLength;
                h_patch = findobj(ax, 'Tag', 'cart_patch');
                h_pole = findobj(ax, 'Tag', 'pole_line');
                h_pivot = findobj(ax, 'Tag', 'pivot_marker');
                cart_w = 0.4; cart_h = 0.2;
                xp = [x - cart_w/2, x + cart_w/2, x + cart_w/2, x - cart_w/2];
                set(h_patch, 'XData', xp);
                tip_x = x - l * sin(th); tip_y = cart_h + l * cos(th);
                set(h_pole, 'XData', [x, tip_x], 'YData', [cart_h, tip_y]);
                set(h_pivot, 'XData', x);
                title(ax, sprintf('RL Agent | Pos: %.2fm | Angle: %.2f deg', x, rad2deg(th)));
                drawnow limitrate;
            end
        end
    end
end