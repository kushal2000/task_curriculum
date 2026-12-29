# dec23_physics_hz

Does the point-cloud fold policy learn faster with physics at 480 Hz (policy always 60 Hz)? Start: the Play prior; task: dec22_goal180_angle_pc, lagging.

- `launch.sh` (old hinges): 480 Hz x 8 iterations stalls at ~30 deg. The policy presses the stationary half and the moving plates pop up untouched
  (79 % / 63 % of the paid angle, seeds 2 / 1; 1 % for the 120 Hz policy). Hinge armature 1e-3 -> 1e-5 removes it (36 -> 0.3 deg). 480 Hz x 2 iterations: slower than 120 Hz x 8.
- `runs.sh`: the settings of the two scaled-hinge runs. `continue_until_gate.sh`: goes on until the first curriculum step (50 % folds), then stops. `plot_success.py`: success rate against hours.
- `launch_scaled.sh` (hinges relative to each sheet, `scaled_hinge/`, the range of dec23_hinge_bounce): 120 Hz x 8 (jobs 461922, 461923) against 480 Hz x 8 (461924, 461925). Outcome: 120 Hz reached 50 % folds after 16.3 / 14.7 h (epoch 4950 / 4675); 480 Hz was at 11 / 4 % after 22.7 h (epoch ~3850) and was stopped. 120 Hz learns more per epoch and its epochs are 1.7x as fast.
