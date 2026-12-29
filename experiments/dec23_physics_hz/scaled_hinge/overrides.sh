# Sourced from the repository root: what turns the scaled hinges on, for training and for eval.py runs.
SCALED_ENV=(SCALED_HINGE=1 SCALED_HINGE_CHECK=1 "PYTHONPATH=$PWD/experiments/dec23_physics_hz/scaled_hinge")
SCALED_OVERRIDES=("env.domain_randomization.cloth.hinge_stiffness=[0.0,0.0]" env.domain_randomization.cloth.hinge_stiffness_log=false
                  "env.domain_randomization.cloth.hinge_damping_scale=[1.0,1.0]" env.rigid_cloth.joint_stiffness=1.0e-9 env.physx_chain.hinge_armature=1.0e-5)
