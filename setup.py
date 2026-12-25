from setuptools import find_packages, setup

# Minimal dependencies; the full set (incl. Isaac Sim / Isaac Lab / torch) is documented
# in docs/isaacsim_installation.md and installed separately. See pyproject.toml.
INSTALL_REQUIRES = [
    "gym==0.23.1",
    "omegaconf",
    "hydra-core>=1.2",
    "termcolor",
    "jinja2",
    "viser",
    "tyro",
    "requests",
    "tqdm",
    "huggingface_hub",
]

setup(
    name="task-curriculum",
    version="0.1.0",
    author="Kushal Kedia",
    author_email="kk837@cornell.edu",
    description=(
        "Play (SimToolReal) training on the Flexiv + Wuji robot in Isaac Sim, and its "
        "real-robot deployment."
    ),
    keywords=["robotics", "rl", "isaac-sim", "manipulation", "sim-to-real"],
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    packages=find_packages(include=["isaacsimenvs*"]),
    classifiers=["Natural Language :: English", "Programming Language :: Python :: 3.11"],
    zip_safe=False,
)
