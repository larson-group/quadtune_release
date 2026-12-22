
# QuadTune
A tuner for global atmospheric models with a quadratic emulator. 

This repo contains python source code in three folders: 
1) `ensemble_workflow`,
2) `tuning_files` and
3) `tests`.

To use any of the scripts you should install the necessary python modules by  
typing  `pip install -r requirements.txt`  in your command line.

The scripts in `ensemble_workflow` set up and run a perturbed-parameter
ensemble of CAM/CESM simulations, create the regional files (and the
observations file) that QuadTune reads, and run QuadTune on them, from a
Jupyter notebook or the command line.
See `ensemble_workflow/README.md` for a user guide.
(`ensemble_workflow/build_regional.py` also makes a regional file from any
single finished CAM run.)

The scripts in `tuning_files` take the regional files,
optimize parameter values, and display diagnostic plots
on a dashboard created with plotly dash.
See `tuning_files/README_tuning.md` for a user guide for tuning.

The `tuning_files` directory also contains a `max_ratio` subfolder with files for determining the effectiveness of additional constraints.
See `tuning_files/max_ratio/README.md` for additional information.

The scripts in `tests` are pytest tests which test the functionality of quadtune (https://docs.pytest.org).  
(You may need to initialize git lfs for your user account:  `git lfs install`.)  
Then to run all tests, go to the `quadtune` directory and execute the command `pytest`.  
To run specific tests, also go to the `quadtune` directory and execute the command `pytest -k ' {pattern found within one or more testfile names e.g. "v1" } `
