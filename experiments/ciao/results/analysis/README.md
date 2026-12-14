# Crazyflie analysis V6

Install: `python -m pip install -r requirements.txt`

Local plots for every immediate subfolder beginning with EXP:
`python analyze_experiment.py /path/to/results --out analysis_output`

Global comparison only:
`python compare_experiments.py /path/to/results --out analysis_output`

Each experiment has `single/` (five PNGs) and `grouped/` (the same panels in two PNGs). No PDF or CSV output. Use a fresh output directory to avoid mixing with previous versions. Input files are unchanged. Run labels follow sorted JSON filenames, including those with unreadable CSVs; terminal shows selected run and logged outcomes. Duplicate run IDs are skipped. Mixed parameter sets are warned about, not split. Global groups use original folder names. Successful runs only are plotted in the global trade-off, with plotted/total counts in legend; missing or failed runs are not assigned a completion time.

Example selection: fastest normalized time among successful runs whose observed minimum separation is >= 2R; ties broken by speed RMSE. If none qualify, choose successful run with highest observed separation/2R, clearly labelled as a violation; if no usable success, show a nonqualifying example with lowest final goal error. This is a selected example, not a population average. Separation compares every usable run. Tracking uses magnitudes (not directional error) of ORCA output and Motive velocity, not necessarily actual PD command. Tracking pauses and large timestamp gaps are masked; safety statements are limited to observed samples. Normalized time uses straight-line distance / per-drone configured speed, with mission reference equal to the maximum; it does not control for dynamics or differing experimental conditions. No interpolation across tracking gaps. V3 loader prefers SI export if available and maps PREF_SPEED_1/2 by JSON argument ID order. Assumes positions/goals in same XY frame, velocities in m/s, constant equal radii per run. Check warnings and raw data before report.

## Report figures (new in V6)

`python generate_report_figures.py /path/to/EXPs --out report_figures`

This command expects exactly one nonempty folder per prefix EXP01_ through EXP06_, following the naming/order in EXPs.zip. It creates only four 300 dpi PNGs, without CSVs or PDFs:

- 01_radius_comparison.png: selected successful trajectories, all usable separation curves (failed runs dashed), common scales within each metric. Circles denote starts, crosses goals. Horizontal lines denote combined ORCA radius and emergency threshold. Configurations differ in other parameters as well; this is not an isolated radius experiment.
- 02_yaw_misalignment.png: successful run with largest absolute initial heading-to-goal offset (maximum across the two agents); arrows show initial headings. The second panel shows the vector norm of ORCA minus Motive velocity, not the magnitude-only RMSE used in the report table. Start arrows use the first active ORCA yaw sample and initial positions from JSON. If no success is available, the terminal explicitly reports the selected run status.
- 03_speed_damping_comparison.png: selected example per configuration, goal error and ORCA intervention normalized by each agent's configured preferred speed; common scales per column.
- 04_safety_efficiency_tradeoff.png: successful runs only; small markers are individual runs, large markers means of the same plotted runs. Legend counts plotted/total logged runs. External legend and landscape layout.

The original two V5 commands are retained unchanged. The new report command uses the same loader and metrics; no parameters in the JSON are altered. EXP02 has mixed parameters in the supplied dataset, and EXP01 uses Kd=1.8 according to its metadata. Selected examples do not represent group averages. Observed separation refers to active ORCA samples only, not unobserved tracking gaps or entire flights. Completion time is the logged navigation interval proxy, not an exact goal event timestamp.
